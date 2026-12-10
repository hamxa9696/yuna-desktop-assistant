"""Engine tests: launcher guard, clean shutdown, engine profiles, saved-reading library, bench/engine_ab.py.
No real llama-server is started and no real engine port is touched: a small fake server speaks the same HTTP
routes and subprocess.Popen is replaced.
Run:  python -m unittest -v tests.test_engine
"""
import http.server
import json
import os
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlparse

from atlas import config, engine, kvlib
from atlas.engine import Engine, EngineBusy

ROOT = Path(__file__).resolve().parent.parent
TODAY_BRAIN = ["-ngl", "0", "-t", "8", "-tb", "8", "-c", "20480", "-np", "5", "--cache-ram", "1024", "--no-op-offload",
               "-md", str(config.REFLEX_MODEL), "-ngld", "0", "--spec-type", "draft-simple"]


def setUpModule():
    """The cache cap depends on free RAM; the tests assume a roomy machine."""
    global _RAM
    _RAM = mock.patch.object(config, "free_ram_gb", lambda: 16.0)
    _RAM.start()


def tearDownModule():
    _RAM.stop()


def free_tcp_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class _TCP(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


class FakeServer:
    """The few llama-server routes Atlas uses. A slot is simply the text it has read; reading costs one 'token'
    per character that is not already in the slot; a saved slot is a text file."""

    def __init__(self, port, kv_dir, healthy=True):
        self.port, self.kv = port, Path(kv_dir)
        self.slots, self.requests = {}, []
        self.healthy, self.reply, self.fail_save = healthy, "ok", False
        self.tokenize = None             # None: no /tokenize route (404); else a function text -> list of tokens
        self.tokenized, self.extra_reply = [], {}
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/health":
                    return self._send(200 if outer.healthy else 503, {"status": "ok" if outer.healthy else "loading"})
                self._send(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/tokenize":                      # not counted among the requests the tests look at
                    outer.tokenized.append(body)
                    if outer.tokenize is None:
                        return self._send(404, {"error": "no such route"})
                    return self._send(200, {"tokens": outer.tokenize(body.get("content", ""))})
                outer.requests.append((self.path, body))
                self._send(*outer.handle(self.path, body))

        self.httpd = _TCP(("127.0.0.1", port), Handler)
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def handle(self, path, body):
        u = urlparse(path)
        if u.path == "/completion":
            sid, prompt = body.get("id_slot", 0), body["prompt"]
            have, n = self.slots.get(sid, ""), 0
            while n < min(len(have), len(prompt)) and have[n] == prompt[n]:
                n += 1
            reply = self.reply if body.get("n_predict", 1) > 1 else "x"
            self.slots[sid] = prompt + reply
            return 200, {"content": reply, "timings": {"prompt_n": len(prompt) - n, "predicted_n": len(reply)},
                         **self.extra_reply}
        if u.path.startswith("/slots/"):
            sid, action = int(u.path.rsplit("/", 1)[1]), parse_qs(u.query).get("action", [""])[0]
            f = self.kv / body.get("filename", "")
            if action == "save" and not self.fail_save:
                f.write_text(self.slots.get(sid, ""), encoding="utf-8")
                return 200, {"id_slot": sid, "filename": f.name, "n_saved": len(self.slots.get(sid, "")),
                             "n_written": f.stat().st_size}
            if action == "restore" and f.is_file() and not f.read_text(encoding="utf-8").startswith("BROKEN"):
                self.slots[sid] = f.read_text(encoding="utf-8")
                return 200, {"id_slot": sid, "filename": f.name, "n_restored": len(self.slots[sid])}
            return 400, {"error": {"message": "Unable to %s slot" % action}}
        return 404, {}

    def posts(self, start="/"):
        return [p for p, _ in self.requests if p.startswith(start)]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class EngineCase(unittest.TestCase):
    """Common set-up: temp folders, a fake process table, a fake Popen that 'starts' a FakeServer."""

    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)
        case = self
        self.started, self.dies, self.world, self.listeners, self.servers = [], (lambda cmd: False), {}, {}, []
        self.extra = []
        real_popen = subprocess.Popen

        class FakeProc:
            def __init__(self, cmd, log=None):
                self.pid = 50000 + len(case.started) + 1
                self.cmd, self.rc, self.server = list(cmd), None, None
                case.started.append(self)
                died = case.dies(cmd)
                if died:
                    self.rc = 1
                    if isinstance(died, str) and log:              # what the real engine would print before exiting
                        log.write(died + "\n")
                        log.flush()
                else:
                    self.server = FakeServer(int(cmd[cmd.index("--port") + 1]), cmd[cmd.index("--slot-save-path") + 1])

            def poll(self):
                return self.rc

            def terminate(self):
                if self.rc is None:
                    self.rc = -1
                    if self.server:
                        self.server.close()
            kill = terminate

            def wait(self, timeout=None):
                return self.rc

        def popen(cmd, *a, **kw):
            return FakeProc(cmd, kw.get("stdout")) if str(cmd[0]) == str(config.SERVER) else real_popen(cmd, *a, **kw)

        def proc_info(pid):
            if pid == os.getpid():
                return {"pid": pid, "exe": sys.executable, "started": 1000.0}
            for p in case.started:
                if p.pid == pid and p.rc is None:
                    return {"pid": pid, "exe": str(config.SERVER), "started": 2000.0 + pid}
            return case.world.get(pid)

        self.FakeProc = FakeProc
        for target, attr, value in (
                (config, "LOGS", self.tmp / "logs"), (config, "KV", self.tmp / "kv"),
                (config, "ENGINE_PIDS", self.tmp / "engines.json"), (config, "ENGINE_GUARD", "refuse"),
                (config, "SERVER", self.tmp / "llama-server.exe"),
                (engine.subprocess, "Popen", popen), (engine, "proc_info", proc_info),
                (engine, "port_listeners", lambda port: case.listeners.get(port)),
                (engine, "list_servers", lambda: list(case.servers))):
            p = mock.patch.object(target, attr, value)
            p.start()
            self.addCleanup(p.stop)
        engine._SHUTDOWN.clear()
        engine._WARNED.clear()
        self.addCleanup(self._teardown)

    def _teardown(self):
        engine.stop_all()
        engine._SHUTDOWN.clear()
        for s in self.extra:
            s.close()
        self._d.cleanup()

    def make(self, name="brain", args=("-c", "8192"), fallback=None, port=None):
        return Engine(name, self.tmp / "model.gguf", port or free_tcp_port(),
                      args if isinstance(args, list) else list(args), fallback)

    def foreign(self, port=None):
        """An engine that somebody else started (not through this launcher)."""
        (self.tmp / "kv").mkdir(exist_ok=True)
        s = FakeServer(port or free_tcp_port(), self.tmp / "kv")
        self.extra.append(s)
        return s

    def pids(self):
        return [r["pid"] for r in json.loads((self.tmp / "engines.json").read_text())] if (self.tmp / "engines.json").exists() else []


class LaunchTests(EngineCase):
    def test_clean_machine_starts_exactly_as_before(self):
        e = self.make(args=["-c", "8192", "-np", "2"])
        e.start()
        self.assertEqual(len(self.started), 1)
        cmd = self.started[0].cmd
        self.assertEqual(cmd, [str(config.SERVER), "-m", str(e.model), "--port", str(e.port),
                               "--slot-save-path", str(config.KV), "-c", "8192", "-np", "2"])
        self.assertEqual(e.launch_note, "")
        self.assertEqual(e.complete("hello", 20).text, "ok")
        self.assertEqual(self.pids(), [self.started[0].pid])          # written down for later runs
        e.stop()
        self.assertEqual(self.started[0].rc, -1)                      # really stopped
        self.assertEqual(self.pids(), [])
        self.assertEqual(engine._OWNED, {})

    def test_refuses_a_port_that_already_answers(self):
        other = self.foreign()
        self.listeners[other.port] = {4242}
        self.world[4242] = {"pid": 4242, "exe": "llama-server.exe", "started": time.time() - 3600}
        e = self.make(port=other.port)
        with mock.patch("sys.stderr"), self.assertRaises(EngineBusy) as cm:
            e.start()
        msg = str(cm.exception)
        self.assertIn(f"port {other.port} is already in use", msg)
        self.assertIn("PID 4242", msg)
        self.assertIn("ATLAS_ENGINE_GUARD=free", msg)
        self.assertEqual(self.started, [])                             # nothing was started next to it
        with mock.patch("sys.stderr"), self.assertRaises(EngineBusy):  # and a request does not slip through either
            e.complete("hello")
        self.assertEqual(other.requests, [])

    def test_free_policy_moves_to_another_port_and_says_so(self):
        other = self.foreign()
        e = self.make(port=other.port)
        with mock.patch.object(config, "ENGINE_GUARD", "free"):
            e.start()
        self.assertNotEqual(e.port, other.port)
        self.assertEqual(e.url, f"http://127.0.0.1:{e.port}")
        self.assertIn(str(e.port), self.started[0].cmd)
        self.assertIn(f"port {other.port} was in use", e.launch_note)
        e.complete("hello")
        self.assertEqual(other.requests, [])                           # the old engine was never spoken to
        self.assertEqual(len(self.started[0].server.posts("/completion")), 1)
        self.assertTrue(str(e._log_path()).endswith(f"brain-{e.port}.log"))   # and it does not share the old log

    def test_reuse_policy_is_explicit_and_never_stops_the_other_engine(self):
        other = self.foreign()
        e = self.make(port=other.port)
        with mock.patch.object(config, "ENGINE_GUARD", "reuse"):
            e.start()
            self.assertEqual(e.complete("hello").text, "ok")
        self.assertEqual(self.started, [])
        self.assertTrue(e.external)
        self.assertIn("on purpose", e.launch_note)
        e.stop()
        self.assertEqual(len(other.posts("/completion")), 1)
        self.assertTrue(engine.port_busy(other.port))                  # still running

    def test_legacy_policy_keeps_the_old_behaviour(self):
        other = self.foreign()
        e = self.make(port=free_tcp_port())
        e.url = f"http://127.0.0.1:{other.port}"                       # the old fault: a healthy answer from another engine
        with mock.patch.object(config, "ENGINE_GUARD", "legacy"):
            e.start()
        self.assertEqual(len(self.started), 1)

    def test_refuses_while_a_leftover_engine_holds_memory(self):
        self.servers.append({"pid": 30676, "ppid": 1, "exe": "llama-server.exe", "started": time.time() - 7200})
        e = self.make()
        with mock.patch("sys.stderr"), self.assertRaises(EngineBusy) as cm:
            e.start()
        self.assertIn("leftover engines", str(cm.exception))
        self.assertIn("PID 30676", str(cm.exception))
        self.assertEqual(self.started, [])
        with mock.patch.object(config, "ENGINE_GUARD", "free"):        # allowed on request, with a warning kept
            e.start()
        self.assertEqual(len(self.started), 1)
        self.assertIn("warning: leftover engines", e.launch_note)

    def test_refusal_is_printed_once_because_callers_swallow_errors(self):
        self.servers.append({"pid": 30676, "ppid": 1, "exe": "llama-server.exe", "started": None})
        e = self.make()
        with mock.patch("sys.stderr") as err:
            for _ in range(3):
                with self.assertRaises(EngineBusy):
                    e.start()
        printed = "".join(c.args[0] for c in err.write.call_args_list)
        self.assertEqual(printed.count("Atlas engine guard"), 1)

    def test_stale_report_uses_the_pid_file(self):
        dead_owner = {"pid": 7001, "name": "brain", "port": 8091, "started": 500.0, "owner_pid": 6000, "owner_started": 400.0}
        live_owner = {"pid": 7002, "name": "reflex", "port": 8105, "started": 600.0, "owner_pid": 6001, "owner_started": 450.0}
        (self.tmp / "engines.json").write_text(json.dumps([dead_owner, live_owner]))
        self.servers += [{"pid": 7001, "ppid": 0, "exe": "", "started": 500.0}, {"pid": 7002, "ppid": 0, "exe": "", "started": 600.0},
                         {"pid": 7003, "ppid": 0, "exe": "", "started": 700.0}]
        self.world[6001] = {"pid": 6001, "exe": "python.exe", "started": 450.0}     # the second run is still alive
        stale = engine.stale_engines()
        self.assertEqual([s["pid"] for s in stale], [7001, 7003])
        self.assertEqual((stale[0]["port"], stale[0]["name"]), (8091, "brain"))
        self.assertIn("has ended", stale[0]["why"])
        self.assertIn("not started by this launcher", stale[1]["why"])
        self.assertIn("PID 7001", engine.describe(stale))
        self.assertIn("port 8091", engine.describe(stale))

    def test_a_reused_pid_number_is_not_mistaken_for_the_recorded_engine(self):
        (self.tmp / "engines.json").write_text(json.dumps(
            [{"pid": 7001, "name": "brain", "port": 8091, "started": 500.0, "owner_pid": os.getpid(), "owner_started": 1000.0}]))
        self.servers.append({"pid": 7001, "ppid": 0, "exe": "", "started": 99999.0})    # same number, another process
        self.assertEqual([s["why"][:11] for s in engine.stale_engines()], ["not started"])

    def test_own_engines_are_never_stale(self):
        a, b = self.make("reflex"), self.make("brain")
        a.start()
        self.servers.append({"pid": self.started[0].pid, "ppid": os.getpid(), "exe": "", "started": None})
        b.start()                                                      # the reflex of the same run is not "in the way"
        self.assertEqual(len(self.started), 2)
        self.assertEqual(engine.stale_engines(), [])

    def test_exit_and_signals_stop_every_engine(self):
        a, b = self.make("reflex"), self.make("brain")
        a.start()
        b.start()
        engine.stop_all()                                              # what atexit runs
        self.assertEqual([p.rc for p in self.started], [-1, -1])
        self.assertEqual(engine._OWNED, {})
        self.assertEqual(self.pids(), [])
        with self.assertRaises(RuntimeError):                          # nothing is started while going down
            a.start()
        engine._SHUTDOWN.clear()
        c = self.make("brain")
        c.start()
        previous = mock.Mock()
        with mock.patch.dict(engine._CLEANUP["previous"], {signal.SIGINT: previous}):
            engine._on_signal(signal.SIGINT, None)                     # Ctrl+C
        self.assertEqual(self.started[-1].rc, -1)
        previous.assert_called_once_with(signal.SIGINT, None)          # Python's own handling still runs afterwards
        with mock.patch.dict(engine._CLEANUP["previous"], {signal.SIGTERM: signal.SIG_DFL}):
            with self.assertRaises(SystemExit):
                engine._on_signal(signal.SIGTERM, None)

    def test_cleanup_is_registered(self):
        self.make()
        self.assertTrue(engine._CLEANUP["atexit"])
        if threading.current_thread() is threading.main_thread():
            self.assertIs(signal.getsignal(signal.SIGINT), engine._on_signal)

    def test_two_threads_start_one_engine(self):
        e = self.make()
        errors = []

        def go():
            try:
                e.start()
            except Exception as ex:      # pragma: no cover
                errors.append(ex)
        threads = [threading.Thread(target=go) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual((errors, len(self.started)), ([], 1))

    def test_fallback_after_a_failed_start_leaves_nothing_behind(self):
        self.dies = lambda cmd: "-dev" in cmd and cmd[cmd.index("-dev") + 1] == "Vulkan1"
        e = self.make("reflex", ["-dev", "Vulkan1", "-ngl", "99"], ["-dev", "none", "-ngl", "0"])
        e.start()
        self.assertEqual(len(self.started), 2)
        self.assertEqual(list(engine._OWNED), [self.started[1].pid])
        self.assertEqual(self.pids(), [self.started[1].pid])

    def test_same_fallback_is_not_tried_twice(self):
        self.dies = lambda cmd: True
        e = self.make("reflex", ["-dev", "none"], ["-dev", "none"])
        with self.assertRaises(RuntimeError):
            e.start()
        self.assertEqual(len(self.started), 1)
        self.assertEqual(engine._OWNED, {})

    def test_second_listener_on_our_port_is_refused_after_start(self):
        e = self.make()
        self.listeners[e.port] = {50001, 31337}                        # our engine and a stranger share the port
        with mock.patch("sys.stderr"), self.assertRaises(EngineBusy) as cm:
            e.start()
        self.assertIn("31337", str(cm.exception))
        self.assertEqual(self.started[0].rc, -1)
        self.assertEqual(engine._OWNED, {})

    def test_stop_during_a_slow_start_does_not_start_the_fallback(self):
        e = self.make("reflex", ["-a"], ["-b"])
        real = self.FakeProc.__init__

        def slow(proc, cmd, log=None):
            real(proc, cmd, log)
            proc.server.healthy = False                                # still loading its model
        with mock.patch.object(self.FakeProc, "__init__", slow):
            t = threading.Thread(target=lambda: self.assertRaises(RuntimeError, e.start))
            t.start()
            while not self.started:
                time.sleep(0.01)
            e.stop()
            t.join(10)
        self.assertEqual(len(self.started), 1)
        self.assertEqual(self.started[0].rc, -1)

    def test_card_out_of_memory_steps_down_two_layers_at_a_time(self):
        oom = ("ggml_vulkan: Device memory allocation of size 319553536 failed.\n"
               "ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory\n"
               "llama_init_from_model: failed to initialize the context: failed to allocate compute pp buffers")
        self.dies = lambda cmd: oom if int(cmd[cmd.index("-ngl") + 1]) > 16 else False
        e = self.make(args=["-dev", "Vulkan1", "-ngl", "20", "-c", "8192"])
        e.start()
        self.assertEqual([p.cmd[p.cmd.index("-ngl") + 1] for p in self.started], ["20", "18", "16"])
        self.assertIn("the card ran out of memory", e.launch_note)
        self.assertIn("-ngl 16", e.launch_note)
        self.assertEqual(e.args[e.args.index("-ngl") + 1], "16")       # a restart does not try 20 again
        self.assertEqual(list(engine._OWNED), [self.started[2].pid])

    def test_card_out_of_memory_gives_up_after_two_steps(self):
        self.dies = lambda cmd: "vk::Device::allocateMemory: ErrorOutOfDeviceMemory"
        e = self.make(args=["-dev", "Vulkan1", "-ngl", "20"])
        with self.assertRaises(RuntimeError) as cm:
            e.start()
        self.assertEqual([p.cmd[-1] for p in self.started], ["20", "18", "16"])
        self.assertIn("the card ran out of memory", str(cm.exception))
        self.assertEqual(engine._OWNED, {})

    def test_other_failures_do_not_change_the_layers(self):
        self.dies = lambda cmd: "error: invalid argument: --frobnicate"
        e = self.make(args=["-dev", "Vulkan1", "-ngl", "20"])
        with self.assertRaises(RuntimeError) as cm:
            e.start()
        self.assertEqual(len(self.started), 1)
        self.assertIn("invalid argument", str(cm.exception))
        self.assertIsNone(engine.fewer_layers(["-ngl", "99"]))          # "everything": nothing sensible to step to
        self.assertIsNone(engine.fewer_layers(["-c", "4096"]))
        self.assertEqual(engine.fewer_layers(["-ngl", "37", "-c", "1"]), ["-ngl", "35", "-c", "1"])

    def test_spare_option_set_is_used_when_the_planned_one_is_rejected(self):
        args = config.brain_args({"candidate"}, {"ATLAS_K": "1"})
        self.assertIn("-devd", args)
        self.dies = lambda cmd: "error: invalid argument: -devd" if "-devd" in cmd else False
        e = self.make(args=args)
        e.start()
        self.assertEqual(len(self.started), 2)
        self.assertNotIn("-devd", self.started[1].cmd)
        self.assertEqual([x for x in self.started[0].cmd if x not in ("-devd", "none")], self.started[1].cmd)
        self.assertIn("the planned options did not start", e.launch_note)

    def test_stop_stale_only_touches_what_it_is_given(self):
        with mock.patch.object(engine.subprocess, "run", return_value=mock.Mock(returncode=0)) as run, \
                mock.patch.object(engine.os, "kill", create=True) as kill:
            self.assertEqual(engine.stop_stale([]), [])
            self.assertEqual(engine.stop_stale([{"pid": 7001}]), [7001])
        calls = [c.args[0] for c in run.call_args_list] + [list(c.args) for c in kill.call_args_list]
        self.assertEqual(len(calls), 1)
        self.assertIn("7001", " ".join(map(str, calls[0])))


class LookTests(unittest.TestCase):
    """The read-only helpers, against the real machine (nothing is started, stopped or connected to)."""

    def test_parse_netstat(self):
        text = ("  Proto  Local Address          Foreign Address        State           PID\n"
                "  TCP    127.0.0.1:8091         0.0.0.0:0              LISTENING       30676\n"
                "  TCP    127.0.0.1:8091         0.0.0.0:0              LISTENING       59264\n"
                "  TCP    127.0.0.1:8091         127.0.0.1:52110        ESTABLISHED     30676\n"
                "  TCP    127.0.0.1:52110        127.0.0.1:8091         ESTABLISHED     60176\n"
                "  TCP    127.0.0.1:8092         0.0.0.0:0              ABHOEREN        39548\n"
                "  TCP    [::]:18091             [::]:0                 LISTENING       4\n")
        self.assertEqual(engine.parse_netstat(text, 8091), {30676, 59264})
        self.assertEqual(engine.parse_netstat(text, 8092), {39548})     # no English needed
        self.assertEqual(engine.parse_netstat(text, 8093), set())

    def test_port_busy_sees_a_real_listener(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        try:
            self.assertTrue(engine.port_busy(port))
            nxt = engine.free_port(port)
            self.assertGreater(nxt, port)
            self.assertFalse(engine.port_busy(nxt))
        finally:
            s.close()
        with mock.patch.object(engine, "port_listeners", lambda p: set()):
            self.assertFalse(engine.port_busy(port))

    def test_proc_info_and_process_list(self):
        me = engine.proc_info(os.getpid())
        self.assertEqual(me["pid"], os.getpid())
        if os.name == "nt":
            self.assertIn("python", me["exe"].lower())
            self.assertLess(abs(time.time() - me["started"]), 3600)
        self.assertIsNone(engine.proc_info(0))
        self.assertIsNone(engine.proc_info(None))
        for s in engine.list_servers():
            self.assertTrue({"pid", "ppid", "exe", "started"} <= set(s))

    @unittest.skipUnless(os.name == "nt", "Windows job objects")
    def test_engines_die_with_the_python_process_even_when_it_is_killed(self):
        # a parent Python adopts a sleeping child (standing in for llama-server), then the parent is killed hard
        code = ("import subprocess, sys, time\n"
                "from atlas import engine\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
                "print(child.pid, engine.adopt(child), flush=True)\n"
                "time.sleep(120)\n")
        parent = subprocess.Popen([sys.executable, "-c", code], cwd=str(ROOT), stdout=subprocess.PIPE, text=True)
        try:
            pid, adopted = parent.stdout.readline().split()
            self.assertEqual(adopted, "True")
            self.assertIsNotNone(engine.proc_info(int(pid)))
            parent.kill()                                              # no atexit, no signal handler runs
            parent.wait(10)
            for _ in range(100):
                if engine.proc_info(int(pid)) is None:
                    break
                time.sleep(0.1)
            self.assertIsNone(engine.proc_info(int(pid)))
        finally:
            parent.kill()
            parent.stdout.close()


class ProfileTests(unittest.TestCase):
    def test_no_switch_means_todays_options(self):
        self.assertEqual(config.brain_args(set(), {}), TODAY_BRAIN)
        self.assertEqual(config.brain_args(None, {}), TODAY_BRAIN)
        self.assertEqual(config.engine_profile({}), set())

    def test_diet_keeps_best_of_k_slots(self):
        one = config.brain_args({"diet"}, {"ATLAS_K": "1"})
        self.assertEqual(one[one.index("-c"):one.index("-c") + 6], ["-c", "8192", "-np", "2", "--cache-ram", "1024"])
        four = config.brain_args({"diet"}, {"ATLAS_K": "4"})
        self.assertEqual(four[four.index("-c"):four.index("-c") + 6], ["-c", "20480", "-np", "5", "--cache-ram", "1024"])
        self.assertEqual(config.brain_args(None, {"ATLAS_ENGINE_PROFILE": " Diet , kv8 ", "ATLAS_K": "1"}),
                         config.brain_args({"diet", "kv8"}, {"ATLAS_K": "1"}))

    def test_kv8_needs_flash_attention(self):
        a = config.brain_args({"kv8"}, {})
        i = a.index("-fa")
        self.assertEqual(a[i:i + 6], ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"])
        self.assertEqual([x for x in a if x not in a[i:i + 6]], TODAY_BRAIN)

    def test_candidate_is_the_measured_best_set_up(self):
        a = config.brain_args({"candidate"}, {"ATLAS_K": "1"})
        self.assertEqual(a, ["-dev", "Vulkan1", "-ngl", "20", "-t", "8", "-tb", "8", "-c", "8192", "-np", "2",
                             "--cache-ram", "1024", "--no-op-offload", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
                             "-md", str(config.REFLEX_MODEL), "-ngld", "0", "-devd", "none", "--spec-type", "draft-simple"])
        self.assertEqual(a, config.brain_args(None, {"ATLAS_ENGINE_PROFILE": "candidate", "ATLAS_K": "1"}))
        self.assertEqual(a, config.brain_args({"split", "kv8", "diet"}, {"ATLAS_K": "1"}))
        # reflex and drafter stay off the card, so its 4 GB belong to the brain
        self.assertEqual(config.reflex_args({"candidate"}, {}), config.REFLEX_ARGS_FALLBACK)
        self.assertEqual(config.reflex_args({"candidate"}, {})[:2], ["-dev", "none"])
        self.assertEqual(a[a.index("-ngld") + 1], "0")
        self.assertEqual(config.reflex_args(set(), {}), ["-dev", "Vulkan1", "-ngl", "99", "-c", "4096", "-np", "1", "--cache-ram", "256"])

    def test_layers_follow_the_card_memory(self):
        ngl = lambda prof, env: (lambda a: int(a[a.index("-ngl") + 1]))(config.brain_args(prof, env))
        self.assertEqual(ngl({"split", "kv8", "diet"}, {"ATLAS_K": "1"}), 20)      # 8,192 words, 8-bit
        self.assertEqual(ngl({"split", "diet"}, {"ATLAS_K": "1"}), 18)              # 16-bit memory needs more room
        self.assertEqual(ngl({"split", "kv8", "diet"}, {"ATLAS_K": "4"}), 16)      # five slots (20,480 words)
        self.assertEqual(ngl({"split"}, {"ATLAS_K": "4"}), 12)
        self.assertEqual(ngl({"split"}, {"ATLAS_K": "4", "ATLAS_BRAIN_NGL": "14"}), 14)   # the owner's number wins
        # the estimate agrees with what was measured on 2026-12-05 and in Test A
        self.assertLess(config.card_need_gb("8b", 20, 576, 8), config.CARD_BUDGET_GB)       # ran
        self.assertLess(config.card_need_gb("8b", 22, 640, 16), config.CARD_BUDGET_GB)      # ran (Test A)
        self.assertGreater(config.card_need_gb("8b", 24, 576, 8), config.CARD_BUDGET_GB)    # ErrorOutOfDeviceMemory
        self.assertEqual(config.card_need_gb("8b", 0, 8192), 0.0)

    def test_op_offload_threads_and_drafting_switches(self):
        a = config.brain_args({"candidate"}, {"ATLAS_K": "1", "ATLAS_BRAIN_OPOFF": "1", "ATLAS_BRAIN_THREADS": "4"})
        self.assertNotIn("--no-op-offload", a)
        self.assertEqual(a[a.index("-t") + 1], "4")
        self.assertEqual(a[a.index("-tb") + 1], "4")
        self.assertNotIn("--no-op-offload", config.brain_args(set(), {"ATLAS_BRAIN_OPOFF": "on"}))
        d = config.brain_args(set(), {"ATLAS_DRAFT_N_MAX": "6", "ATLAS_DRAFT_P_MIN": "0.9", "ATLAS_DRAFT_POLL": "0"})
        self.assertEqual(d[len(TODAY_BRAIN):], ["--spec-draft-n-max", "6", "--spec-draft-p-min", "0.9",
                                                "--poll", "0", "--spec-draft-poll", "0"])
        self.assertEqual(d[:len(TODAY_BRAIN)], TODAY_BRAIN)
        off = config.brain_args(set(), {"ATLAS_DRAFT": "off"})
        self.assertEqual(off, TODAY_BRAIN[:TODAY_BRAIN.index("-md")])

    def test_4b_on_the_card(self):
        a = config.brain_args({"4b-card"}, {"ATLAS_K": "4"})
        self.assertEqual(a[:10], ["-dev", "Vulkan1", "-ngl", "37", "-t", "8", "-tb", "8", "-c", "4096"])
        self.assertEqual(a[a.index("-np") + 1], "1")
        b = config.brain_args({"4b-card", "kv8", "diet"}, {"ATLAS_DRAFT": "off"})      # the line for a first quality check
        self.assertEqual(b, ["-dev", "Vulkan1", "-ngl", "37", "-t", "8", "-tb", "8", "-c", "4096", "-np", "1",
                             "--cache-ram", "1024", "--no-op-offload", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"])
        self.assertEqual(b.fallbacks, ())
        self.assertLessEqual(config.card_need_gb("4b", 37, 4096, 16), config.CARD_BUDGET_GB)
        self.assertLess(config.card_need_gb("4b", 37, 4096, 8), 3.05)
        self.assertGreater(config.card_need_gb("4b", 37, 8192, 16), config.CARD_BUDGET_GB)
        self.assertEqual(config.reflex_args({"4b-card"}, {}), config.REFLEX_ARGS_FALLBACK)
        self.assertEqual(config.brain_model({"4b-card"}, {}), config.BRAIN_4B)
        self.assertEqual(config.brain_model(None, {"ATLAS_BRAIN": "4b"}), config.BRAIN_4B)
        self.assertEqual(config.brain_model(None, {"ATLAS_BRAIN": "x.gguf", "ATLAS_ENGINE_PROFILE": "4b-card"}), Path("x.gguf"))
        self.assertEqual(config.BRAIN_4B.name, "Qwen3-4B-Q4_K_M.gguf")
        self.assertIn("-md", a)                                        # Qwen3-0.6B still drafts for the 4B, on the processor

    def test_every_flag_is_one_that_was_checked_in_this_build(self):
        # Names checked 2026-12-05 against the text inside engine/*/llama-common.dll (b12977) or already in daily use.
        checked = {"-dev", "-ngl", "-t", "-tb", "-c", "-np", "--cache-ram", "--no-op-offload", "-fa", "-ctk", "-ctv",
                   "-md", "-ngld", "-devd", "--spec-type", "--spec-draft-n-max", "--spec-draft-n-min",
                   "--spec-draft-p-min", "--poll", "--spec-draft-poll"}
        env = {"ATLAS_K": "1", "ATLAS_DRAFT_N_MAX": "6", "ATLAS_DRAFT_N_MIN": "1", "ATLAS_DRAFT_P_MIN": "0.9", "ATLAS_DRAFT_POLL": "0"}
        for prof in (set(), {"diet"}, {"kv8"}, {"split"}, {"candidate"}, {"4b-card", "kv8", "diet"}):
            for a in (config.brain_args(prof, env), config.reflex_args(prof, env)):
                flags = {x for x in a if x.startswith("-") and not x.lstrip("-")[:1].isdigit()}
                self.assertEqual(flags - checked, set(), prof)


def sysblock(tag, n=1500):
    return engine.system_block((tag + " rules and tool list. ") * (n // (len(tag) + 22) + 1))


def ask(system, user):
    return system + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class LibraryTests(EngineCase):
    """The saved-reading library against the fake server (a slot = the text it has read; 1 'token' per new character)."""

    def setUp(self):
        super().setUp()
        for attr, value in (("KV_LIB", True), ("KV_LIB_MB", 64.0)):
            p = mock.patch.object(config, attr, value)
            p.start()
            self.addCleanup(p.stop)
        kvlib._OPEN.clear()
        self.addCleanup(kvlib._OPEN.clear)

    def restart(self, e, **kw):
        """Atlas is closed and started again: a new engine process and a library read back from the disk."""
        e.stop()
        kvlib._OPEN.clear()
        return self.make(**kw)

    def server(self, e):
        return next(p.server for p in self.started if p.rc is None and str(e.port) in p.cmd)

    def test_off_by_default_and_then_nothing_changes(self):
        with mock.patch.object(config, "KV_LIB", False):
            e = self.make()
            c = e.complete(ask(sysblock("brain"), "hello"), 50)
            self.assertEqual(self.server(e).posts(), ["/completion"])
            self.assertEqual(c.prompt_tokens, len(ask(sysblock("brain"), "hello")))
            self.assertEqual(e.warm_prefix(sysblock("brain"))[:4], "read")
            names = sorted(f.name for f in (self.tmp / "kv").iterdir())
            self.assertEqual(len(names), 1)
            self.assertRegex(names[0], r"^brain-[0-9a-f]{16}\.bin$")          # the file name used before the library
        self.assertFalse((self.tmp / "kv" / "library.json").exists())

    def test_system_block_is_read_once_then_loaded_even_after_a_restart(self):
        system = sysblock("brain")
        e = self.make()
        first = e.complete(ask(system, "first question"), 50)
        self.assertEqual(self.server(e).posts(), ["/completion", "/slots/0?action=save", "/completion"])
        self.assertEqual(first.prompt_tokens, len(ask(system, "first question")))     # every token read is counted
        lib = e.library()
        self.assertEqual([x["chars"] for x in lib.entries.values()], [len(system)])
        e2 = self.restart(e)                                                # a new engine process: its memory is empty
        self.assertIsNot(e2.library(), lib)
        second = e2.complete(ask(system, "another question"), 50)
        self.assertEqual(self.server(e2).posts(), ["/slots/0?action=restore", "/completion"])
        self.assertEqual(second.prompt_tokens, len(ask(system, "another question")) - len(system))
        self.assertEqual(e2.library().stats["restored"], 1)
        self.assertEqual(list(e2.library().entries.values())[0]["hits"], 1)

    def test_a_beginning_sent_twice_is_saved_and_used_when_the_slot_was_taken_by_other_work(self):
        writer, other = sysblock("writer", 800), sysblock("planner", 800)
        task = "Task: write the offer\n\n--- material 1 ---\n" + "price list line\n" * 300
        e = self.make()
        srv = lambda: self.server(e)
        e.complete(ask(writer, task + "\nWrite offer.md"), 50)             # 1st sight: only the system block is saved
        e.complete(ask(other, "plan the steps"), 50)                        # other work takes the slot
        c2 = e.complete(ask(writer, task + "\nWrite summary.md"), 50)      # 2nd sight of system + task: saved now
        self.assertGreater(c2.prompt_tokens, len(task))                     # (it still had to be read this time)
        chars = sorted(x["chars"] for x in e.library().entries.values())
        shared = len(writer) + len("<|im_start|>user\n") + len(task) + 1   # cut at the last line start both share
        self.assertEqual(chars, [len(other), len(writer), shared])
        e.complete(ask(other, "plan again"), 50)
        n = len(srv().requests)
        c3 = e.complete(ask(writer, task + "\nWrite letter.md"), 50)       # 3rd time: loaded, only the new tail is read
        self.assertEqual([p for p, _ in srv().requests[n:]], ["/slots/0?action=restore", "/completion"])
        self.assertLess(c3.prompt_tokens, 80)
        self.assertEqual(c3.text, "ok")

    def test_nothing_is_loaded_when_the_slot_already_holds_the_text(self):
        system = sysblock("brain")
        e = self.make()
        e.complete(ask(system, "one"), 50)
        n = len(self.server(e).requests)
        c = e.complete(ask(system, "two"), 50)
        self.assertEqual([p for p, _ in self.server(e).requests[n:]], ["/completion"])
        self.assertLess(c.prompt_tokens, 80)

    def test_size_cap_evicts_the_least_recently_used_and_only_its_own_files(self):
        (self.tmp / "kv").mkdir(exist_ok=True)
        for legacy in ("brain-0123456789abcdef.bin", "fork.bin", "notes.txt"):
            (self.tmp / "kv" / legacy).write_text("keep me")
        with mock.patch.object(config, "KV_LIB_MB", 0.01):                  # room for two blocks of ~4,000 characters
            e = self.make()
            blocks = [sysblock(name, 4000) for name in ("alpha", "beta", "gamma")]
            e.complete(ask(blocks[0], "q"), 20)
            e.complete(ask(blocks[1], "q"), 20)
            first = next(x for x in e.library().entries.values() if x["chars"] == len(blocks[0]))
            first["used"] += 60                                             # alpha was used again later than beta
            e.complete(ask(blocks[2], "q"), 20)
            lib = e.library()
            self.assertEqual(sorted(x["chars"] for x in lib.entries.values()), sorted([len(blocks[0]), len(blocks[2])]))
            self.assertEqual(lib.stats["evicted"], 1)
            self.assertLessEqual(lib.bytes(), lib.cap)
        left = sorted(f.name for f in (self.tmp / "kv").iterdir())
        self.assertEqual([n for n in left if not n.startswith("lib-")], ["brain-0123456789abcdef.bin", "fork.bin", "library.json", "notes.txt"])
        self.assertEqual(len([n for n in left if n.startswith("lib-")]), 2)
        self.assertEqual(sorted(json.loads((self.tmp / "kv" / "library.json").read_text())["entries"]), sorted(lib.entries))

    def test_a_file_the_engine_will_not_load_is_forgotten_and_the_request_still_works(self):
        system = sysblock("brain")
        e = self.make()
        e.complete(ask(system, "one"), 50)
        f = self.tmp / "kv" / list(e.library().entries.values())[0]["file"]
        f.write_text("BROKEN" + f.read_text())
        e2 = self.restart(e)
        c = e2.complete(ask(system, "two"), 50)
        self.assertEqual(c.text, "ok")
        self.assertEqual(c.prompt_tokens, len(ask(system, "two")))          # read the normal way
        self.assertEqual(e2.library().stats["dropped"], 1)
        self.assertEqual(self.server(e2).posts()[0], "/slots/0?action=restore")
        self.assertFalse(f.read_text().startswith("BROKEN"))                # and saved afresh

    def test_a_save_that_fails_is_not_retried_every_time(self):
        system = sysblock("brain")
        e = self.make()
        e.start()
        self.server(e).fail_save = True
        self.assertEqual(e.complete(ask(system, "one"), 50).text, "ok")
        e.complete(ask(sysblock("other"), "x"), 50)
        n = len(self.server(e).requests)
        self.assertEqual(e.complete(ask(system, "two"), 50).text, "ok")
        self.assertEqual([p for p, _ in self.server(e).requests[n:]], ["/completion"])     # two failures: no third try
        self.assertEqual(e.library().entries, {})
        self.assertEqual(e.library().strikes[e._signature()], 2)

    def test_readings_are_not_shared_between_different_engine_set_ups(self):
        system = sysblock("brain")
        a = self.make(args=["-c", "8192", "-np", "2"])
        a.complete(ask(system, "one"), 50)
        a.stop()
        b = self.make(args=["-c", "8192", "-np", "2", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"])
        b.complete(ask(system, "two"), 50)
        self.assertNotIn("/slots/0?action=restore", self.server(b).posts())
        self.assertEqual(len(b.library().entries), 2)
        self.assertNotEqual(a._signature(), b._signature())
        c = Engine("brain", self.tmp / "other-model.gguf", free_tcp_port(), ["-c", "8192", "-np", "2"])
        self.assertNotEqual(a._signature(), c._signature())                 # another model never gets this reading

    def test_warm_up_goes_through_the_library(self):
        system = sysblock("brain")
        e = self.make()
        self.assertIn("read + saved prefix", e.warm_prefix(system))
        e2 = self.restart(e)
        self.assertIn("restored saved reading", e2.warm_prefix(system))
        c = e2.complete(ask(system, "hello"), 50)
        self.assertEqual(c.prompt_tokens, len(ask(system, "hello")) - len(system))

    def test_brain_and_reflex_share_one_index_and_keep_each_others_entries(self):
        brain, reflex = self.make("brain"), self.make("reflex", args=["-c", "4096"])
        self.assertIs(brain.library(), reflex.library())
        brain.complete(ask(sysblock("brain"), "one"), 20)
        reflex.complete(ask(sysblock("reflex"), "one"), 20)
        brain.complete(ask(sysblock("brain", 900), "two"), 20)
        on_disk = json.loads((self.tmp / "kv" / "library.json").read_text())["entries"]
        self.assertEqual(len(on_disk), 3)
        self.assertEqual(sorted(x["file"].split("-")[1] for x in on_disk.values()), ["brain", "brain", "reflex"])
        same = ask(sysblock("brain"), "one")                               # the same text on the other engine
        n = len(self.server(reflex).requests)
        reflex.complete(same, 20)
        self.assertNotIn("/slots/0?action=restore", [p for p, _ in self.server(reflex).requests[n:]])

    def test_the_same_engine_started_again_loads_instead_of_reading(self):
        system = sysblock("brain")
        e = self.make()
        e.complete(ask(system, "one"), 20)
        e.stop()                                                            # same Atlas run, the engine is restarted
        c = e.complete(ask(system, "two"), 20)
        self.assertEqual(self.server(e).posts(), ["/slots/0?action=restore", "/completion"])
        self.assertEqual(c.prompt_tokens, len(ask(system, "two")) - len(system))

    def test_many_threads_on_one_engine_keep_the_saved_files_true(self):
        e = self.make()
        e.start()
        blocks = [sysblock(f"role{i}", 900) for i in range(6)]
        threads = [threading.Thread(target=e.complete, args=(ask(b, "go"), 5)) for b in blocks]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        entries = list(e.library().entries.values())
        self.assertEqual(len(entries), 6)
        for x in entries:                                                   # each file holds exactly the text it is filed under
            text = (self.tmp / "kv" / x["file"]).read_text()
            self.assertEqual(kvlib.Library.key(x["sig"], text[:x["chars"]]), next(k for k, v in e.library().entries.items() if v is x))

    def test_a_damaged_index_is_ignored(self):
        (self.tmp / "kv").mkdir(exist_ok=True)
        (self.tmp / "kv" / "library.json").write_text("{not json")
        e = self.make()
        self.assertEqual(e.complete(ask(sysblock("brain"), "one"), 50).text, "ok")
        self.assertEqual(len(e.library().entries), 1)


def load_ab():
    import importlib.util
    spec = importlib.util.spec_from_file_location("engine_ab", ROOT / "bench" / "engine_ab.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


NOISY = """llama-bench.exe : load_backend: loaded RPC backend from C:\\x\\ggml-rpc.dll
    + CategoryInfo          : NotSpecified: (load_backend: l...:String) [], RemoteException
ggml_vulkan: 1 = AMD Radeon Pro WX3200 Graphics (AMD proprietary driver) | uma: 0 | rebar: 0 | fp16: 0 |
| model                          |       size |     params | backend    | ngl | threads | type_k | type_v |  fa | dev          | nopo |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | -----: | -----: | --: | ------------ | ---: | --------------: | -------------------: |
| qwen3 8B Q4_K - Medium         |   4.86 GiB |     8.19 B | Vulkan     |  20 |       4 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |           pp512 |         15.53 \u00b1 0.00 |
| qwen3 8B Q4_K - Medium         |   4.86 GiB |     8.19 B | Vulkan     |  20 |       4 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |            tg64 |          4.89 \u00b1 0.12 |
ggml_vulkan: Device memory allocation of size 319553536 failed.
ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory
llama_bench: error: failed to create context with model
"""


class EngineABTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.ab = load_ab()
        except FileNotFoundError:  # the A/B benchmark script lives in the research repository
            raise unittest.SkipTest("bench/engine_ab.py is in the research repository")

    def table(self, rows):
        head = "| model | size | params | backend | ngl | dev | nopo | test | t/s |\n| --- | ---: | ---: | --- | --: | --- | --: | --: | --: |\n"
        return head + "".join(f"| qwen3 8B | 4.86 GiB | 8.19 B | Vulkan | {n} | Vulkan1 | {o} | {t} | {v} \u00b1 0.00 |\n" for n, o, t, v in rows)

    def test_reads_the_real_table_of_this_build(self):
        rows = self.ab.parse_bench_md((ROOT / "bench" / "testA-results.md").read_text(encoding="utf-8-sig"))
        self.assertEqual(len(rows), 12)
        self.assertEqual((rows[0]["tps"], rows[0]["sd"], rows[0]["kind"], rows[0]["n"], rows[0]["ngl"]), (132.19, 0.12, "pp", 512, "99"))
        self.assertEqual((rows[7]["threads"], rows[7]["tps"], rows[7]["kind"]), ("4", 4.23, "tg"))

    def test_skips_engine_chatter_and_error_lines(self):
        rows = self.ab.parse_bench_md(NOISY)
        self.assertEqual([(r["kind"], r["tps"], r["sd"]) for r in rows], [("pp", 15.53, 0.0), ("tg", 4.89, 0.12)])
        self.assertEqual(self.ab.points(rows), {(20, 1): {"reads": 15.53, "writes": 4.89}})
        self.assertEqual(self.ab.points(rows, keys=("threads",)), {(4,): {"reads": 15.53, "writes": 4.89}})
        self.assertTrue(engine.CARD_FULL.search(NOISY))
        self.assertEqual(self.ab.parse_bench_md("no table here\n| a | b |\n"), [])

    def test_judgement_against_the_prediction(self):
        self.assertIn("as predicted (+0%)", self.ab.judge(3.87, 3.86))
        self.assertTrue(self.ab.judge(4.22, 4.74).startswith("roughly as predicted (-11%)"))
        self.assertTrue(self.ab.judge(2.0, 4.0).startswith("NOT as predicted"))
        self.assertEqual(self.ab.judge(None, 4.0), "not measured")
        self.assertEqual(self.ab.judge(4.0, None), "no prediction")

    def run_t1(self, w14off):
        text = self.table([(0, 0, "pp512", 21.70), (0, 0, "tg64", 2.52), (0, 1, "pp512", 13.13), (0, 1, "tg64", 3.87),
                           (14, 0, "pp512", 22.56), (14, 0, "tg64", 3.93), (14, 1, "pp512", 15.63), (14, 1, "tg64", w14off),
                           (20, 0, "pp512", 22.95), (20, 0, "tg64", 3.88), (20, 1, "pp512", 16.33), (20, 1, "tg64", 4.79)])
        a = {"m8": "m.gguf", "bench": lambda exe, args, limit, tag: {"rows": self.ab.parse_bench_md(text), "args": args}}
        return self.ab.t1(a, {})

    def test_t1_pass_and_kill_lines(self):
        r = self.run_t1(4.74)
        self.assertIn("PASS", r["verdict"])
        self.assertEqual(r["points"]["20,1"], {"reads": 16.33, "writes": 4.79})
        self.assertEqual(len(r["lines"]), 6)
        self.assertIn("model 5.11", r["lines"][5])
        self.assertIn("DEAD", self.run_t1(3.9)["verdict"])
        self.assertIn("UNCLEAR", self.run_t1(4.22)["verdict"])            # what was really measured on 2026-12-05
        self.assertEqual(r["args"][r["args"].index("-ngl") + 1], "0,14,20")
        self.assertEqual(r["args"][r["args"].index("-nopo") + 1], "0,1")

    def test_t1b_compares_with_normal_memory(self):
        res = {"T1": self.run_t1(4.22)}
        q8 = self.table([(14, 0, "pp512", 22.0), (14, 0, "tg64", 3.9), (20, 1, "pp512", 15.53), (20, 1, "tg64", 4.89)])
        a = {"m8": "m.gguf", "bench": lambda exe, args, limit, tag: {"rows": self.ab.parse_bench_md(q8), "args": args}}
        r = self.ab.t1b(a, res)
        self.assertIn("PASS", r["verdict"])
        self.assertEqual(r["args"][r["args"].index("-fa"):r["args"].index("-fa") + 6], ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"])
        bad = self.table([(20, 1, "pp512", 9.0), (20, 1, "tg64", 4.89)])
        a["bench"] = lambda exe, args, limit, tag: {"rows": self.ab.parse_bench_md(bad)}
        self.assertIn("FAIL", self.ab.t1b(a, res)["verdict"])
        self.assertIn("not comparable", self.ab.t1b(a, {})["verdict"])

    def test_leftovers_are_only_stopped_when_asked(self):
        stale = [{"pid": 30676, "ppid": 1, "exe": "", "started": None, "port": 8091, "name": "brain", "why": "the Atlas run that started it has ended"}]
        with mock.patch.object(engine, "list_servers", return_value=stale), mock.patch.object(engine, "stale_engines", return_value=stale), \
                mock.patch.object(engine, "port_listeners", return_value=set()), mock.patch.object(engine, "stop_stale", return_value=[30676]) as stop, \
                mock.patch.object(self.ab.time, "sleep"):
            r = self.ab.t0({"stop_stale": False, "dry": False, "ignore_busy": False}, {})
            self.assertEqual(stop.call_count, 0)
            self.assertTrue(r["blocked"])
            self.assertIn("NOT stopped", r["say"])
            self.assertIn("PID 30676", r["say"])
            self.ab.t0({"stop_stale": True, "dry": False, "ignore_busy": False}, {})
            stop.assert_called_once_with(stale)
            self.ab.t0({"stop_stale": True, "dry": True, "ignore_busy": False}, {})     # a dry run never stops anything
            self.assertEqual(stop.call_count, 1)

    def test_dry_run_shows_the_commands_and_runs_nothing(self):
        import contextlib
        import io
        buf = io.StringIO()
        with mock.patch.object(self.ab.subprocess, "run", side_effect=AssertionError("nothing may run")), \
                mock.patch.object(engine, "list_servers", return_value=[]), mock.patch.object(engine, "stale_engines", return_value=[]), \
                mock.patch.object(engine, "port_listeners", return_value=set()), \
                mock.patch.object(self.ab, "Engine", side_effect=AssertionError("no engine may start")), contextlib.redirect_stdout(buf):
            res = self.ab.main(["unit", "--dry-run"])
        out = buf.getvalue()
        self.assertEqual([k for k in res if k.startswith("T")], ["T0", "T1", "T1b", "T2", "T3", "T4", "T5", "T6"])
        self.assertIn("-dev Vulkan1 -t 4 -ngl 0,14,20 -nopo 0,1 -p 512 -n 64 -r 1 -o md", out)        # T1 as in the appendix
        self.assertIn("-t 4,8 -p 0 -n 96 -r 3 -o md", out)                                             # T2
        self.assertIn("hwsim.py --membench", out)                                                      # T3
        self.assertIn("would start candidate", out)
        self.assertIn("-dev Vulkan1 -ngl 20 -t 8 -tb 8 -c 8192 -np 2 --cache-ram 1024 --no-op-offload -fa on -ctk q8_0 -ctv q8_0", out)
        self.assertIn("--spec-draft-n-max 6 --poll 0 --spec-draft-poll 0", out)                        # T5
        self.assertIn("Qwen3-4B-Q4_K_M.gguf -dev Vulkan1 -t 4 -ngl 99 -nopo 0,1", out)                 # T6
        self.assertFalse((ROOT / "bench" / "engine_ab-unit.json").exists())


if __name__ == "__main__":
    unittest.main()
