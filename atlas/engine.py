"""Talks to llama.cpp's llama-server: start/stop, generate, and save/restore reading (KV cache).

Launch rules (HARDWARE-DESIGN action 1, after the 2026-12-05 leftover-engine fault):
  * look before starting: a port that already answers, or an engine nobody owns, is never used silently
    (config.ENGINE_GUARD: refuse | free | reuse | legacy);
  * every engine started here is stopped again: by stop(), at exit, on Ctrl+C / termination signals, and on
    Windows even when this Python process is killed (a "job" that closes with the process);
  * every engine started here is written to config.ENGINE_PIDS, so a later run can report leftovers.
"""
import atexit
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import config, kvlib, plan


def chat_prompt(system: str, turns: list[tuple[str, str]]) -> str:
    """Qwen chat format with thinking switched off (hidden thinking was the #1 time sink)."""
    out = system_block(system)
    for role, content in turns:
        out += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    return out + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def system_block(system: str) -> str:
    return f"<|im_start|>system\n{system}<|im_end|>\n"


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0       # tokens actually read (after cache reuse)
    gen_tokens: int = 0
    seconds: float = 0.0
    timings: dict = field(default_factory=dict)
    stop_type: str = ""          # llama-server's reason for stopping: eos / word / limit (n_predict reached or window full)
    truncated: bool = False      # the server had to cut the prompt or the answer to fit its window
    tokens_evaluated: int = 0    # prompt tokens the server counted, cached ones included
    n_predict: int = 0           # the limit actually sent (may be lower than asked: shrunk to fit the window)

    def hit(self, n: int | None = None) -> bool:
        """True when the answer was stopped by a limit and not by the model: the n_predict limit, or the window."""
        limit = self.n_predict or n
        return bool(self.stop_type == "limit" or self.truncated or (limit and self.gen_tokens >= limit))


def _completion(r: dict, extra: int, seconds: float, n_predict: int) -> Completion:
    t = r.get("timings", {})
    return Completion(r.get("content", ""), t.get("prompt_n", 0) + extra, t.get("predicted_n", 0), seconds, t,
                      str(r.get("stop_type") or ""), bool(r.get("truncated")),
                      int(r.get("tokens_evaluated") or 0), n_predict)


class ContextOverflow(RuntimeError):
    """The prompt plus the answer cannot fit the slot's window. Callers trim the materials and ask again."""

    def __init__(self, prompt_tokens: int, n_predict: int, ctx: int):
        self.prompt_tokens, self.n_predict, self.ctx = prompt_tokens, n_predict, ctx
        self.over = prompt_tokens + n_predict - (ctx - CTX_MARGIN)       # tokens that must go (at least)
        super().__init__(f"the prompt ({prompt_tokens} tokens) plus the answer ({n_predict}) does not fit the "
                         f"window of {ctx} tokens; about {self.over} tokens must be cut from the materials")


CTX_MARGIN = 16
MIN_ANSWER = 32          # a window with less room than this for the answer is an overflow, not a shrink


class EngineBusy(RuntimeError):
    """Another engine is in the way and the launcher was told not to share or ignore it."""


# ---------------------------------------------------------------- a read-only look at processes and ports
SERVER_EXE = "llama-server"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_K32 = {}


def _k32():
    """kernel32 with the argument types set (64-bit handles are cut short otherwise)."""
    if "k" not in _K32:
        import ctypes
        from ctypes import wintypes as w
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        H, D, B, P = w.HANDLE, w.DWORD, w.BOOL, ctypes.c_void_p
        for name, res, args in (
                ("OpenProcess", H, [D, B, D]), ("CloseHandle", B, [H]), ("GetExitCodeProcess", B, [H, P]),
                ("QueryFullProcessImageNameW", B, [H, D, w.LPWSTR, P]), ("GetProcessTimes", B, [H, P, P, P, P]),
                ("CreateToolhelp32Snapshot", H, [D, D]), ("Process32FirstW", B, [H, P]), ("Process32NextW", B, [H, P]),
                ("CreateJobObjectW", H, [P, w.LPCWSTR]), ("SetInformationJobObject", B, [H, ctypes.c_int, P, D]),
                ("AssignProcessToJobObject", B, [H, H])):
            fn = getattr(k, name)
            fn.restype, fn.argtypes = res, args
        _K32["k"] = k
    return _K32["k"]


def proc_info(pid: int):
    """{'pid', 'exe', 'started'} of a running process; None when it does not exist (or may not be looked at)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            exe = os.readlink(f"/proc/{pid}/exe") if os.path.exists(f"/proc/{pid}/exe") else ""
            return {"pid": pid, "exe": exe, "started": os.stat(f"/proc/{pid}").st_ctime if os.path.exists(f"/proc/{pid}") else None}
        except OSError:
            return None
    import ctypes
    from ctypes import wintypes as w
    k = _k32()
    h = k.OpenProcess(0x1000, False, pid)                       # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        code = w.DWORD()
        if not k.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != 259:     # 259 = still running
            return None
        buf, n = ctypes.create_unicode_buffer(1024), w.DWORD(1024)
        exe = buf.value if k.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)) else ""
        ft = [w.FILETIME() for _ in range(4)]
        started = None
        if k.GetProcessTimes(h, *[ctypes.byref(x) for x in ft]):
            started = ((ft[0].dwHighDateTime << 32) + ft[0].dwLowDateTime) / 1e7 - 11644473600.0
        return {"pid": pid, "exe": exe, "started": started}
    finally:
        k.CloseHandle(h)


def list_servers() -> list[dict]:
    """Every llama-server process of this project that is running now: [{'pid', 'ppid', 'exe', 'started'}]."""
    found = []
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes as w

        class Entry(ctypes.Structure):
            _fields_ = [("dwSize", w.DWORD), ("cntUsage", w.DWORD), ("th32ProcessID", w.DWORD),
                        ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", w.DWORD), ("cntThreads", w.DWORD),
                        ("th32ParentProcessID", w.DWORD), ("pcPriClassBase", w.LONG), ("dwFlags", w.DWORD),
                        ("szExeFile", w.WCHAR * 260)]
        k = _k32()
        snap = k.CreateToolhelp32Snapshot(0x2, 0)               # TH32CS_SNAPPROCESS
        if not snap or snap == ctypes.c_void_p(-1).value:
            return []
        try:
            e = Entry()
            e.dwSize = ctypes.sizeof(Entry)
            ok = k.Process32FirstW(snap, ctypes.byref(e))
            while ok:
                if e.szExeFile.lower() in (SERVER_EXE, SERVER_EXE + ".exe"):
                    found.append((e.th32ProcessID, e.th32ParentProcessID))
                ok = k.Process32NextW(snap, ctypes.byref(e))
        finally:
            k.CloseHandle(snap)
    else:
        try:
            txt = subprocess.run(["ps", "-eo", "pid=,ppid=,comm="], capture_output=True, text=True, timeout=5).stdout
        except Exception:
            return []
        for line in txt.splitlines():
            f = line.split(None, 2)
            if len(f) == 3 and f[2].strip().startswith(SERVER_EXE):
                found.append((int(f[0]), int(f[1])))
    out, home = [], str(config.ROOT / "engine").lower()
    for pid, ppid in found:
        info = proc_info(pid) or {"pid": pid, "exe": "", "started": None}
        if info["exe"] and home not in info["exe"].lower():
            continue                                             # somebody else's llama-server: not ours to judge
        out.append({**info, "ppid": ppid})
    return out


def parse_netstat(text: str, port: int) -> set:
    """PIDs listening on a TCP port, from `netstat -ano -p TCP` text (a listening row has remote port 0)."""
    pids = set()
    for line in text.splitlines():
        f = line.split()
        if (len(f) >= 5 and f[0].upper() == "TCP" and f[1].rsplit(":", 1)[-1] == str(port)
                and f[2].rsplit(":", 1)[-1] in ("0", "*") and f[-1].isdigit()):
            pids.add(int(f[-1]))
    return pids


def port_listeners(port: int):
    """PIDs listening on the port, or None when that cannot be found out."""
    if os.name != "nt":
        return None
    try:
        exe = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "netstat.exe")
        r = subprocess.run([exe, "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=15, creationflags=NO_WINDOW)
        return parse_netstat(r.stdout, port)
    except Exception:
        return None


def port_busy(port: int, host: str = "127.0.0.1") -> bool:
    """True when something already holds the port. Windows lets a second program listen on a port that is in
    use, so a new engine would start 'fine' and Atlas would then talk to the OLD one (the 2026-12-05 fault)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        s.bind((host, port))
        return False                       # nobody else holds it
    except OSError:
        pass
    finally:
        s.close()
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True                    # somebody answers
    except OSError:
        pass
    return bool(port_listeners(port))      # the port can also stay blocked for a moment after an engine was stopped


def free_port(start: int, avoid=()) -> int:
    for p in range(start + 1, start + 200):
        if p not in avoid and not port_busy(p):
            return p
    raise EngineBusy(f"no free port between {start + 1} and {start + 199}")


# ---------------------------------------------------------------- engines started by this process
_OWNED = {}                      # pid -> {"proc", "port", "name", "log"}
_OWNED_LOCK = threading.Lock()
_SHUTDOWN = threading.Event()    # set once the process is going down: nothing may be started any more
_CLEANUP = {"atexit": False, "signals": False, "previous": {}}
_JOB = {"tried": False, "handle": None}
_WARNED = set()


def _same(a, b) -> bool:
    """Two start times of the same process (unknown counts as the same)."""
    return a is None or b is None or abs(float(a) - float(b)) < 5


def _read_pids() -> list[dict]:
    try:
        rows = json.loads(config.ENGINE_PIDS.read_text(encoding="utf-8"))
        return [r for r in rows if isinstance(r, dict) and "pid" in r]
    except Exception:
        return []


def _write_pids(add=None, remove=()) -> None:
    """Keep the small 'engines started by Atlas' file current. Rows of engines that no longer run are dropped."""
    try:
        rows = []
        for r in _read_pids():
            if r["pid"] in remove:
                continue
            info = proc_info(r["pid"])
            if info and _same(info.get("started"), r.get("started")):
                rows.append(r)
        if add:
            rows = [r for r in rows if r["pid"] != add["pid"]] + [add]
        config.ENGINE_PIDS.parent.mkdir(parents=True, exist_ok=True)
        tmp = config.ENGINE_PIDS.with_name(config.ENGINE_PIDS.name + ".tmp")
        tmp.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        os.replace(tmp, config.ENGINE_PIDS)
    except Exception:
        pass                      # the file is a convenience; never fail a launch over it


def stale_engines() -> list[dict]:
    """Engines that still run although no live Atlas owns them: started by a run that has ended, by an older
    Atlas, or by hand. Engines of this process and of other live Atlas runs are not listed."""
    with _OWNED_LOCK:
        mine = set(_OWNED)
    known = {r["pid"]: r for r in _read_pids()}
    out = []
    for s in list_servers():
        if s["pid"] in mine:
            continue
        r = known.get(s["pid"])
        if r and _same(r.get("started"), s.get("started")):
            owner = proc_info(r.get("owner_pid"))
            if owner and _same(owner.get("started"), r.get("owner_started")):
                continue                                         # its Atlas run is still alive
            out.append({**s, "port": r.get("port"), "name": r.get("name"), "why": "the Atlas run that started it has ended"})
        else:
            out.append({**s, "port": None, "name": None, "why": "not started by this launcher (an older run, or by hand)"})
    return out


def describe(servers) -> str:
    def one(s):
        when = time.strftime("%H:%M", time.localtime(s["started"])) if s.get("started") else "time unknown"
        port = f", port {s['port']}" if s.get("port") else ""
        return f"PID {s['pid']} (started {when}{port}): {s.get('why', '')}".rstrip(": ")
    return "; ".join(one(s) for s in servers)


def stop_stale(servers=None) -> list[int]:
    """Stop leftover engines. Only ever called on purpose (bench/engine_ab.py --stop-stale, with the owner's OK)."""
    stopped = []
    for s in (stale_engines() if servers is None else servers):
        try:
            if os.name == "nt":
                r = subprocess.run(["taskkill", "/PID", str(s["pid"]), "/F"], capture_output=True, timeout=30, creationflags=NO_WINDOW)
                ok = r.returncode == 0
            else:
                os.kill(s["pid"], signal.SIGTERM)
                ok = True
            if ok:
                stopped.append(s["pid"])
        except Exception:
            pass
    _write_pids(remove=stopped)
    return stopped


def _stop_proc(p, wait: float = 20) -> None:
    try:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(wait)
            except Exception:
                p.kill()
                p.wait(5)
    except Exception:
        pass


def stop_all() -> None:
    """Stop every engine this process started (runs at exit and on Ctrl+C / termination signals)."""
    _SHUTDOWN.set()
    with _OWNED_LOCK:
        rows = list(_OWNED.items())
        _OWNED.clear()
    for _, r in rows:
        _stop_proc(r["proc"], 10)
        try:
            r["log"].close()
        except Exception:
            pass
    if rows:
        _write_pids(remove=[pid for pid, _ in rows])


def _on_signal(signum, frame):
    stop_all()
    if signum == getattr(signal, "SIGINT", None):
        _SHUTDOWN.clear()                  # a program that survives Ctrl+C may start engines again
    prev = _CLEANUP["previous"].get(signum)
    if callable(prev):
        prev(signum, frame)                # e.g. Python's own Ctrl+C handling -> KeyboardInterrupt
    elif prev != signal.SIG_IGN:
        raise SystemExit(128 + int(signum))


def install_cleanup() -> None:
    """Make sure stop_all() runs when the process ends. Signal handlers can only be set from the main thread."""
    if not _CLEANUP["atexit"]:
        _CLEANUP["atexit"] = True
        atexit.register(stop_all)
    if _CLEANUP["signals"] or threading.current_thread() is not threading.main_thread():
        return
    _CLEANUP["signals"] = True
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            prev = signal.getsignal(sig)
            if prev is not _on_signal:
                _CLEANUP["previous"][sig] = prev
                signal.signal(sig, _on_signal)
        except (ValueError, OSError):
            pass


def _job():
    """Windows only: a 'job' that stops every engine in it the moment this Python process ends, however it ends."""
    if _JOB["tried"]:
        return _JOB["handle"]
    _JOB["tried"] = True
    if os.name != "nt" or not config.ENGINE_JOB:
        return None
    try:
        import ctypes
        from ctypes import wintypes as w

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", w.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]

        class Extended(ctypes.Structure):
            _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]
        k = _k32()
        h = k.CreateJobObjectW(None, None)
        if not h:
            return None
        info = Extended()
        info.Basic.LimitFlags = 0x2000                           # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info)):   # 9 = extended limits
            k.CloseHandle(h)
            return None
        _JOB["handle"] = h
    except Exception:
        return None
    return _JOB["handle"]


def adopt(proc) -> bool:
    """Tie a child process to this Python process: when we go, it goes (best effort; False if not possible)."""
    h = _job()
    if not h:
        return False
    try:
        return bool(_k32().AssignProcessToJobObject(h, int(proc._handle)))
    except Exception:
        return False


CARD_FULL = re.compile(r"ErrorOutOfDeviceMemory|Device memory allocation of size \d+ failed|"
                       r"failed to allocate Vulkan\w* buffer", re.I)


def fewer_layers(args, step: int = 2):
    """The same options with fewer layers on the card; None when there is nothing sensible to reduce
    (no -ngl, or -ngl 99 = "everything", where the real number of layers is not known here)."""
    a = list(args)
    try:
        i = a.index("-ngl")
        n = int(a[i + 1])
    except (ValueError, IndexError):
        return None
    if n > 60 or n - step < 1:
        return None
    a[i + 1] = str(n - step)
    return a


def free_ram_gb():
    """Free physical memory in GB, or None when it cannot be read (the caller then just tries)."""
    return config.free_ram_gb()


class Engine:
    def __init__(self, name: str, model: Path, port: int, args: list[str], fallback_args=None):
        self.name, self.model, self.port = name, model, port
        self.args, self.fallback_args = args, fallback_args
        self.url = f"http://127.0.0.1:{port}"
        self.proc = None
        self.load_seconds = None
        self.max_predict_s = None    # writing-time limit per call (llama-server t_max_predict_ms); None = no limit
        self.restore_note = ""
        self.launch_note = ""        # what the launcher had to do differently (other port, reused engine, leftovers)
        self.external = False        # True = using an engine this run did not start (ENGINE_GUARD=reuse)
        self._lock = threading.Lock()
        self._abort = False
        self._log = None
        self._slot0 = ""             # the text slot 0 holds, as far as Atlas knows (saved-reading library)
        self._cache_prefix_ok = True # False once the server refused to save a slot (atlas/cache.py then skips prefixes)
        self._tokenize_ok = None     # None = not asked yet, True/False = the server has / lacks /tokenize
        self._many_lock = threading.Lock()   # complete_many / complete_parallel use slots 1..n and one fork file
        self._slot_lock = threading.Lock()   # library on: one user of slot 0 at a time, so a saved file holds what its name says
        install_cleanup()

    def slot_ctx(self):
        """Tokens of window ONE slot has: -c divided by -np, from the launch options; None when they do not say."""
        a = list(self.args)
        try:
            c = int(a[a.index("-c") + 1])
            n = int(a[a.index("-np") + 1]) if "-np" in a else 1
        except (ValueError, IndexError):
            return None
        return c // max(n, 1)

    # ---------- lifecycle ----------
    def start(self, timeout: float = 300) -> None:
        with self._lock:             # two threads (warm-up + first request) must not start two engines
            if (self.proc and self.proc.poll() is None) or self.external:
                return
            queue = ([self.args] + list(getattr(self.args, "fallbacks", ()))
                     + ([self.fallback_args] if self.fallback_args else []))
            tried, steps, why = [], 0, ""
            try:
                while queue:
                    args = queue.pop(0)
                    if args in tried:
                        continue
                    tried.append(args)
                    if self._abort or _SHUTDOWN.is_set():
                        raise RuntimeError(f"{self.name} engine was stopped while starting")
                    if self._launch(args, timeout):
                        if len(tried) > 1 and not self.external:
                            self.args = args         # a restart goes straight to what worked
                            self.launch_note = ((self.launch_note + "; " if self.launch_note else "")
                                                + f"the planned options did not start ({why or 'see log'}); "
                                                  f"running with: {' '.join(map(str, args))}")
                        return
                    why = self._why_failed()
                    if why.startswith("the card ran out of memory") and steps < config.NGL_RETRIES:
                        fewer = fewer_layers(args)   # e.g. 20 -> 18 -> 16 layers on the card
                        if fewer:
                            steps += 1
                            queue.insert(0, fewer)
            except EngineBusy as e:
                if self.name not in _WARNED:      # callers often swallow errors (warm-up): say it once, loudly
                    _WARNED.add(self.name)
                    print(f"\nAtlas engine guard: {e}\n", file=sys.stderr, flush=True)
                raise
            raise RuntimeError(f"{self.name} engine failed to start{' (' + why + ')' if why else ''}; "
                               f"see {self._log_path()}")

    def _why_failed(self) -> str:
        """One line from the engine's own log about a start that failed."""
        try:
            text = self._log_path().read_text(encoding="utf-8", errors="replace")[-6000:]
        except OSError:
            return ""
        if CARD_FULL.search(text):
            return "the card ran out of memory"
        lines = [ln.strip() for ln in text.splitlines() if re.search(r"error|invalid|failed", ln, re.I)]
        return lines[-1][:160] if lines else ""

    def _log_path(self) -> Path:
        default = {"brain": config.BRAIN_PORT, "reflex": config.REFLEX_PORT}.get(self.name, self.port)
        return config.LOGS / (f"{self.name}.log" if self.port == default else f"{self.name}-{self.port}.log")

    def _healthy(self, timeout: float = 2) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def _guard(self) -> bool:
        """Look before starting. True = use the engine that is already on the port (asked for with 'reuse')."""
        policy = config.ENGINE_GUARD
        if policy == "legacy":
            return False
        how = ("Choose one: stop it (PowerShell: Stop-Process -Id <PID>, or python bench/engine_ab.py --stop-stale); "
               "or set ATLAS_ENGINE_GUARD=free to start on another port; or ATLAS_ENGINE_GUARD=reuse to use the "
               "engine that is already there on purpose.")
        stale = stale_engines()
        if port_busy(self.port):
            pids = port_listeners(self.port) or set()
            with _OWNED_LOCK:
                ours = sorted(pids & set(_OWNED))
            holders = [{**(proc_info(p) or {"pid": p, "started": None}), "pid": p, "port": self.port,
                        "why": "started earlier by this same run" if p in ours else "not started by this run"}
                       for p in sorted(pids)]
            who = describe(holders) if holders else "a program that could not be identified"
            if policy == "reuse":
                t0 = time.time()
                while time.time() - t0 < 60:
                    if self._healthy():
                        self.external = True
                        self.launch_note = (f"using the engine already on port {self.port} on purpose ({who}); "
                                            "its options may differ from this run's, and it is not stopped at the end")
                        return True
                    time.sleep(1)
                raise EngineBusy(f"{self.name} engine not started: port {self.port} is in use ({who}) but no ready "
                                 f"engine answers there. {how}")
            if policy == "free":
                with _OWNED_LOCK:
                    taken = {r["port"] for r in _OWNED.values()}
                old, self.port = self.port, free_port(self.port, taken)
                self.url = f"http://127.0.0.1:{self.port}"
                self.launch_note = f"port {old} was in use ({who}); the {self.name} engine of this run uses port {self.port}"
            else:
                raise EngineBusy(f"{self.name} engine not started: port {self.port} is already in use ({who}). Atlas "
                                 f"does not share an engine it did not start: its options and its memory may be "
                                 f"old. {how}")
        if stale:
            text = f"leftover engines are running and hold memory: {describe(stale)}"
            if policy == "refuse":
                raise EngineBusy(f"{self.name} engine not started: {text}. {how}")
            self.launch_note = (self.launch_note + "; " if self.launch_note else "") + "warning: " + text
        return False

    def _launch(self, args, timeout) -> bool:
        config.LOGS.mkdir(parents=True, exist_ok=True)
        config.KV.mkdir(parents=True, exist_ok=True)
        self._drop()                                             # a process that died earlier
        if self._guard():
            return True
        if _SHUTDOWN.is_set():
            return False
        log = open(self._log_path(), "w", encoding="utf-8")
        cmd = [str(config.SERVER), "-m", str(self.model), "--port", str(self.port),
               "--slot-save-path", str(config.KV)] + list(args)
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
        self.proc, self._log = p, log
        adopt(p)
        with _OWNED_LOCK:
            _OWNED[p.pid] = {"proc": p, "port": self.port, "name": self.name, "log": log}
        _write_pids(add={"pid": p.pid, "name": self.name, "port": self.port, "model": str(self.model),
                         "started": (proc_info(p.pid) or {}).get("started") or time.time(), "owner_pid": os.getpid(),
                         "owner_started": (proc_info(os.getpid()) or {}).get("started"), "args": list(args)})
        while time.time() - t0 < timeout:
            if p.poll() is not None or self._abort:
                self._drop()
                return False
            if self._healthy():
                others = (port_listeners(self.port) or set()) - {p.pid} if config.ENGINE_GUARD != "legacy" else set()
                if others:                                       # a second program opened the same port meanwhile
                    self._drop()
                    raise EngineBusy(f"{self.name} engine stopped again: another program (PID "
                                     f"{', '.join(map(str, sorted(others)))}) listens on port {self.port} too, so "
                                     "requests could reach the wrong engine. Run one Atlas at a time, or set "
                                     "ATLAS_ENGINE_GUARD=free.")
                self.load_seconds = round(time.time() - t0, 1)
                return True
            time.sleep(0.5)
        self._drop()
        return False

    def _drop(self) -> None:
        """Stop this engine's process (if any) and forget it everywhere."""
        p, self.proc = self.proc, None
        self._slot0 = ""             # a new engine process starts with an empty memory
        self._tokenize_ok = None
        if p is not None:
            _stop_proc(p)
            with _OWNED_LOCK:
                _OWNED.pop(p.pid, None)
            _write_pids(remove=[p.pid])
        if self._log is not None:
            try:
                self._log.close()
            except Exception:
                pass
            self._log = None

    def stop(self) -> None:
        self._abort = True           # a start() in another thread gives up instead of trying the fallback
        p = self.proc
        if p is not None:
            _stop_proc(p)
        with self._lock:
            self._drop()
            self.external = False
            self._abort = False

    # ---------- generation ----------
    def _post(self, path: str, body: dict, timeout: float = 1800) -> dict:
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def count_tokens(self, prompt: str) -> int:
        """Tokens of a prompt: the server's own /tokenize when it has one, else an estimate (plan.tokens)."""
        if self._tokenize_ok is not False:
            try:
                r = self._post("/tokenize", {"content": prompt}, timeout=60)
                self._tokenize_ok = True
                return len(r["tokens"])
            except Exception:
                self._tokenize_ok = False
        return int(plan.tokens(prompt)) + 8

    def fit_room(self, prompt: str, n_predict: int) -> tuple:
        """-> (n_predict to send, prompt tokens). Ensures prompt + n_predict <= the slot's window - 16: shrinks
        n_predict; raises ContextOverflow when even MIN_ANSWER tokens do not fit."""
        ctx = self.slot_ctx()
        if not ctx or n_predict <= 0:
            return n_predict, 0
        p = self.count_tokens(prompt)
        room = ctx - CTX_MARGIN - p
        if room >= n_predict:
            return n_predict, p
        if room < min(n_predict, MIN_ANSWER):
            raise ContextOverflow(p, n_predict, ctx)
        return room, p

    def complete(self, prompt: str, n_predict: int = 512, schema: dict | None = None) -> Completion:
        self.start()
        n_predict, _ = self.fit_room(prompt, n_predict)
        body = {"prompt": prompt, "n_predict": n_predict, **config.sampling_params(),
                "cache_prompt": True, "id_slot": 0}
        if schema:
            body["json_schema"] = schema   # grammar: the engine writes the fixed JSON parts itself
        timeout = 1800
        if self.max_predict_s:
            body["t_max_predict_ms"] = int(self.max_predict_s * 1000)
            timeout = self.max_predict_s + 900          # + reading the prompt; a grinding laptop is cut off here at the latest
        t0 = time.time()
        if config.KV_LIB:
            with self._slot_lock:
                extra = self._reuse_reading(prompt)
                r = self._post("/completion", body, timeout=timeout)
                self._slot0 = prompt + r.get("content", "")
        else:
            extra, r = 0, self._post("/completion", body, timeout=timeout)
        return _completion(r, extra, round(time.time() - t0, 2), n_predict)

    def _fork(self, base: dict, prompt: str, n: int) -> str:
        """Read `prompt` once in slot 1 and copy it to slots 2..n through a saved-reading file of its own (unique per
        call, removed afterwards). Returns "" when no fork was possible (each slot then reads the prompt itself)."""
        name = f"fork-{uuid.uuid4().hex[:12]}.bin"
        try:
            self._post("/completion", {**base, "prompt": prompt, "n_predict": 1, "temperature": 0, "id_slot": 1})
            self._post("/slots/1?action=save", {"filename": name})
            for i in range(2, n + 1):
                self._post(f"/slots/{i}?action=restore", {"filename": name})
            return name
        except Exception:
            return ""                # no fork possible: slower, still correct
        finally:
            try:
                (config.KV / name).unlink()
            except OSError:
                pass

    def complete_many(self, prompt: str, n: int, n_predict: int = 700, temperature: float | None = None,
                      stop: list | None = None) -> list[Completion]:
        """n different candidates for the same prompt, written at the same time in n server slots.
        Slot 0 stays reserved for the brain's own conversation (so its reading is never lost);
        candidates use slots 1..n. The prompt is read ONCE (slot 1), then copied to the other slots via a saved-reading file
        ("fork by restore"), so the extra candidates cost only their writing."""
        import concurrent.futures as cf
        self.start()
        n_predict, _ = self.fit_room(prompt, n_predict)
        base = {"cache_prompt": True, "stop": stop or ["<|im_end|>"]}
        with self._many_lock:
            if n > 1:
                self._fork(base, prompt, n)

            def one(i):
                t0 = time.time()
                if temperature is not None:
                    samp = {"temperature": temperature if n > 1 else 0, "seed": 1000 + i}
                elif n > 1 and config.SAMPLING == "greedy":
                    samp = {"temperature": 0.8, "seed": 1000 + i}      # the old way to get different candidates
                else:
                    samp = config.sampling_params(seed_offset=i)
                r = self._post("/completion", {**base, "prompt": prompt, "n_predict": n_predict, "id_slot": i + 1, **samp})
                return _completion(r, 0, round(time.time() - t0, 2), n_predict)

            with cf.ThreadPoolExecutor(n) as ex:
                return list(ex.map(one, range(n)))

    def complete_parallel(self, prompts: list, n_predicts: list, stop: list | None = None) -> list[Completion]:
        """Different prompts at the same time, one per server slot (1..n; slot 0 stays the brain's own). Used by the
        compiler ("compile" switch): its prompts start with the same text, which is read once in slot 1 and copied to the
        other slots like complete_many does, so each section costs only its own part. Not covered by the fake-server tests."""
        import concurrent.futures as cf
        import os.path
        self.start()
        base = {"cache_prompt": True, "stop": stop or ["<|im_end|>"]}
        n = len(prompts)
        n_predicts = [self.fit_room(p, k)[0] for p, k in zip(prompts, n_predicts)]
        common = os.path.commonprefix(prompts)
        with self._many_lock:
            if n > 1 and len(common) > 200:
                self._fork(base, common, n)

            def one(i):
                t0 = time.time()
                r = self._post("/completion", {**base, "prompt": prompts[i], "n_predict": n_predicts[i], "id_slot": i + 1,
                                               **config.sampling_params(seed_offset=i)})
                return _completion(r, 0, round(time.time() - t0, 2), n_predicts[i])

            with cf.ThreadPoolExecutor(n) as ex:
                return list(ex.map(one, range(n)))

    # ---------- saved reading of a slot (used by the 8B swap and the SSD cache) ----------
    def save_slot(self, filename: str, slot: int = 0) -> None:
        self._post(f"/slots/{slot}?action=save", {"filename": filename})

    def restore_slot(self, filename: str, slot: int = 0) -> None:
        self._post(f"/slots/{slot}?action=restore", {"filename": filename})

    def read_prefix(self, text: str) -> int:
        """Have slot 0 read `text` (one token is written and thrown away). -> tokens read."""
        self.start()
        body = {"prompt": text, "n_predict": 1, "temperature": 0, "cache_prompt": True, "id_slot": 0}
        with self._slot_lock:
            r = self._post("/completion", body)
            self._slot0 = text
        return r.get("timings", {}).get("prompt_n", 0)

    # ---------- never re-read: saved reading on the SSD ----------
    def library(self):
        return kvlib.open_library(config.KV, config.KV_LIB_MB)

    def _signature(self) -> str:
        """The engine fingerprint: what a saved reading depends on. The model file (path, size, modification time),
        the options that change the shape of the short-term memory (-c, -np, -ctk, -ctv, -fa, -md), the llama.cpp build
        and the prompt-format version. A reading saved under another signature is never offered to this engine."""
        a = [str(x) for x in self.args]
        stat = {}
        for key, path in (("model", self.model), ("build", config.SERVER)):
            try:
                st = os.stat(path)
                stat[key] = f"{st.st_size}-{int(st.st_mtime)}"
            except OSError:
                stat[key] = "0-0"
        return "|".join([self.name, str(self.model), stat["model"]]
                        + [a[a.index(f) + 1] if f in a[:-1] else "" for f in ("-c", "-np", "-ctk", "-ctv", "-fa", "-md")]
                        + ["build=" + stat["build"], "fmt=" + config.PROMPT_FORMAT])

    def fingerprint(self) -> str:
        """Short hash of _signature(): the F of the SSD cache (atlas/cache.py) and of saved-reading file names."""
        return hashlib.sha256(self._signature().encode("utf-8")).hexdigest()[:16]

    def _reuse_reading(self, prompt: str) -> int:
        """Saved-reading library, before a request on slot 0: (1) if the library holds a longer beginning of this
        prompt than the slot does, load it; (2) if a beginning of this prompt has now been sent twice (or is a
        system block seen for the first time), read just that beginning and save it. Returns the tokens read
        here. Any failure only means the prompt is read the normal way."""
        read = 0
        try:
            lib, sig = self.library(), self._signature()
            hit = lib.find(sig, prompt)
            if hit and hit["chars"] >= kvlib.common(prompt, self._slot0) + lib.min_gain:
                try:
                    self._post("/slots/0?action=restore", {"filename": hit["file"]})
                    self._slot0 = prompt[:hit["chars"]]
                    lib.used(hit)
                except Exception:
                    lib.drop(hit)            # the engine would not load it (other options, damaged file)
                    hit = None
            cut = lib.worth_saving(sig, prompt, hit["chars"] if hit else 0)
            if cut:
                head = prompt[:cut]
                try:
                    r = self._post("/completion", {"prompt": head, "n_predict": 1, "temperature": 0,
                                                   "cache_prompt": True, "id_slot": 0})
                    read = r.get("timings", {}).get("prompt_n", 0)
                    self._slot0 = head
                    name = lib.filename(self.name, sig, head)
                    self._post("/slots/0?action=save", {"filename": name})
                    lib.add(sig, head, name)
                except Exception:
                    lib.save_failed(sig, head)
            lib.remember(sig, prompt)
        except Exception:
            pass
        return read

    def warm_prefix(self, prefix: str) -> str:
        """Make sure the fixed start of every prompt is already 'read'.
        First time: read it and save to disk. Later (even after restart): reload from disk."""
        self.start()
        if config.KV_LIB:
            with self._slot_lock:
                t0, before = time.time(), dict(self.library().stats)
                read = self._reuse_reading(prefix)
                after = dict(self.library().stats)
            self.restore_note = (f"restored saved reading in {time.time() - t0:.2f}s (library)" if after["restored"] > before["restored"]
                                 else f"read + saved prefix in {time.time() - t0:.1f}s (library)" if after["saved"] > before["saved"]
                                 else f"prefix already known ({read} tokens read)")
            return self.restore_note
        key = hashlib.sha256((self._signature() + "\n" + prefix).encode()).hexdigest()[:16]
        fname = f"{self.name}-{key}.bin"
        t0 = time.time()
        if (config.KV / fname).exists():
            try:
                self._post("/slots/0?action=restore", {"filename": fname})
                self.restore_note = f"restored saved reading in {time.time() - t0:.2f}s"
                return self.restore_note
            except Exception:
                pass
        self._post("/completion", {"prompt": prefix, "n_predict": 1, "cache_prompt": True, "id_slot": 0})
        self._post("/slots/0?action=save", {"filename": fname})
        self.restore_note = f"read + saved prefix in {time.time() - t0:.1f}s"
        return self.restore_note
