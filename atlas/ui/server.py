"""The Atlas app: a small local web server + an Edge app window (no browser bars). Nothing leaves the laptop except
research search words (Wikipedia / OpenAlex) and websites you ask it to open.

Run:  .venv\\Scripts\\python -m atlas.ui      (or double-click Atlas.bat)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from atlas import assistant, services

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PORT = int(os.environ.get("ATLAS_APP_PORT", "8765"))
_last_ping = [time.time()]
_window = [None]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        if self.path in ("/favicon.ico", "/yuna.png"):
            b = (HERE / ("yuna.ico" if self.path.endswith(".ico") else "yuna.png")).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/x-icon" if self.path.endswith(".ico") else "image/png")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        if self.path in ("/", "/index.html", "/buddy"):
            b = (HERE / ("buddy.html" if self.path == "/buddy" else "index.html")).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")  # always the newest page (the buddy window kept old copies)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif self.path.startswith("/api/chats"):
            self._json({"chats": conversations()})
        elif self.path.startswith("/api/chat?"):
            import urllib.parse
            cid = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("id", [""])[0]
            self._json({"items": [r for r in all_records() if r["chat"] == cid]})
        elif self.path.startswith("/api/history"):
            self._json({"items": recent_chats(40)})
        elif self.path == "/api/health":
            self._json({"brain": services._up(services.LLM + "/health"), "ears": services._up(services.EARS + "/")})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        _last_ping[0] = time.time()
        if self.path == "/api/ping":
            return self._json({"ok": True})
        if self.path == "/api/warm":
            threading.Thread(target=services.warm_voice, daemon=True).start()
            threading.Thread(target=lambda: (services.start_brain(), services.start_ears(), warm_planner()), daemon=True).start()
            return self._json({"ok": True})
        if self.path == "/api/voice":
            try:
                wav = self._body()
                text = services.transcribe(wav)
                keep_recording(wav, text)
                return self._json({"text": text})
            except Exception as e:
                return self._json({"error": str(e)}, 500)
        if self.path == "/api/speak":  # one sentence -> natural offline voice (Piper), WAV bytes
            d = json.loads(self._body() or b"{}")
            try:
                b = services.speak(d.get("text", ""), d.get("voice") or "af_heart")
            except Exception as e:
                return self._json({"error": str(e)}, 500)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        if self.path == "/api/send":  # the owner pressed Send on a draft card
            d = json.loads(self._body() or b"{}")
            print(time.strftime("%H:%M:%S"), "owner pressed Send:", d.get("id"), flush=True)
            try:
                return self._json({"ok": True, "text": assistant.send_draft(d.get("id", ""), d.get("to", ""),
                                                                              d.get("subject", ""), d.get("body", ""))})
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 400)
        if self.path == "/api/notepad":
            d = json.loads(self._body() or b"{}")
            try:
                return self._json({"path": assistant.put_in_notepad(d.get("text", ""), d.get("title") or "atlas")})
            except Exception as e:
                return self._json({"error": str(e)}, 500)
        if self.path == "/api/ask":
            d = json.loads(self._body() or b"{}")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            lock = threading.Lock()

            record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": d.get("source", "window"), "chat": str(d.get("chat_id") or "")[:40], "you": d.get("text", ""), "atlas": []}

            def emit(ev):
                if ev.get("type") in ("say", "done"):
                    record["atlas"].append(ev.get("text", ""))
                elif ev.get("type") == "confirm":
                    record["atlas"].append("(draft to %s) %s" % (ev.get("to", ""), ev.get("body", "")))
                elif ev.get("type") == "error":
                    record["atlas"].append("Oops: " + ev.get("text", ""))
                elif ev.get("type") == "end":
                    save_chat(record)
                with lock:
                    try:
                        self.wfile.write((json.dumps(ev) + "\n").encode())
                        self.wfile.flush()
                    except OSError:
                        pass
            print(time.strftime("%H:%M:%S"), "asked:", repr(d.get("text", "")[:200]),
                  "->", assistant.route(d.get("text", ""), d.get("last") or "")[0], flush=True)
            assistant.handle(d.get("text", ""), emit, d.get("history") or [], d.get("last") or "")
            return
        self._json({"error": "not found"}, 404)


CHATS = ROOT / "workspace" / "chats"


def save_chat(record: dict) -> None:
    """Every request and Atlas's answers, one line per exchange, one file per day (workspace/chats, on this laptop)."""
    try:
        CHATS.mkdir(parents=True, exist_ok=True)
        with (CHATS / (record["time"][:10] + ".jsonl")).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        print("could not save chat:", e, flush=True)


def recent_chats(n: int = 40) -> list[dict]:
    out = []
    for p in sorted(CHATS.glob("*.jsonl"))[-7:]:
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out[-n:]


def all_records(days: int = 90) -> list[dict]:
    """Every saved exchange (oldest first), each with a conversation id. Old lines saved before conversations existed
    are grouped by source and a 30-minute gap."""
    out, last = [], {}
    for p in sorted(CHATS.glob("*.jsonl"))[-days:]:
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not r.get("chat"):
                src = r.get("source", "window")
                t = time.mktime(time.strptime(r["time"], "%Y-%m-%d %H:%M:%S"))
                prev = last.get(src)
                if not prev or t - prev[0] > 1800:
                    prev = (t, "auto-%s-%s" % (src, r["time"].replace(" ", "_").replace(":", "")))
                last[src] = (t, prev[1])
                r["chat"] = prev[1]
            out.append(r)
    return out


def conversations() -> list[dict]:
    """One entry per conversation, newest first: title = its first request."""
    convs = {}
    for r in all_records():
        if r.get("source") == "test":  # my own test runs, not the owner's chats
            continue
        c = convs.get(r["chat"])
        if not c:
            c = convs[r["chat"]] = {"id": r["chat"], "title": " ".join(r.get("you", "").split())[:60] or "(voice)",
                                    "started": r["time"], "source": r.get("source", "window"), "count": 0, "text": ""}
        c["count"] += 1
        c["updated"] = r["time"]
        c["text"] = (c["text"] + " " + r.get("you", "") + " " + " ".join(r.get("atlas", [])))[-4000:]
    return sorted(convs.values(), key=lambda c: c["updated"], reverse=True)


def warm_planner() -> None:
    """Read the planner's fixed instructions now (saved to disk), so the first real request plans in ~3-6 s."""
    try:
        from atlas import agent
        agent.plan("hello")
    except Exception as e:
        print("planner warm-up failed:", e, flush=True)


def keep_recording(wav: bytes, text: str, keep: int = 30) -> None:
    """Keep the last 30 voice commands on this laptop (workspace/voice/heard, never uploaded) to find mishearings."""
    d = ROOT / "workspace" / "voice" / "heard"
    d.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y%m%d_%H%M%S")
    (d / (stem + ".wav")).write_bytes(wav)
    (d / (stem + ".txt")).write_text(text, encoding="utf-8")
    print(time.strftime("%H:%M:%S"), "heard (%.1f s of audio): %r" % (max(0, len(wav) - 44) / 32000, text), flush=True)
    for old in sorted(d.glob("*.wav"))[:-keep]:  # Atlas's own recordings only
        old.unlink(missing_ok=True)
        old.with_suffix(".txt").unlink(missing_ok=True)


def find_edge() -> str | None:
    for p in (shutil.which("msedge"), r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"):
        if p and Path(p).exists():
            return p
    return None


def open_window(url: str):
    edge = find_edge()
    if not edge:
        import webbrowser
        webbrowser.open(url)
        return None
    prof = ROOT / "workspace" / "app_profile"  # the app's own Edge profile: its mic permission stays separate
    return subprocess.Popen([edge, "--app=" + url, "--window-size=1200,820", "--user-data-dir=" + str(prof),
                             "--no-first-run", "--no-default-browser-check", "--autoplay-policy=no-user-gesture-required"])


def main():
    if sys.stdout:  # pythonw (no console) has no stdout
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    else:  # started from the desktop icon: keep a log so problems can be found
        (ROOT / "bench" / "logs").mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(ROOT / "bench" / "logs" / "app_ui.log", "a", encoding="utf-8", buffering=1)
        print("\n--- Atlas start", time.strftime("%Y-%m-%d %H:%M:%S"))
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d/" % PORT
    print("Atlas is running at", url)
    if not os.environ.get("ATLAS_NO_WINDOW") and not os.environ.get("ATLAS_CLASSIC"):
        # default (2026-12-10): the floating buddy in the screen corner; the full window opens from its toolbar
        from atlas.ui import buddy
        try:
            buddy.run(url, on_full=lambda: open_window(url), on_quit=lambda: None)
        except Exception as e:
            print("buddy failed, opening the full window instead:", e, flush=True)
            _window[0] = open_window(url)
        else:
            print("Atlas buddy closed; stopping engines.")
            services.stop_all()
            srv.shutdown()
            return
    if not os.environ.get("ATLAS_NO_WINDOW"):
        _window[0] = open_window(url)
    try:
        # Stay up while the Atlas window is open. Edge slows timers in background windows, so page pings are only a
        # fallback (10 min) when there is no window process to watch (2026-12-10: 45 s of silence closed Atlas).
        win, started = _window[0], time.time()
        while True:
            if win is not None:
                if win.poll() is not None:
                    if time.time() - started < 15:  # Edge handed the window to an already-running copy: use pings
                        win = None
                        continue
                    break
            elif time.time() - _last_ping[0] > 600:
                break
            time.sleep(2)
    except KeyboardInterrupt:
        pass
    print("Atlas window closed; stopping engines.")
    services.stop_all()
    srv.shutdown()


if __name__ == "__main__":
    main()
