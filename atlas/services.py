"""Background engines for the Atlas app: the writing model (Qwen3.5-4B on llama.cpp) and the ears (whisper.cpp).
Started hidden on demand, stopped when the app closes. Streaming chat helper for the UI."""
from __future__ import annotations

import json
import subprocess
import importlib.util
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

from atlas import hostos

ROOT = Path(__file__).resolve().parent.parent
LLM = "http://127.0.0.1:8792"
EARS = "http://127.0.0.1:8793"
NO_WINDOW = hostos.NO_WINDOW  # hide engine windows on Windows (0 = nothing to hide elsewhere)
LOGS = ROOT / "bench" / "logs"

LLM_CMD = [str(ROOT / "engine/b13098/vulkan/llama-server.exe"), "-m", str(ROOT / "models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf"),
           "-dev", "Vulkan1", "-ngl", "99", "--no-op-offload", "-t", "2", "--poll", "0", "-c", "8192", "-np", "1", "-fa", "on",
           "--port", "8792", "--jinja", "--slot-save-path", str(ROOT / "workspace" / "kv")]
GGUF = ROOT / "models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf"
if hostos.IS_WIN and (GGUF.with_name("tokenizer.json")).is_file() and importlib.util.find_spec("llguidance") \
        and importlib.util.find_spec("numpy"):
    # 2026-12-11: llama.cpp's own library inside atlas/mlxserver.py instead of llama-server. Same engine and model,
    # same HTTP interface, but every word goes through the engine's fast writing path (~119 vs ~160 ms per word
    # when written word by word) and full word scores are available (contrastive writing). Old command = fallback.
    LLM_CMD = [sys.executable, "-m", "atlas.mlxserver", "--engine", "llamacpp", "--model", str(GGUF),
               "--tokenizer", str(GGUF.with_name("tokenizer.json")), "-c", "8192", "--port", "8792",
               "--slot-save-path", str(ROOT / "workspace" / "kv")]
    SMALL = ROOT / "models/qwen3.5-0.8b/Qwen3.5-0.8B-Q8_0.gguf"
    if SMALL.is_file():  # contrastive writing for posts (loaded on first use, on the processor)
        LLM_CMD += ["--small", str(SMALL)]
EARS_CMD = [str(ROOT / "engine/whisper/Release/whisper-server.exe"), "-m", str(ROOT / "models/whisper/ggml-base.en-q5_1.bin"),
            "-t", "4", "--port", "8793", "-l", "en", "-nt", "-ac", "768"]
# -l en: no language-guessing pass; -nt: no timestamps; -ac 768: listen window ~15 s; base.en (2026-12-10): 5 s -> 1.3 s, same accuracy on commands
MLX_MODEL = ROOT / "models" / "qwen3.5-4b-mlx"
if hostos.IS_MAC:
    if (MLX_MODEL / "model.safetensors").is_file():
        # Apple Silicon (2026-12-11): MLX, Apple's own engine (owner measured ~2x llama.cpp on an 8 GB M1).
        # atlas/mlxserver.py speaks the same small HTTP interface as llama-server, so nothing else changes.
        LLM_CMD = [sys.executable, "-m", "atlas.mlxserver", "--model", str(MLX_MODEL), "--port", "8792",
                   "--slot-save-path", str(ROOT / "workspace" / "kv")]
    else:  # Intel Macs (MLX needs Apple Silicon) and older installs: llama.cpp's macOS build (Metal on Apple Silicon)
        LLM_CMD = [str(ROOT / "engine/mac/llama/llama-server"), "-m", str(ROOT / "models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf"),
                   "-ngl", "99", "-t", "4", "-c", "8192", "-np", "1", "-fa", "on",
                   "--port", "8792", "--jinja", "--slot-save-path", str(ROOT / "workspace" / "kv")]
    EARS_CMD = []  # Mac ears run inside Yuna (faster-whisper, see _mac_ears); no separate server

_procs: list[subprocess.Popen] = []
model_lock = threading.Lock()  # one job at a time on the model


def _up(url: str) -> bool:
    try:
        urllib.request.urlopen(url, timeout=2).read()
        return True
    except Exception:
        return False


def start(cmd: list[str], health: str, log_name: str, wait: float = 90) -> bool:
    if _up(health):
        return True
    LOGS.mkdir(parents=True, exist_ok=True)
    (ROOT / "workspace" / "kv").mkdir(parents=True, exist_ok=True)
    log = open(LOGS / log_name, "w")
    _procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW, cwd=str(ROOT)))
    end = time.time() + wait
    while time.time() < end:
        if _up(health):
            return True
        time.sleep(0.5)
    return False


def start_brain() -> bool:
    return start(LLM_CMD, LLM + "/health", "app_llm.log")


def start_ears() -> bool:
    if hostos.IS_MAC:
        try:
            _mac_ears()
            return True
        except Exception as e:
            print("ears failed to load:", e, flush=True)
            return False
    return start(EARS_CMD, EARS + "/", "app_ears.log", 60)


_ears = {"m": None}


def _mac_ears():
    """Speech -> text on a Mac: the same whisper base.en model, run in-process by faster-whisper (CTranslate2, int8).
    No extra program to download or allow; the model files come from Hugging Face (Systran/faster-whisper-base.en)."""
    if _ears["m"] is None:
        from faster_whisper import WhisperModel
        local = ROOT / "models" / "whisper" / "faster-whisper-base.en"
        _ears["m"] = WhisperModel(str(local) if local.exists() else "base.en", device="cpu", compute_type="int8",
                                  cpu_threads=4)
    return _ears["m"]


def _transcribe_mac(wav: bytes) -> str:
    import io
    import wave
    import numpy as np
    with wave.open(io.BytesIO(wav)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32768.0
    segs, _ = _mac_ears().transcribe(a, language="en", beam_size=1, initial_prompt=HINT_WORDS, vad_filter=False)
    return " ".join(s.text.strip() for s in segs).strip()


def stop_all() -> None:
    for p in _procs:
        try:
            p.terminate()
        except Exception:
            pass
    _procs.clear()


def _post_json(path: str, body: dict, timeout: float = 120) -> dict:
    req = urllib.request.Request(LLM + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _saved_reading_prompt(messages: list[dict], think: bool) -> str | None:
    """Saved reading for chat (2026-12-10): the system instructions are read once, the model's memory at exactly their
    end is saved to disk, and every later answer restores it (~0.3 s) instead of re-reading them (~3 s). Returns the
    full prompt text to continue from, or None to use the normal path."""
    if not messages or messages[0].get("role") != "system":
        return None
    import zlib
    kw = {"chat_template_kwargs": {"enable_thinking": think}}
    mark = "@@NEXT@@"
    head = _post_json("/apply-template", {"messages": [messages[0], {"role": "user", "content": mark}], **kw})["prompt"]
    prefix = head[:head.index(mark)]
    full = _post_json("/apply-template", {"messages": messages, **kw})["prompt"]
    if not full.startswith(prefix):
        return None
    name = "chat_%s.bin" % zlib.adler32(prefix.encode())
    try:
        _post_json("/slots/0?action=restore", {"filename": name})
    except Exception:
        _post_json("/completion", {"prompt": prefix, "n_predict": 0, "cache_prompt": True}, 300)
        _post_json("/slots/0?action=save", {"filename": name})
    return full


def stream_chat(messages: list[dict], max_tokens: int = 1500, temperature: float = 0.7, think: bool = False,
                style: dict | None = None):
    """Yield text pieces as the model writes them (Qwen3.5-4B, thinking off by default).
    style: extra writing options for the brain, e.g. {"logit_bias": [...], "contrastive": {"beta": 0.5}} (atlas/style.py);
    llama-server ignores "contrastive", so the fallback engine still works."""
    style = style or {}
    with model_lock:
        try:
            full = _saved_reading_prompt(messages, think)
        except Exception as e:
            print("saved reading skipped:", e, flush=True)
            full = None
        if full is not None:
            body = {"prompt": full, "n_predict": max_tokens, "temperature": temperature, "top_p": 0.8, "top_k": 20,
                    "stream": True, "cache_prompt": True, **style}
            req = urllib.request.Request(LLM + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        d = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    if d.get("content"):
                        yield d["content"]
                    if d.get("stop"):
                        break
            return
    yield from _stream_chat_plain(messages, max_tokens, temperature, think, style)


def _stream_chat_plain(messages: list[dict], max_tokens: int = 1500, temperature: float = 0.7, think: bool = False,
                       style: dict | None = None):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": 0.8, "top_k": 20,
            "stream": True, "chat_template_kwargs": {"enable_thinking": think}, **(style or {})}
    req = urllib.request.Request(LLM + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with model_lock:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    piece = json.loads(data)["choices"][0]["delta"].get("content")
                except (ValueError, KeyError, IndexError):
                    continue
                if piece:
                    yield piece


# words the ears should expect (whisper "prompt"): owner said "LinkedIn", whisper heard "Linton" (2026-12-10)
HINT_WORDS = ("Yuna, open Codex. Hey Yuna. Open ChatGPT. Open Claude. Cyberpsychology. Open LinkedIn. Open YouTube. Play a song on YouTube. Open Notepad, Calculator, Gmail, WhatsApp, "
              "Instagram, Facebook, ChatGPT, Canva, Google Drive. Write a LinkedIn post. Research.")


def transcribe(wav: bytes) -> str:
    """Speech -> text with whisper.cpp (local, offline). wav = 16 kHz mono 16-bit."""
    if hostos.IS_MAC:
        return _transcribe_mac(wav)
    if not start_ears():
        raise RuntimeError("speech engine did not start")
    b = uuid.uuid4().hex

    def field(name, value):
        return ("\r\n--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s" % (b, name, value)).encode()
    body = (("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n" % b)
            .encode() + wav + field("response_format", "json") + field("prompt", HINT_WORDS) + ("\r\n--%s--\r\n" % b).encode())
    req = urllib.request.Request(EARS + "/inference", body, {"Content-Type": "multipart/form-data; boundary=" + b})
    d = json.load(urllib.request.urlopen(req, timeout=120))
    return (d.get("text") or "").strip()


# ---------- voice out: Piper (offline neural voice, rhasspy/piper 2023.11.14-2, en_US-lessac-high) ----------
VOICE_CMD = [str(ROOT / "engine/piper/piper.exe"), "-m", str(ROOT / "models/piper/en_US-lessac-high.onnx"),
             "--output_dir", str(ROOT / "workspace" / "voice" / "out")]
_voice = {"p": None}
voice_lock = threading.Lock()


def _voice_proc():
    p = _voice["p"]
    if p is None or p.poll() is not None:
        (ROOT / "workspace" / "voice" / "out").mkdir(parents=True, exist_ok=True)
        p = subprocess.Popen(VOICE_CMD, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             text=True, encoding="utf-8", bufsize=1, creationflags=NO_WINDOW)
        _voice["p"] = p
        _procs.append(p)
    return p


# ---------- voice out v2: Kokoro-82M (thewh1teagle/kokoro-onnx 0.6.1, model-files-v1.1 kokoro-v1.0.onnx, sha256 beb0d184...)
# Much more natural than Piper (owner: "robotic, no emotion"). ~1 s for a short phrase, ~2.3 s per sentence.
KOKORO_VOICES = ("af_heart", "af_bella", "bf_emma", "am_michael")
_kokoro = {"k": None}
_phrase_cache: dict = {}


def _kokoro_engine():
    if _kokoro["k"] is None:
        import onnxruntime as ort
        from kokoro_onnx import Kokoro
        ort.set_default_logger_severity(3)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4  # leave the rest of the CPU to the writer
        sess = ort.InferenceSession(str(ROOT / "models/kokoro/kokoro-v1.0.onnx"), so, providers=["CPUExecutionProvider"])
        _kokoro["k"] = Kokoro.from_session(sess, str(ROOT / "models/kokoro/voices-v1.0.bin"))
    return _kokoro["k"]


def _wav_bytes(a, sr: int) -> bytes:
    import io, wave
    import numpy as np
    buf = io.BytesIO()
    w = wave.open(buf, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes()); w.close()
    return buf.getvalue()


def speak(text: str, voice: str = "af_heart") -> bytes:
    """One sentence -> WAV bytes. Kokoro (natural); falls back to Piper if Kokoro is missing."""
    line = " ".join(text.split())[:500]
    if not line:
        return b""
    voice = voice if voice in KOKORO_VOICES else "af_heart"
    key = (line, voice)
    if key in _phrase_cache:
        return _phrase_cache[key]
    try:
        with voice_lock:
            a, sr = _kokoro_engine().create(line, voice=voice, speed=1.05, lang="en-gb" if voice.startswith("b") else "en-us")
        b = _wav_bytes(a, sr)
    except Exception as e:
        print("kokoro failed, using piper:", e)
        return speak_wav(line)
    if len(line) < 60:
        _phrase_cache[key] = b
    return b


ACKS = ("Sure, writing that now.", "On it!", "Okay, let me look into that.", "Let me think.")


def warm_voice() -> bool:
    try:
        for a in ACKS:
            speak(a)
        return True
    except Exception:
        return False


def speak_wav(text: str) -> bytes:
    """One sentence -> WAV bytes (~1.2 s per sentence on this laptop, faster than it is spoken).
    The voice engine stays loaded; each sentence is a temporary file that is read and then removed."""
    line = " ".join(text.split())[:600]
    if not line:
        return b""
    with voice_lock:
        p = _voice_proc()
        p.stdin.write(line + "\n")
        p.stdin.flush()
        path = Path(p.stdout.readline().strip())
    data = path.read_bytes()
    try:
        path.unlink()  # our own temporary audio file
    except OSError:
        pass
    return data


def start_voice() -> bool:
    try:
        speak_wav("Hi.")
        return True
    except Exception:
        return False
