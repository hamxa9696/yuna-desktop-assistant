"""python -m atlas --form <url-or-file> "note"      fill a web form from a note, stop before Submit
   python -m atlas --form <url-or-file> --data k=v k=v   fill from known values with a saved recipe (no AI)

Opens a visible Edge window so the owner sees every field and clicks Submit themself.
Starts the small model (Qwen3.5-4B, llama.cpp b13098) only if it is needed and not already running.
Run with the project environment: .venv\\Scripts\\python -m atlas --form ...
"""
from __future__ import annotations

import subprocess
import time
import urllib.request
from pathlib import Path

from atlas import formfill as ff
from atlas import formrecipes as fr

ROOT = Path(__file__).resolve().parent.parent
SERVER_CMD = [str(ROOT / "engine/b13098/vulkan/llama-server.exe"), "-m",
              str(ROOT / "models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf"), "-dev", "Vulkan1", "-ngl", "99",
              "--no-op-offload", "-t", "4", "-c", "8192", "-np", "1", "-fa", "on", "--port", "8792", "--jinja",
              "--slot-save-path", str(ROOT / "workspace" / "kv")]


def server_up() -> bool:
    try:
        return b"ok" in urllib.request.urlopen(ff.SERVER + "/health", timeout=2).read()
    except Exception:
        return False


def ensure_server() -> None:
    if server_up():
        return
    print("starting the small model (about 10 s)...")
    log = open(ROOT / "bench" / "logs" / "q35_server.log", "w")
    subprocess.Popen(SERVER_CMD, stdout=log, stderr=subprocess.STDOUT, creationflags=0x08000000)
    for _ in range(90):
        if server_up():
            return
        time.sleep(1)
    raise RuntimeError("model server did not start; see bench/logs/q35_server.log")


def to_url(target: str) -> str:
    p = Path(target)
    return p.resolve().as_uri() if p.exists() else target


def run(args: list[str]) -> int:
    if not args:
        print(__doc__)
        return 2
    url = to_url(args[0])
    data = None
    note = None
    if "--data" in args:
        data = dict(a.split("=", 1) for a in args[args.index("--data") + 1:] if "=" in a)
    else:
        note = " ".join(args[1:]).strip() or None
    recipe = fr.load(url)
    if data is None and note is None:
        print("give a note in quotes, or --data name=value ...")
        return 2
    if recipe is None or data is None:
        ensure_server()
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=False)
        page = browser.new_page()
        page.goto(url)
        res = fr.fill(page, url, note=note, data=data)
        print("\n[%s | %.2f s | AI read %s / wrote %s words]" % (res["gate"], res["seconds"], res.get("read_tok", 0),
                                                               res.get("write_tok", 0)))
        for k, v in res["read_back"].items():
            if v and v != "no":
                print("  %s = %s" % (k, v))
        for key in ("mismatched", "missing", "unrepaired"):
            if res.get(key):
                print("  CHECK %s: %s" % (key, res[key]))
        if res.get("recipe_saved"):
            print("  recipe saved: next time this form fills from a note in seconds, or with no AI from --data")
        print("\nNOT submitted. Check the window, click Submit yourself if it is right, then press Enter here to close.")
        input()
        browser.close()
    return 0
