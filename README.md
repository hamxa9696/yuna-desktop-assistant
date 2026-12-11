# Yuna — a private desktop assistant that runs on an ordinary laptop

Yuna is a cute floating assistant that lives in the corner of your screen, on **Windows or Mac**. You can talk to her or type, and she
does everyday computer work: opening apps and websites, writing, researching the web, playing music, checking the
weather and drafting messages. **Everything runs on your own laptop** — no cloud AI, no subscription.

Built on **Qwen** (Qwen3.5-4B, Apache 2.0) with llama.cpp (Windows) or MLX (Apple Silicon Macs), whisper (whisper.cpp / faster-whisper) and Kokoro. Developed and measured on a 2019
business laptop (Intel i7-8565U, 16 GB RAM, small AMD WX3200 graphics card).

> The research behind this app — what we tried, the measurements, and what failed — is published separately in the
> companion research repository: **[atlas-local-ai-research](https://github.com/hamxa9696/atlas-local-ai-research)**.

## What she can do
- **Talk or type.** Click her: choose *Talk with me* (a hands-free voice conversation that keeps listening until you
  say "stop") or *Type to me*. Hover for five icons: Talk, Chat, Minimize, Open full window, Close.
- **Do things, not just chat.** Open installed apps before websites, play songs on YouTube, write into Notepad, type
  prompts into desktop apps (e.g. the ChatGPT app), copy text, calculate.
- **Think in steps.** Clear commands run instantly by code; anything else goes to a small planner that writes a
  short plan of tool steps, retries a different step if one fails, and asks when something is unclear.
- **Deep web search.** Searches in a real browser window (Edge, or Chrome on a Mac) at human pace, reads the top pages, keeps only the matching
  paragraphs (by code) and writes a cited report. If a site asks "are you a robot?", she stops — never bypasses it.
- **Weather** (Open-Meteo, free, no key), **facts and answers** in the chat.
- **Messages, safely.** Drafts emails / WhatsApp messages as editable cards; **nothing is sent until you click Send.**
- **Chats like ChatGPT.** Every conversation is saved on your laptop; search, reopen and continue past chats.
- **Natural offline voice** (Kokoro): she starts speaking after ~5 s and keeps talking while she writes.

## Measured on the development laptop
| What | Result |
|---|---|
| Writing speed (Qwen3.5-4B Q4_K_M on the GPU) | 8.1–8.5 tokens (word pieces) per second |
| Speech recognition per command (whisper base.en) | ~1.3 s |
| First spoken words of a written answer | 7.9 s → **5.2 s** after optimisation |
| Planning a multi-step request | 3–6 s (saved reading of the planner's instructions) |
| Deep web search with cited report | ~2.5 min (5 pages + 2 encyclopedia sources) |
| Automated tests | all passing (including 38 for the Mac version and its MLX brain) |

## Quick start

**Mac (M1 or newer, 8 GB+):** open the **[Install-on-Mac](Install-on-Mac/)** folder and double-click
**Install Yuna.command**, or paste this into Terminal:

```bash
curl -fsSL https://raw.githubusercontent.com/hamxa9696/yuna-desktop-assistant/main/Install-on-Mac/install.sh | bash
```

It downloads everything (about 4 GB, all free and official, every file checked) into `~/Yuna` and puts a **Yuna**
icon on your Desktop. Details, permissions and what works on a Mac: [Install-on-Mac/README.md](Install-on-Mac/README.md).
On Apple Silicon with macOS 14+, the brain runs on **MLX**, Apple's own engine (about 2x faster than llama.cpp on an
8 GB M1). The Mac version has been tested with simulated Mac commands, not yet on a real Mac.

**Windows:** see **[SETUP.md](SETUP.md)** (free official downloads for the engines and models), then double-click
`Atlas.bat`.

Model files are **not** included in this repository; the installers download them.

## Layout
- `atlas/` — the assistant (the internal package keeps the project's working name "Atlas")
  - `ui/` — corner buddy (`buddy.html`, `buddy.py`), full window (`index.html`), local server (`server.py`), icon
  - `hostos.py` (Windows/Mac differences), `macos.py` (Mac app control), `mlxserver.py` (the Mac brain on MLX)
  - `assistant.py` (routing + tools), `agent.py` (planner), `services.py` (engines, voice), `deepsearch.py`,
    `weather.py`, `messaging.py`, `browser.py`, `apps.py`, plus the research runtime (crystals, form recipes, ladder)
- `tests/` — unit tests (`python -m unittest discover -s tests`)
- `Install-on-Mac/` — the double-click Mac installer

## Privacy and safety rules built in
Chats, recordings and settings stay in `workspace/` on your laptop. Sending a message always needs your click.
Shell commands ask permission first. CAPTCHAs and bot checks are never bypassed.

## Credits
Built on Qwen (Alibaba Cloud, Apache 2.0). Thanks to llama.cpp and whisper.cpp (ggml-org), MLX and mlx-lm (Apple), llguidance (Microsoft), faster-whisper (SYSTRAN), uv (Astral), Kokoro-82M / kokoro-onnx,
Piper, Playwright, pywebview, pywinauto, Open-Meteo, Wikipedia and OpenAlex.

Copyright © 2026 the owner. All rights reserved (no open-source license has been chosen yet).
