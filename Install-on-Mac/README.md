# Install Yuna on a Mac

For a Mac with Apple Silicon (M1, M2, M3, M4) and **8 GB of memory or more**. On macOS 14 (Sonoma) or newer, Yuna's
brain runs on **MLX**, Apple's own engine for its chips: about **2x faster** than llama.cpp on an 8 GB M1. macOS 13
and Intel Macs work too, with llama.cpp (slower).

## Option 1: double-click (no typing)

1. On the GitHub page, click the green **Code** button, then **Download ZIP**. Open the downloaded ZIP: it makes a
   folder called `yuna-desktop-assistant-main`.
2. Open that folder, then **Install-on-Mac**, and double-click **Install Yuna.command**.
3. The first time, macOS may say it *cannot verify the developer* (this happens to every script downloaded from the
   internet that isn't from the App Store):
   - click **Done** (or **Cancel**), open **System Settings > Privacy & Security**, scroll down, and click
     **Open Anyway** next to "Install Yuna.command";
   - on older macOS, you can instead right-click the file, choose **Open**, then **Open**.
4. A Terminal window opens and shows each step. Leave it open until it says **Yuna is installed** (10–30 minutes,
   depending on your internet).

## Option 2: one line in Terminal

Open **Terminal** (Applications > Utilities) and paste:

```bash
curl -fsSL https://raw.githubusercontent.com/hamxa9696/yuna-desktop-assistant/main/Install-on-Mac/install.sh | bash
```

This downloads the same installer and runs it. macOS shows no developer warning this way.

## What the installer does

Everything goes into a folder called **Yuna** in your home folder. Nothing is installed system-wide, and no admin
password is asked for.

| Step | What | Size | Source |
|---|---|---|---|
| 1 | Yuna's files | 1 MB | this repository |
| 2 | A private Python 3.12 for Yuna and its packages | ~400 MB | uv (Astral) and PyPI |
| 3 | The brain engine: MLX + mlx-lm (Apple). macOS 13 or Intel: llama.cpp | ~150 MB / 17 MB | PyPI / ggml-org GitHub releases |
| 4 | The brain: Qwen3.5-4B, 4-bit MLX (macOS 13 or Intel: Q4_K_M GGUF) | 3.0 GB | mlx-community / ggml-org on Hugging Face |
| 4 | The voice: Kokoro-82M | 350 MB | kokoro-onnx GitHub releases |
| 4 | The ears: whisper base.en | 150 MB | Systran on Hugging Face |
| 5 | A browser, only if you have no Chrome/Edge/Brave | 150 MB | Playwright |
| 6 | The **Yuna** app, in Applications and on your Desktop | — | made on your Mac |

Every large download is checked against its published checksum. If the internet drops, run the installer again:
finished parts are kept, and broken downloads resume.

## First start

Double-click **Yuna** on your Desktop. She appears in the bottom-right corner after about a minute (the brain loads
into memory).

macOS asks for two permissions, once:
- **Microphone**: for *Talk with me*. Audio never leaves your Mac.
- **Accessibility** (only when you ask her to type into another app, such as ChatGPT): open **System Settings >
  Privacy & Security > Accessibility** and switch on **Yuna**.

## What works on a Mac

| Feature | Mac |
|---|---|
| Corner buddy, talking and typing, voice, chats list | Yes |
| Answers, writing, planning, deep web search, weather | Yes |
| Opening apps, websites and folders | Yes |
| Writing into TextEdit (the Mac's Notepad) | Yes |
| Typing a prompt into apps such as ChatGPT | Yes (needs Accessibility) |
| Email and WhatsApp drafts in Yuna's browser | Yes (Chrome or Edge) |
| Reading other apps' windows and clicking inside them step by step | Not yet (Windows only) |

## Not tested yet

This Mac version was built and tested on a Windows laptop with the Mac commands simulated, and the installer was
rehearsed there from start to finish. It has **not yet been run on a real Mac**. Please report anything that goes
wrong. Yuna's log file is `~/Yuna/bench/logs/app_ui.log`.

## Removing Yuna

Drag `~/Applications/Yuna.app`, the `Yuna` shortcut on your Desktop and the `Yuna` folder in your home folder to the
Trash.
