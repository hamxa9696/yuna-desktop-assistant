# Setting up Yuna on Windows

(On a Mac, use the one-click installer in [Install-on-Mac](Install-on-Mac/) instead.)

Yuna runs entirely on your own laptop. Nothing below costs money; all downloads come from the official project pages.

## 1. Python and packages
1. Install Python 3.10 or newer from python.org.
2. In this folder:
   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
3. Microsoft Edge must be installed (it is on every Windows 11 PC). Playwright uses the installed Edge, so no browser download is needed.

## 2. The brain (writing model)
- **llama.cpp** release **b13098**, Windows **Vulkan** build, from https://github.com/ggml-org/llama.cpp/releases → unzip into `engine/b13098/vulkan/` (so `engine/b13098/vulkan/llama-server.exe` exists).
- **Qwen3.5-4B-Instruct, GGUF Q4_K_M** (about 3.0 GB) from ggml-org/Qwen3.5-4B-GGUF on Hugging Face (llama.cpp's official org) → `models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf`.
- **tokenizer.json** for Qwen3.5-4B (about 19 MB) from mlx-community/Qwen3.5-4B-MLX-4bit on Hugging Face (the same file the Mac installer uses, sha256 starts 87a7830d) → `models/qwen3.5-4b/tokenizer.json`. With it (and `llguidance` from requirements.txt), Yuna runs llama.cpp's own library inside `atlas/mlxserver.py --engine llamacpp` instead of `llama-server.exe`: same model and answers, every word on the engine's fast path, and full word scores. Without it she uses `llama-server.exe` as before.
- Optional, tuned for older AMD cards: build llama.cpp yourself with `engine-patches/build_atlas.bat` (instructions inside). When `engine/b13098-atlas/llama.dll` exists, Yuna uses it with 8 rows per weight job and a single L2 norm (measured 119.5 -> 112.5 ms per word on an AMD WX3200).
- The settings are in `atlas/services.py` (`LLM_CMD`). On a PC without a Vulkan graphics card, use the CPU build and remove `-dev Vulkan1 -ngl 99`.

## 3. The ears (speech to text)
- **whisper.cpp** release **b5907** Windows build from https://github.com/ggml-org/whisper.cpp/releases → `engine/whisper/Release/whisper-server.exe`.
- Model **ggml-base.en-q5_1.bin** from the whisper.cpp model page on Hugging Face → `models/whisper/`.

## 4. The voice (text to speech)
- **Kokoro-82M** for kokoro-onnx: `kokoro-v1.0.onnx` (use the full fp32 file; the int8 file fails on some PCs) and `voices-v1.0.bin` from the kokoro-onnx GitHub releases → `models/kokoro/`.

## 5. Start
- Double-click `Atlas.bat` (or run `.venv\Scripts\pythonw -m atlas.ui`). Yuna appears in the bottom-right corner; the engines start in the background (first start ~30–60 s).
- Optional: draw the icon again with `.venv\Scripts\python -m atlas.ui.make_icon`.

## Tests
```powershell
.venv\Scripts\python -m unittest discover -s tests
```
