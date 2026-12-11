#!/bin/bash
# Yuna installer for macOS (Apple Silicon M1/M2/M3/M4, or Intel). Free, official downloads only:
#   uv (Astral, GitHub releases) -> a private Python 3.12 for Yuna (nothing system-wide, no admin password)
#   Apple Silicon: MLX + mlx-lm (Apple's own engine, PyPI) with Qwen3.5-4B 4-bit MLX (mlx-community on Hugging Face,
#                  Apache 2.0) -> the brain, 3.0 GB. MLX was ~2x faster than llama.cpp on the owner's 8 GB M1.
#   Intel Macs:    llama.cpp b13098 (ggml-org, GitHub releases) with Qwen3.5-4B Q4_K_M GGUF (ggml-org), 3.0 GB
#   Kokoro-82M (kokoro-onnx GitHub releases) -> the voice; whisper base.en (Systran on Hugging Face) -> the ears
# Everything goes into ~/Yuna. Run it again any time: finished downloads are checked and skipped.
set -euo pipefail

REPO_TARBALL="https://github.com/hamxa9696/yuna-desktop-assistant/archive/refs/heads/main.tar.gz"
DEST="${YUNA_HOME:-$HOME/Yuna}"
UV_VERSION="0.13.13"
LLAMA_TAG="b13098"
MODEL_URL="https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf"
MODEL_SHA="217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14"
MLX_URL="https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit/resolve/32f3e8ecf65426fc3306969496342d504bfa13f3"
MLX_FILES="model.safetensors:5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db
tokenizer.json:87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4
config.json:f3efc81b2ea8d96a45301037d3ccccbcccdef44a961845c87f286aaddbc6eaaa
tokenizer_config.json:e98f1901ac6f0adff67b1d540bfa0c36ac1a0cf59eb72ed78146ef89aafa1182
chat_template.jinja:a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715
vocab.json:ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003
model.safetensors.index.json:52e534c41f7b97708329c85f762e5882bf48bd5955a422c6ae74eba321e6048a"
KOKORO_URL="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
KOKORO_SHA="beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a"
VOICES_SHA="bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"

bold() { printf '\n\033[1m%s\033[0m\n' "$*"; }
say() { printf '  %s\n' "$*"; }
die() { printf '\n\033[31mStopped: %s\033[0m\n' "$*" >&2; exit 1; }

sha_ok() { [ -f "$1" ] && [ "$(shasum -a 256 "$1" | awk '{print $1}')" = "$2" ]; }

fetch() {  # fetch URL FILE [SHA256]: resumable download, checked when a checksum is given
  local url="$1" out="$2" sum="${3:-}"
  if [ -n "$sum" ] && sha_ok "$out" "$sum"; then say "already have $(basename "$out")"; return 0; fi
  mkdir -p "$(dirname "$out")"
  say "downloading $(basename "$out") ..."
  curl -fL --retry 5 --retry-delay 3 -C - -o "$out.part" "$url" || curl -fL --retry 5 -o "$out.part" "$url"
  mv "$out.part" "$out"
  if [ -n "$sum" ] && ! sha_ok "$out" "$sum"; then rm -f "$out"; die "$(basename "$out") did not match its checksum. Please run the installer again."; fi
}

bold "Installing Yuna, your private desktop assistant (built on Qwen)"

# ---- 1. this Mac --------------------------------------------------------------------------------------------
[ "$(uname -s)" = "Darwin" ] || die "this installer is for macOS."
ARCH="$(uname -m)"
case "$ARCH" in
  arm64) UV_ASSET="uv-aarch64-apple-darwin"
         if [ "$(sw_vers -productVersion | cut -d. -f1)" -ge 14 ]; then ENGINE="mlx"
         else ENGINE="llama"; LLAMA_ASSET="llama-$LLAMA_TAG-bin-macos-arm64.tar.gz"
              say "Note: macOS 13 found. Yuna uses llama.cpp here; update to macOS 14+ and re-run for the faster MLX engine."
         fi ;;
  x86_64) ENGINE="llama"; LLAMA_ASSET="llama-$LLAMA_TAG-bin-macos-x64.tar.gz"; UV_ASSET="uv-x86_64-apple-darwin"
          say "Note: this is an Intel Mac. Yuna will work, but answers will be slower than on Apple Silicon." ;;
  *) die "unknown processor type $ARCH" ;;
esac
MEM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
say "Mac: $ARCH, ${MEM_GB} GB memory, macOS $(sw_vers -productVersion)"
[ "$MEM_GB" -ge 8 ] || say "Warning: under 8 GB of memory. Close other apps while using Yuna."
FREE_GB=$(( $(df -k "$HOME" | awk 'NR==2{print $4}') / 1048576 ))
[ "$FREE_GB" -ge 6 ] || die "Yuna needs about 6 GB of free disk space; this Mac has ${FREE_GB} GB free."

# ---- 2. the Yuna files --------------------------------------------------------------------------------------
bold "1/6  Yuna's files -> $DEST"
SRC="${BASH_SOURCE[0]:-}"   # empty when the installer is piped from the web (then the files are downloaded)
HERE=""
if [ -n "$SRC" ] && [ -f "$SRC" ]; then HERE="$(cd "$(dirname "$SRC")" && pwd)"; fi
mkdir -p "$DEST"
if [ -n "$HERE" ] && [ -d "$HERE/../atlas" ] && [ "$(cd "$HERE/.." && pwd)" != "$(cd "$DEST" && pwd)" ]; then
  say "copying from $(cd "$HERE/.." && pwd)"
  (cd "$HERE/.." && tar --exclude ./.git --exclude ./.venv --exclude ./engine --exclude ./models --exclude ./workspace --exclude ./data -cf - .) | (cd "$DEST" && tar -xf -)
elif [ ! -d "$DEST/atlas" ]; then
  say "downloading from GitHub"
  curl -fL --retry 5 "$REPO_TARBALL" | tar -xz -C "$DEST" --strip-components 1
else
  say "already in place"
fi
cd "$DEST"
xattr -dr com.apple.quarantine "$DEST" 2>/dev/null || true

# ---- 3. a private Python for Yuna ---------------------------------------------------------------------------
bold "2/6  Python 3.12 (private to Yuna, via uv)"
mkdir -p .tools
if [ ! -x .tools/uv ]; then
  fetch "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$UV_ASSET.tar.gz" ".tools/uv.tar.gz"
  fetch "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$UV_ASSET.tar.gz.sha256" ".tools/uv.sha256"
  sha_ok .tools/uv.tar.gz "$(awk '{print $1}' .tools/uv.sha256)" || die "uv did not match its checksum."
  tar -xzf .tools/uv.tar.gz -C .tools --strip-components 1
  rm -f .tools/uv.tar.gz .tools/uv.sha256
fi
export UV_PYTHON_INSTALL_DIR="$DEST/.tools/python" UV_CACHE_DIR="$DEST/.tools/cache"
[ -x .venv/bin/python ] || .tools/uv venv --python 3.12 .venv
say "installing Yuna's Python packages (a few minutes the first time)"
.tools/uv pip install --python .venv/bin/python -r requirements.txt
if [ "$ENGINE" = "mlx" ]; then
  say "installing the MLX engine (Apple's own, from PyPI)"
  .tools/uv pip install --python .venv/bin/python "mlx-lm==0.32.2" "llguidance==1.9.1"
fi

# ---- 4. the brain engine ------------------------------------------------------------------------------------
if [ "$ENGINE" = "mlx" ]; then
  bold "3/6  Brain engine: MLX (Apple's own engine for Apple Silicon)"
  .venv/bin/python -c "import mlx.core as mx, mlx_lm, llguidance; mx.array([1]).item()" >/dev/null 2>&1 \
    || die "the MLX engine did not load (macOS 14 or newer on Apple Silicon is needed)."
else
bold "3/6  Brain engine: llama.cpp $LLAMA_TAG"
if [ ! -x engine/mac/llama/llama-server ]; then
  fetch "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/$LLAMA_ASSET" "engine/mac/$LLAMA_ASSET"
  rm -rf engine/mac/llama "engine/mac/llama-$LLAMA_TAG"
  tar -xzf "engine/mac/$LLAMA_ASSET" -C engine/mac
  mv "engine/mac/llama-$LLAMA_TAG" engine/mac/llama
  rm -f "engine/mac/$LLAMA_ASSET"
  xattr -dr com.apple.quarantine engine/mac/llama 2>/dev/null || true
fi
engine/mac/llama/llama-server --version >/dev/null 2>&1 || die "the brain engine does not start on this Mac (macOS 13 or newer is needed)."
fi
say "engine OK"

# ---- 5. the models ------------------------------------------------------------------------------------------
bold "4/6  Models (about 3.5 GB; the brain alone is 3.0 GB)"
if [ "$ENGINE" = "mlx" ]; then
  while IFS=: read -r f sum; do
    fetch "$MLX_URL/$f" "models/qwen3.5-4b-mlx/$f" "$sum"
  done <<< "$MLX_FILES"
else
  fetch "$MODEL_URL" "models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf" "$MODEL_SHA"
fi
fetch "$KOKORO_URL/kokoro-v1.0.onnx" "models/kokoro/kokoro-v1.0.onnx" "$KOKORO_SHA"
fetch "$KOKORO_URL/voices-v1.0.bin" "models/kokoro/voices-v1.0.bin" "$VOICES_SHA"
if [ ! -f models/whisper/faster-whisper-base.en/model.bin ]; then
  say "downloading the ears (whisper base.en, 150 MB)"
  .venv/bin/python -c "from faster_whisper import download_model; download_model('base.en', output_dir='models/whisper/faster-whisper-base.en')"
fi

# ---- 6. a browser for Yuna's window and web search ----------------------------------------------------------
bold "5/6  Browser"
if .venv/bin/python -c "import sys; from atlas import hostos; sys.exit(0 if hostos.find_browser() else 1)"; then
  say "using $(.venv/bin/python -c 'from atlas import hostos; print(hostos.find_browser().split("/Contents")[0])')"
else
  say "no Chrome/Edge found: downloading Playwright's Chromium (about 150 MB)"
  .venv/bin/python -m playwright install chromium
fi

# ---- 7. the Yuna app icon -----------------------------------------------------------------------------------
bold "6/6  Yuna app (in your Applications folder and on your Desktop)"
APP="$HOME/Applications/Yuna.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$DEST/bench/logs"
cat > "$APP/Contents/MacOS/Yuna" <<EOF
#!/bin/bash
cd "$DEST"
exec "$DEST/.venv/bin/python" -m atlas.ui >> "$DEST/bench/logs/app_ui.log" 2>&1
EOF
chmod +x "$APP/Contents/MacOS/Yuna"
cat > "$APP/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Yuna</string>
  <key>CFBundleDisplayName</key><string>Yuna</string>
  <key>CFBundleIdentifier</key><string>local.yuna.assistant</string>
  <key>CFBundleExecutable</key><string>Yuna</string>
  <key>CFBundleIconFile</key><string>Yuna</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>Yuna listens when you click Talk, to understand what you say. Audio never leaves this Mac.</string>
  <key>NSAppleEventsUsageDescription</key><string>Yuna opens apps and types into them when you ask her to.</string>
</dict></plist>
EOF
ICONSET="$(mktemp -d)/Yuna.iconset"
mkdir -p "$ICONSET"
for s in 16 32 128 256 512; do
  sips -z $s $s atlas/ui/yuna.png --out "$ICONSET/icon_${s}x${s}.png" >/dev/null 2>&1 || true
  d=$((s * 2)); sips -z $d $d atlas/ui/yuna.png --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null 2>&1 || true
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/Yuna.icns" 2>/dev/null || say "(icon could not be made; Yuna still works)"
codesign --force --deep -s - "$APP" >/dev/null 2>&1 || true   # local ad-hoc signature, so macOS lets it run
ln -sfn "$APP" "$HOME/Desktop/Yuna"
touch "$APP"

bold "Yuna is installed."
say "Start her from the Yuna icon on your Desktop or in Applications (first start takes about a minute)."
say "macOS will ask once for the microphone (for Talk). To let her type into other apps, allow Yuna in"
say "System Settings > Privacy & Security > Accessibility."
if [ -t 0 ]; then
  printf '\n  Start Yuna now? [Y/n] '
  read -r ans || ans=""
  case "$ans" in n|N|no|No) ;; *) open "$APP" ;; esac
fi
