@echo off
rem Optional: build llama.cpp b13098 (Vulkan) with the Yuna tuning switches into engine\b13098-atlas.
rem Needs Visual Studio 2022 Build Tools (C++ workload) and the Vulkan SDK. Unpack the llama.cpp b13098 source
rem (github.com/ggml-org/llama.cpp/archive/refs/tags/b13098.tar.gz) into engine\src\llama.cpp-b13098 and apply
rem engine-patches\llama.cpp-b13098-atlas.patch first (for example: git apply --directory=engine/src ...).
set ROOT=%~dp0..
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%ROOT%\engine\src\llama.cpp-b13098" || exit /b 1
cmake -S . -B build-atlas -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF || exit /b 1
cmake --build build-atlas --config Release -j 6 --target llama || exit /b 1
if not exist "%ROOT%\engine\b13098-atlas" mkdir "%ROOT%\engine\b13098-atlas"
copy /y build-atlas\bin\*.dll "%ROOT%\engine\b13098-atlas\" >nul
echo BUILD OK
