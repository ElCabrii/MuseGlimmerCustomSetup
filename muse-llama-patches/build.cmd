@echo off
rem Builds the patched CUDA backend natively, with the options of the llama.cpp release job. Usage: build.cmd [target...]
setlocal
set T=C:\Users\gabde\AppData\Local\Temp\opencode
set VS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set CUDA_PATH=%T%\cuda135
set PATH=%CUDA_PATH%\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%
if not exist "%T%\muse-build\out\build.ninja" cmake -S "%T%\llama-src" -B "%T%\muse-build\out" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_COMPILER="%CUDA_PATH:\=/%/bin/nvcc.exe" -DCUDAToolkit_ROOT="%CUDA_PATH:\=/%" -DCMAKE_CUDA_ARCHITECTURES=86 ^
  -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU=OFF -DGGML_CUDA=ON -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16" ^
  -DLLAMA_BUILD_BORINGSSL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=ON || exit /b 1
if "%JOBS%"=="" set JOBS=12
if "%~1"=="" (cmake --build "%T%\muse-build\out" -j %JOBS% --target ggml-cuda) else (cmake --build "%T%\muse-build\out" -j %JOBS% --target %* -- %NINJAKEEP%)
