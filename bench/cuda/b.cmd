@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=C:\Users\gabde\AppData\Local\Temp\opencode\cuda135\bin;%PATH%
cd /d C:\Users\gabde\AppData\Local\Temp\opencode\muse-build\bench
nvcc -I"C:\Users\gabde\AppData\Local\Temp\opencode\muse-build\bench" -I"C:\Users\gabde\AppData\Local\Temp\opencode\llama-src\ggml\src\ggml-cuda" -I"C:\Users\gabde\AppData\Local\Temp\opencode\llama-src\ggml\src" -I"C:\Users\gabde\AppData\Local\Temp\opencode\llama-src\ggml\include" -I"C:\Users\gabde\AppData\Local\Temp\opencode\cuda135\include\cccl" -DGGML_BACKEND_SHARED -DGGML_COMMON_DECL_CUDA_UNUSED -DNDEBUG -O2 -std=c++17 --generate-code=arch=compute_86,code=[compute_86,sm_86] -Xcompiler=/EHsc -Xcompiler=/MD -Xcompiler=/Zc:preprocessor -use_fast_math -extended-lambda -w -c bench-dir.cu -o bench-dir.obj || exit /b 1
nvcc bench-dir.obj base.obj "C:\Users\gabde\AppData\Local\Temp\opencode\muse-build\out\ggml\src\ggml-base.lib" ucrt.lib vcruntime.lib msvcrt.lib msvcprt.lib -o bench-dir.exe > link.log 2>&1
if not exist bench-dir.exe (type link.log & exit /b 1)
