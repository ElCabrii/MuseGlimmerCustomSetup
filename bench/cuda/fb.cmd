@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set T=C:\Users\gabde\AppData\Local\Temp\opencode
cd /d %T%\muse-build\bench
cl /nologo /O2 /EHsc /MD /std:c++17 /DGGML_SHARED /DGGML_BACKEND_SHARED /DGGML_BACKEND_DL /I%T%\llama-src\ggml\include fixbench.cpp /Fe:%T%\muse-build\out\bin\fixbench.exe /link %T%\muse-build\out\ggml\src\ggml-base.lib %T%\muse-build\out\ggml\src\ggml.lib
