# Copies freshly built DLLs to the patched engine. Deletes first: some files there are hardlinks to the stock engine.
param([string[]]$Names = @('ggml-cuda.dll'))
$ErrorActionPreference = 'Stop'; $b = 'C:\Users\gabde\AppData\Local\Temp\opencode\muse-build'; $e = 'C:\Users\gabde\llama.cpp\b13267-patched'
if (Get-Process llama-server,llama-bench,llama-perplexity,test-backend-ops -ErrorAction SilentlyContinue) { throw 'engine in use' }
foreach ($n in $Names) { if (Test-Path "$e\$n") { Remove-Item "$e\$n" }; Copy-Item "$b\out\bin\$n" "$e\$n"; if ((Get-FileHash "$e\$n").Hash -ne (Get-FileHash "$b\out\bin\$n").Hash) { throw "$n" }; "$n deployed" }