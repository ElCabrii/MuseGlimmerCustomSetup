# Muse Glimmer 1.5 30B Uncensored on llama.cpp, tuned for the RTX 3080 10GB (measured 2026-12-21).
#   muse.ps1            IQ2_M, no drafter, stock engine: ~41 tok/s
#   muse.ps1 -Fast      IQ2_XS + DFlash-2 drafter on the patched engine, 32k context: ~150 tok/s with +1000 memory overclock; OpenCode model muse/muse-glimmer-30b
#   muse.ps1 -Stop      stop it and free the VRAM
# Serves http://127.0.0.1:8090/v1. Everything must fit in VRAM: -Fast only runs at full speed while other programs use less than ~0.7 GB of it (~0.85 GB with -Ctx 8192).
# Above that Windows moves part of the model to normal RAM (measured with Chrome and Spotify open: 43-92 tok/s).
# The patches of the engine are in muse-llama-patches (git am on llama.cpp fe1563f, then build.cmd).
param([switch]$Fast, [switch]$Stop, [int]$Ctx = 0)
if (-not $Ctx) { $Ctx = if ($Fast) { 32768 } else { 8192 } } # OpenCode's own instructions already take ~14k tokens
$stock = 'C:\Users\gabde\llama.cpp\b13267\llama-server.exe'; $patched = 'C:\Users\gabde\llama.cpp\b13267-patched\llama-server.exe'
$m = 'C:\Users\gabde\models\Muse-Glimmer-1.5-30B-Uncensored-GGUF'
$running = Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object Path -in $stock, $patched
if ($Stop) { $running | Stop-Process; 'Stopped.'; return }
if ($running) { 'Already running. Use -Stop first.'; return }
$a = '--host','127.0.0.1','--port','8090','--jinja','-np','1','--fit','off','-c',"$Ctx",'-fa','on','-ngl','99','-ctk','q8_0','-ctv','q8_0'
$envs = @{}
if (-not $Fast) { $exe = $stock; $a += '-m',"$m\Muse-Glimmer-1.5-30B-Uncensored-IQ2_M.gguf",'-ub','128' }
else {
  $exe = $patched
  $envs = @{ GGML_CUDA_REPACK = '1'; GGML_CUDA_MMQ_STREAM_MAX = '16'; LLAMA_DFLASH_SHORT = '7' } # drafts 7 tokens, or 15 when that is likely to pay off
  $a += '-m',"$m\Muse-IQ2_XS-out4.gguf",'-ub','64','-b','64','--cache-ram','0',
        '-md',"$m\drafter\dflash-i2xs.gguf",'-ngld','99','-ctkd','q8_0','-ctvd','q8_0','--spec-draft-n-ubatch','16',
        '--spec-type','draft-dflash2','--spec-draft-n-max','15','--spec-draft-sampling','probabilistic',
        '--grammar-file',(Join-Path $PSScriptRoot 'muse.gbnf') # without it this build garbles its own turn headers and chats fail with HTTP 500
  $used = [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -join '')
  $more = [int](($Ctx - 8192) / 8192 * 55) # MB of VRAM a longer context takes
  if ($used + $more -gt 780) { $a += '-otd','selector_.*=CPU' } # 100 MB less VRAM for 1 ms more per round
  if ($used + $more -gt 860) { "Warning: other programs already use $used MB of VRAM (limit ~$(860 - $more)), so this will run slower. Close GPU apps (browser, Spotify, NVIDIA overlay) and restart it." }
}
$log = Join-Path $env:TEMP 'muse-server.log'
foreach ($k in $envs.Keys) { [Environment]::SetEnvironmentVariable($k, $envs[$k], 'Process') }
try { $p = Start-Process $exe -ArgumentList $a -WindowStyle Hidden -PassThru -RedirectStandardError $log -RedirectStandardOutput "$log.out" }
finally { foreach ($k in $envs.Keys) { Remove-Item "Env:$k" } }
for ($i = 0; $i -lt 120 -and -not $p.HasExited; $i++) {
  try { if ((Invoke-WebRequest http://127.0.0.1:8090/health -TimeoutSec 2).StatusCode -eq 200) { 'Ready: http://127.0.0.1:8090 (chat page and /v1 API)'; return } } catch { Start-Sleep 1 }
}
"Did not start; see $log"