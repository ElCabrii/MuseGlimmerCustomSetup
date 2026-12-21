# Waits (max. 2 h) until other programs use < 780 MB of VRAM for 30 s, then runs new and old settings twice each.
$env:Path = "$env:LOCALAPPDATA\Programs\Python\Python315;$env:Path"; $d = 'C:\Users\gabde\AppData\Local\Temp\opencode\diag'
function V { [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -join '') }
function Wait-Clean { $ok = 0; $sw = [Diagnostics.Stopwatch]::StartNew(); while ($ok -lt 6 -and $sw.Elapsed.TotalMinutes -lt 120) { if ((V) -lt 780 -and -not (Get-Process llama-server -ErrorAction SilentlyContinue)) { $ok++ } else { $ok = 0 }; Start-Sleep 5 }; $ok -ge 6 }
$e0 = @{ GGML_CUDA_MMQ_STREAM_MAX = '16'; GGML_CUDA_REPACK = '1'; LLAMA_ROUND_PROF = '400' }
foreach ($i in 1, 2) { foreach ($v in 'new', 'old') {
  if (-not (Wait-Clean)) { 'VRAM never got free, stopped'; return }
  $l = "F_${v}_$i"; "[$(Get-Date -Format HH:mm)] $l starts with $(V) MB in use"
  if ($v -eq 'new') { . "$d\srv-gpusel.ps1"; Run $patched $l "$prob --spec-draft-n-max 15" @(, @($l, $g, '3')) -Drafter 'dflash-i2xs.gguf' -Env ($e0 + @{ LLAMA_DFLASH_SHORT = '7'; LLAMA_DFLASH_TRACE = "$d\logs\$l.trace" }); python -I -X utf8 "$d\adapt_gain2.py" "$d\logs\$l.trace" }
  else { . "$d\srv.ps1"; Run $patched $l "$prob --spec-draft-n-max 7" @(, @($l, $g, '3')) -Drafter 'dflash-i2xs.gguf' -Env ($e0 + @{ GGML_CUDA_DIRECT_FUSE = '0' }) }
  Select-String -Path "$d\logs\$l.server.log" -Pattern '\[round\]' | Select-Object -Last 2 | ForEach-Object { "    $($_.Line)" }
} }