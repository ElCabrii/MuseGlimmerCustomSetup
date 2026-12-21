# Dot-source this, then: Run <engine dir> <label> <extra server args> <tests: arrays of gtest2.py args> [-Ctx N] [-KV type] [-Env @{NAME='value'}]
$d = 'C:\Users\gabde\AppData\Local\Temp\opencode\diag'
$m = 'C:/Users/gabde/models/Muse-Glimmer-1.5-30B-Uncensored-GGUF'
$g = 'C:\Users\gabde\.local\share\opencode\files\scripts\muse.gbnf'
$stock = 'C:\Users\gabde\llama.cpp\b13267'; $patched = 'C:\Users\gabde\llama.cpp\b13267-patched'
$prob = '--spec-type draft-dflash2 --spec-draft-sampling probabilistic'

function Run([string]$engine, [string]$label, [string]$extra, $tests, [int]$Ctx = 8192, [string]$KV = 'q8_0', [string]$Batch = '-ub 64 -b 64 --spec-draft-n-ubatch 16 -ctkd q8_0 -ctvd q8_0', [string]$Drafter = 'dflash-Q2ffn.gguf', [hashtable]$Env = @{}) {
  $a = "--host 127.0.0.1 --port 8090 --jinja -np 1 --fit off -c $Ctx -fa on -ngl 99 -ctk $KV -ctv $KV $Batch --cache-ram 0 -lv 4 -m $m/Muse-IQ2_XS-out4.gguf"
  if ($Drafter -ne '-') { $a += " -md $m/drafter/$Drafter -ngld 99 -otd selector_.*=CPU" }
  foreach ($k in $Env.Keys) { [Environment]::SetEnvironmentVariable($k, $Env[$k], 'Process') }
  $p = Start-Process "$engine\llama-server.exe" -ArgumentList "$a $extra" -WindowStyle Hidden -PassThru -RedirectStandardError "$d\logs\$label.server.log" -RedirectStandardOutput "$d\logs\$label.server.out"
  foreach ($k in $Env.Keys) { Remove-Item "Env:$($k)" -ErrorAction SilentlyContinue }
  try {
    for ($i = 0; $i -lt 180 -and -not $p.HasExited; $i++) { try { if ((Invoke-WebRequest http://127.0.0.1:8090/health -TimeoutSec 2).StatusCode -eq 200) { break } } catch { Start-Sleep 1 } }
    if ($p.HasExited) { "$label FAILED TO START"; Get-Content "$d\logs\$label.server.log" -Tail 6; return }
    foreach ($t in $tests) { python -I -X utf8 "$d\gtest2.py" @t }
    $c = (Get-Counter "\GPU Process Memory(pid_$($p.Id)*)\Dedicated Usage","\GPU Process Memory(pid_$($p.Id)*)\Shared Usage").CounterSamples
    $f = { param($k) [math]::Round(($c | Where-Object Path -match $k | Measure-Object CookedValue -Sum).Sum / 1MB) }
    $u = nvidia-smi --query-gpu=memory.used --format=csv,noheader
    $s = Select-String -Path "$d\logs\$label.server.log" -Pattern 'statistics .*' | Select-Object -Last 1
    if ($s -and $s.Line -match '#calls\(b,g,a\) =\s+\d+\s+(\d+).*rate/pos = (\([^)]*\)).*dur\(b,g,a\) = [\d.]+, ([\d.]+)') { "    draft {0:N1} ms per call, accepted per position {1}" -f ([double]$Matches[3]/[double]$Matches[1]), $Matches[2] }
    "    VRAM dedicated $(& $f 'dedicated') MB, shared $(& $f 'shared') MB, card total $u"  } finally { if (-not $p.HasExited) { Stop-Process -Id $p.Id }; Start-Sleep 3 }
}
