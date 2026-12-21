# Tests a GPU memory overclock with Muse: speed of a model pass, and whether the model still computes exactly the same numbers.
#   muse-oc-test.ps1               quick test after each step
#   muse-oc-test.ps1 -Minutes 30   long test of the final setting
# Memory errors are random, so a pass that differs from the reference (or from the pass before) means the clock is too high.
# Results are kept in muse-oc-test.csv next to this file; delete muse-oc-test.ref after changing the model or the engine.
param([double]$Minutes = 1.5)
$dir = 'C:\Users\gabde\llama.cpp\b13267-patched'; $model = 'C:\Users\gabde\models\Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-IQ2_XS-out4.gguf'
$csv = "$PSScriptRoot\muse-oc-test.csv"; $ref = "$PSScriptRoot\muse-oc-test.ref"; $smi = "$env:TEMP\muse-oc-smi.txt"
if (Get-Process llama-server -ErrorAction SilentlyContinue) { 'Muse is running. Stop it first: muse.ps1 -Stop'; return }
$used = [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -join '')
if ($used -gt 1300) { "Other programs use $used MB of VRAM, so the result would be wrong. Close some (browser, Spotify, games) and retry."; return }
$envs = @{ GGML_CUDA_REPACK = '1'; GGML_CUDA_MMQ_STREAM_MAX = '16' }; foreach ($k in $envs.Keys) { Set-Item "Env:$k" $envs[$k] }
$mon = Start-Process nvidia-smi -ArgumentList '--query-gpu=clocks.mem,temperature.gpu,utilization.gpu,power.draw --format=csv,noheader,nounits -lms 500' -WindowStyle Hidden -PassThru -RedirectStandardOutput $smi
try {
  'Measuring speed...'
  $c = "-m $model -ngl 99 -fa on -ctk q8_0 -ctv q8_0" -split ' '
  $q = foreach ($i in 1..3) {
    $o = & "$dir\llama-bench.exe" @c -b 64 -ub 64 -p 8 -n 0 -r 60 -o jsonl 2>$null
    $v = @(($o | Select-Object -Last 1 | ConvertFrom-Json).samples_ns | Sort-Object); if (-not $v.Count) { 'FAILED: the benchmark crashed. Lower the clock.'; return }
    $v[[int][math]::Floor($v.Count / 4)] / 1e6
  }
  $ms = ($q | Sort-Object | Select-Object -First 2 | Measure-Object -Average).Average
  "Checking the answers for $Minutes min..."
  $sw = [Diagnostics.Stopwatch]::StartNew(); $n = 0; $bad = 0
  do {
    $t = (& "$dir\llama-perplexity.exe" @c -c 512 -b 8 -ub 8 --chunks 16 -f "$PSScriptRoot\muse-oc-test.txt" 2>&1 | ForEach-Object { "$_" }) -join "`n"
    $r = @([regex]::Matches($t, '\[\d+\]\d+\.\d+') | ForEach-Object Value) -join ' '
    if (-not $r) { 'FAILED: the model crashed. Lower the clock.'; $bad++; break }
    if (-not (Test-Path $ref)) { [IO.File]::WriteAllText($ref, $r) } elseif ($r -ne [IO.File]::ReadAllText($ref)) { $bad++ }
    $n++
  } while ($sw.Elapsed.TotalMinutes -lt $Minutes)
}
finally { Stop-Process -Id $mon.Id -Force -ErrorAction SilentlyContinue; foreach ($k in $envs.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } }
$busy = @(Get-Content $smi | ForEach-Object { , ($_ -split ', *') } | Where-Object { $_.Count -eq 4 -and [double]$_[2] -ge 80 })
$mhz = ($busy | ForEach-Object { [int]$_[0] } | Group-Object | Sort-Object Count -Descending | Select-Object -First 1).Name
[pscustomobject]@{ time = Get-Date -Format 'yyyy-MM-dd HH:mm'; mem_MHz = $mhz; ms_per_pass = [math]::Round($ms, 2); wrong = "$bad of $n"; core_C = ($busy | ForEach-Object { [int]$_[1] } | Measure-Object -Maximum).Maximum; watt = [math]::Round(($busy | ForEach-Object { [double]$_[3] } | Measure-Object -Average).Average) } | Export-Csv $csv -Append
Import-Csv $csv | Format-Table -AutoSize
if ($bad) { 'NOT STABLE: go back at least 100 MHz.' } else { 'Answers are correct. Lower ms_per_pass = faster.' }