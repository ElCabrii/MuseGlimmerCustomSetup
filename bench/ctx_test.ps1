$s = 'C:\Users\gabde\.local\share\opencode\files\scripts'; $exe = 'C:\Users\gabde\llama.cpp\b13267-patched\llama-server.exe'; $m = 'C:\Users\gabde\models\Muse-Glimmer-1.5-30B-Uncensored-GGUF'
$log = "$env:TEMP\opencode\ctx.log"; function V { [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -join '') }
"others use $(V) MB"
'== 1. OpenCode itself, 32k context, drafter on'
& "$s\muse.ps1" -Fast -Ctx 32768
$sw = [Diagnostics.Stopwatch]::StartNew()
$j = Start-Process opencode.cmd -ArgumentList 'run -m muse/muse-glimmer-30b --archived --title muse-test "Reply with one short sentence: what is the capital of France? Do not use tools."' -WorkingDirectory "$env:TEMP\opencode" -NoNewWindow -PassThru -RedirectStandardOutput "$env:TEMP\opencode\ocrun.out" -RedirectStandardError "$env:TEMP\opencode\ocrun.err"
if (-not $j.WaitForExit(180000)) { 'opencode run: no answer after 180 s'; $j.Kill($true) }
"took $([int]$sw.Elapsed.TotalSeconds) s; answer:"; Get-Content "$env:TEMP\opencode\ocrun.out", "$env:TEMP\opencode\ocrun.err" | Where-Object { $_.Trim() } | Select-Object -Last 8
Select-String -Path "$env:TEMP\muse-server.log" -Pattern 'n_tokens = |exceed|print_timing|error' | ForEach-Object { ($_.Line -replace '^\S+ \S+ ', '').Trim() } | Select-Object -Last 10
& "$s\muse.ps1" -Stop; Start-Sleep 5
'== 2. 128k context, prompt of about 100k tokens'
$txt = [IO.File]::ReadAllText("$s\muse-oc-test.txt"); $sb = [Text.StringBuilder]::new(); $i = 0
while ($sb.Length -lt 400000) { $i++; [void]$sb.Append("`n`n# Part $i`n$txt"); if ($i -eq 2) { [void]$sb.Append("`nThe code word is BLUE HERON 4417.`n") } }
$base = '--host', '127.0.0.1', '--port', '8090', '--jinja', '-np', '1', '--fit', 'off', '-c', '131072', '-fa', 'on', '-ngl', '99', '-ctk', 'q8_0', '-ctv', 'q8_0', '-m', "$m\Muse-IQ2_XS-out4.gguf", '--cache-ram', '0', '--grammar-file', "$s\muse.gbnf"
$dr = '-md', "$m\drafter\dflash-i2xs.gguf", '-ngld', '99', '-ctkd', 'q8_0', '-ctvd', 'q8_0', '--spec-draft-n-ubatch', '16', '--spec-type', 'draft-dflash2', '--spec-draft-n-max', '15', '--spec-draft-sampling', 'probabilistic', '-otd', 'selector_.*=CPU'
$env:GGML_CUDA_REPACK = '1'; $env:GGML_CUDA_MMQ_STREAM_MAX = '16'; $env:LLAMA_DFLASH_SHORT = '7'
foreach ($c in @(@{ n = 'no drafter, ub 64'; a = $base + @('-ub', '64', '-b', '64') }, @{ n = 'no drafter, ub 256'; a = $base + @('-ub', '256', '-b', '256') }, @{ n = 'drafter (will spill)'; a = $base + @('-ub', '64', '-b', '64') + $dr })) {
  $p = Start-Process $exe -ArgumentList $c.a -WindowStyle Hidden -PassThru -RedirectStandardError $log -RedirectStandardOutput "$log.out"
  try {
    for ($k = 0; $k -lt 90 -and -not $p.HasExited; $k++) { try { if ((Invoke-WebRequest http://127.0.0.1:8090/health -TimeoutSec 2).StatusCode -eq 200) { break } } catch { Start-Sleep 1 } }
    if ($p.HasExited) { "$($c.n): did not start"; Get-Content $log -Tail 3; continue }
    foreach ($q in @(@{ t = 'short'; x = '' }, @{ t = 'long'; x = $sb.ToString() })) {
      $b = @{ messages = @(@{ role = 'user'; content = "$($q.x)`n`nIf a code word was mentioned above, state it first. Then write a 250 word story about a lighthouse." }); max_tokens = 500 } | ConvertTo-Json -Depth 5
      try { $r = Invoke-RestMethod http://127.0.0.1:8090/v1/chat/completions -Method Post -ContentType 'application/json' -Body $b -TimeoutSec 900 } catch { "$($c.n) $($q.t): ERROR $($_.Exception.Message)"; continue }
      $sh = ((Get-Counter "\GPU Process Memory(pid_$($p.Id)*)\Shared Usage" -ErrorAction SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum).Sum / 1MB
      '{0} {1}: prompt {2} tok at {3:N0} tok/s = {4:N0} s | answer {5:N1} tok/s | card {6} MB, shared {7:N0} MB | code word found: {8}' -f $c.n, $q.t, $r.timings.prompt_n, $r.timings.prompt_per_second, ($r.timings.prompt_ms / 1000), $r.timings.predicted_per_second, (V), $sh, ("$($r.choices[0].message.content)" -match '4417')
    }
  } finally { if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }; Start-Sleep 5 }
}
"done, others use $(V) MB, servers left $(@(Get-Process llama-server -ErrorAction SilentlyContinue).Count)"