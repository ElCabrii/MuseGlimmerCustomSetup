# Dot-source, then: AB @{ 'name' = @{ENV='v'}; ... } [-P 8] [-R 60] [-Loops 4]. Interleaved runs, lower quartile of all samples per setting (noise only adds time).
. 'C:\Users\gabde\AppData\Local\Temp\opencode\diag\lb.ps1'
function AB($Sets, [int]$P = 8, [int]$R = 60, [int]$Loops = 4, [string]$Extra = '') {
  $all = [ordered]@{}; foreach ($k in $Sets.Keys) { $all[$k] = @() }
  for ($l = 0; $l -lt $Loops; $l++) {
    foreach ($k in $Sets.Keys) {
      $h = @{ GGML_CUDA_MMQ_STREAM_MAX = '16'; GGML_CUDA_REPACK = '1' } + $Sets[$k]
      for ($i = 0; $i -lt 20 -and (Get-Vram) -gt 1000; $i++) { Start-Sleep 2 }
      foreach ($n in $h.Keys) { [Environment]::SetEnvironmentVariable($n, $h[$n], 'Process') }
      $a = "-m $model -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 64 -ub 64 -p $P -n 0 -r $R -o jsonl $Extra".Trim() -split ' +'
      $o = & "$e\llama-bench.exe" @a 2>"$env:TEMP\opencode\lb.err"
      foreach ($n in $h.Keys) { Remove-Item "Env:$($n)" -ErrorAction SilentlyContinue }
      $s = @(($o | Select-Object -Last 1 | ConvertFrom-Json).samples_ns | Sort-Object); if (-not $s.Count) { "$k FAILED"; Get-Content "$env:TEMP\opencode\lb.err" -Tail 4; return }
      $all[$k] += , ($s[[int][math]::Floor($s.Count / 4)] / 1e6)
    }
  }
  foreach ($k in $all.Keys) { $v = $all[$k] | Sort-Object; '{0,-34} p{1}: {2:N2} ms   (runs {3})' -f $k, $P, (($v[0] + $v[1]) / 2), (($all[$k] | ForEach-Object { '{0:N2}' -f $_ }) -join ' ') }
}
