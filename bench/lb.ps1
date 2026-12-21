# Dot-source, then: Bench <label> @{ENV='value'} [-P 'prompt sizes'] [-R reps]. Medians per decode. Waits until the card is nearly empty, and flags a run that started or ended with other programs in VRAM.
$e = 'C:\Users\gabde\llama.cpp\b13267-patched'; $model = 'C:\Users\gabde\models\Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-IQ2_XS-out4.gguf'
function Get-Vram { [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -join '') }
function Bench([string]$label, [hashtable]$Env = @{}, [string]$P = '5,8,16,64', [int]$R = 20, [string]$Extra = '') {
  $all = @{ GGML_CUDA_MMQ_STREAM_MAX = '16' } + $Env
  for ($i = 0; $i -lt 20 -and (Get-Vram) -gt 1000; $i++) { Start-Sleep 2 }
  $v0 = Get-Vram
  foreach ($k in $all.Keys) { [Environment]::SetEnvironmentVariable($k, $all[$k], 'Process') }
  $a = "-m $model -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 64 -ub 64 -p $P -n 16 -r $R -o jsonl $Extra".Trim() -split ' +'
  $o = & "$e\llama-bench.exe" @a 2>"$env:TEMP\opencode\lb.err"; $x = $LASTEXITCODE
  foreach ($k in $all.Keys) { Remove-Item "Env:$($k)" -ErrorAction SilentlyContinue }
  if ($x) { "$label FAILED ($x)"; Get-Content "$env:TEMP\opencode\lb.err" -Tail 5; return }
  Start-Sleep 1; $v1 = Get-Vram
  $times = foreach ($l in $o) { $j = $l | ConvertFrom-Json; $s = @($j.samples_ns | Sort-Object); $div = if ($j.n_gen) { $j.n_gen } else { 1 }; '{0} {1,6:N2}' -f $(if ($j.n_gen) { 'tg1' } else { "p$($j.n_prompt)" }), ($s[[int][math]::Floor($s.Count/2)]/1e6/$div) }
  '{0,-22} {1}   vram {2}/{3}{4}' -f $label, ($times -join ' | '), $v0, $v1, $(if ($v0 -gt 1000 -or $v1 -gt 1000) { '  NOT CLEAN' } else { '' })
}