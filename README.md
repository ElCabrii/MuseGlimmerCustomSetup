# Muse Glimmer 1.5 30B on an RTX 3080 10GB

Patched llama.cpp (CUDA backend, DFlash-2 drafter, sampler), launcher, benchmarks and overclock test. Windows 11, i7-13700KF, 32 GB DDR4.

| Setup | Speed |
|---|---|
| Stock b13267, IQ2_M, no drafter | 41 tok/s |
| Stock b13267, IQ2_XXS + drafter (most chats failed with HTTP 500) | 61 tok/s |
| Patched, IQ2_XS + tuned drafter | 123.5 tok/s, 27.4 ms/round |
| Same, memory +1000, power limit 400 W, desktop app closed | 157-159 tok/s, 23 ms/round (about 147 on text as hard as the row above) |

Patched rows: 2026-12-21/22, 24 replies per run, 8k context. The stock rows come from an earlier, separate test. At 32k, replies through OpenCode were mostly 120-180 tok/s.
All speed tests asked for low thinking effort (`reasoning_effort: low`). Without it the model thinks much longer and can use up the token limit before it answers.
The CUDA changes keep perplexity: 6.781 vs 6.782, KL divergence 0.001247.

## Use

- `muse.ps1 -Fast` serves http://127.0.0.1:8090/v1 with 32k context, `-Ctx N` changes that, `-Stop` ends it. Without `-Fast`: stock engine, IQ2_M.
- Other programs must use less than ~0.7 GB of VRAM (~0.85 GB at 8k). Above that Windows spills the model to RAM: 53 tok/s with Chrome and Spotify open.
- `muse-oc-test.ps1` tests a GPU memory clock: speed, and whether the results stay identical. `-Minutes 30` for the final setting.
- Paths are hardcoded for this PC (`C:\Users\gabde\...`).

## Models (not in the repo)

- `Muse-IQ2_XS-out4.gguf`: [IQ2_XS](https://huggingface.co/aimlapi/Muse-Glimmer-1.5-30B-Uncensored-GGUF) with `output.weight` requantized to IQ4_XS (`llama-quantize`, type COPY).
- `dflash-i2xs.gguf`: the BF16 DFlash-2 drafter (unsloth) quantized with `models/dflash.imatrix.gguf`.
- The type of every tensor is in `models/*.types.txt`, checksums in `models/SHA256SUMS`.

## Rebuild the engine

1. Clone https://github.com/ggml-org/llama.cpp as `llama-src`, check out `fe1563f`, then `git am` the files in `muse-llama-patches` in order.
2. Put the CUDA 13.5 toolkit in `cuda135` (NVIDIA's redistributable archives: cccl, cuda_crt, cuda_cudart, cuda_nvcc, cuda_nvml_dev, cuda_nvtx, cuda_profiler_api, libcublas, libnvvm). Install the Visual Studio 2022 Build Tools.
3. Set `T` in `muse-llama-patches/build.cmd` and run it with the targets `ggml-cuda llama llama-common`.
4. Copy the b13267 release to a new folder and replace `ggml-cuda.dll`, `llama.dll` and `llama-common.dll` there (see `bench/deploy.ps1`).

| Switch | Effect |
|---|---|
| `GGML_CUDA_REPACK=1` | repacked IQ2_XS weights and fused mat-muls |
| `GGML_CUDA_MMQ_STREAM_MAX=16` | few-row kernels for up to 16 tokens |
| `LLAMA_DFLASH_SHORT=7` | draft 7 tokens, or up to `--spec-draft-n-max` when that is likely to pay off |
| `GGML_CUDA_DIRECT_FUSE=0` | turns the src1 fusion off |
| `GGML_CUDA_PROF=1` with `GGML_CUDA_DISABLE_GRAPHS=1` | op profile |
| `LLAMA_ROUND_PROF=400` | round timers |

## Tried without gain

Other read order or allocation, smaller drafter vocabulary, n-gram copies in the draft, K/V rotation off, longer fixed drafts. Adaptive draft length is only worth 1-2.5%.

## Open

- 30-minute and game test of the +1000 memory clock.
- Retraining the drafter: maybe +10%, uncertain. Estimate: 7 h of example generation (~200 GB), 3-4 h of training.
- Some desktop state slows each pass by ~13%. Not Chrome, window visibility or the memory clock.
- 128k context only fits without the drafter (65 tok/s on a short prompt, long prompts untested).

`bench/` holds the scripts as they were used, `bench/cuda/` the kernel microbenchmarks. They expect the original temp folder layout.
