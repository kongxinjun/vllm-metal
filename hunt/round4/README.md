# Round-4 bug-hunt harness (vllm-metal, Apple Silicon)

Differential, property, statistical and invariant tests that go below the
`vllm serve` black box. Everything here is local tooling; nothing is meant for
upstream as-is.

## Setup

```sh
source <vllm-metal venv>/bin/activate
DEVELOPER_DIR=/Applications/Xcode-26.3.app/Contents/Developer python -m vllm_metal.metal.build
# extra tools outside the shared venv
uv pip install --target /tmp/r4/extra --python "$(which python)" hypothesis coverage py-spy
export PYTHONPATH=/tmp/r4/extra:$PWD HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo0
mkdir -p /tmp/r4
```

Run GPU-heavy scripts one at a time: concurrent engines on a shared machine hit
Metal `kIOGPUCommandBufferCallbackErrorOutOfMemory` (the KV pool becomes
resident, see vllm-metal #1198).

## Kernel level

| script | what | oracle |
|---|---|---|
| `paged_attn_fuzz.py` | `paged_attention_primitive` over random batches: head 64/80/96/128/256/512, GQA 1–8 (and 6 for the M5 grouped NAX shader), block 8/16/32, decode + prefill mixes, spec-verify windows, sliding window, softcap, sinks, NAX on/off, shuffled block tables, long decode contexts on GQA-decode geometries, TurboQuant caches (`--mode tq`, all K quants × V bits). Unwritten KV slots are poisoned (`--poison nan|big`) because the production pool is `torch.empty`. | FP32 CPU attention (`tests/gqa_test_utils._grouped_paged_reference`, plus sinks) |
| `test_kernels_hypothesis.py` | hypothesis front-end for the attention fuzzer (shrinks failures) and a native-sampler candidate-set property | same |
| `write_kernels_fuzz.py` | `reshape_and_cache` with sentinel-filled caches, padding slots, K/V interleaved strided caches; also reports whether non-contiguous sources are honoured | exact expected cache |
| `tq_encode_fuzz.py` | fused TurboQuant `tq_encode` + scatter, all K quants × V bits 2–8 × head 64–512 | Python `turbo_quant_encode/decode` reconstruction error, untouched rows stay zero |
| `gdn_fuzz.py` | `gdn_linear_attention` (gated delta recurrence): ragged `cu_seqlens` incl. empty requests, PAD slots, sentinel pool slots | float64 numpy recurrence |
| `mla_fuzz.py` | single-pass MLA decode kernel: contexts 1–6000, heads 1–128, heads_per_tg 1/2, block 16/32, shuffled tables, NaN in unwritten latent slots | dense absorbed-MLA float64 |
| `gguf_raw_fuzz.py` | GGUF raw-block kernels (Q2_K/Q3_K/Q6_K/IQ3_XXS/IQ2_S) and MLX-native affine repack (Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/IQ4_NL/IQ4_XS/IQ3_S) on fully random block bytes | `gguf.quants.dequantize`; run with `MLX_ENABLE_TF32=0` (M5 runs f32 GEMM as TF32) |

Metal validation (catches OOB device loads/stores; verify with an OOB probe first):

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
MTL_SHADER_VALIDATION_GLOBAL_MEMORY=1 MTL_SHADER_VALIDATION_FAIL_MODE=allow \
  python hunt/round4/paged_attn_fuzz.py --cases 200 2> val.log
grep -c "Invalid Metal usage" val.log
```

## Sampling

`sampler_stats.py`: chi-square goodness of fit of the native Gumbel kernel
(unseeded batch rows and seeded per-position keys) and the vendored torch
sampler (unseeded and seeded generators) against the float64 distribution
defined by temperature → top-k → min-p → top-p. Tied logits are compared per
value class (which tied token survives a cut is positional). Prints a KS test
of the p-values for uniformity.

## Engine level

| script | what |
|---|---|
| `engine_invariant_fuzz.py` | in-process engine (`VLLM_ENABLE_V1_MULTIPROCESSING=0`); random arrivals, shared prefixes, aborts, tiny KV budgets (preemption), chunked prefill, n>1, prompt logprobs, seeded sampling, optional ngram spec decode (`--extra`), random LoRA adapters with slot swaps (`--loras N`). After every step: runner maps hold no forgotten request, runner token history equals the scheduler's, block `ref_cnt` equals live holders, shared blocks are hashed; after drain everything is freed. Greedy outputs vs the same prompt alone (divergence allowed only at a near tie). |
| `prompt_logprobs_metamorphic.py` | prompt logprobs must not depend on chunk budget / prefix caching / batch / block size; `--dump` per config then `--compare` |
| `replay_probe.py` | rebuild one seeded fuzz round and probe a diverging request alone / after prefix warm-up / inside the full round, printing its first logprobs |
| `resource_soak.py` | abort- and sleep/wake-heavy soak against `vllm serve`, sampling EngineCore footprint / fds / threads |

## Calibration notes

* Greedy divergence threshold (`--tie`, default 0.3 nat) suits Qwen3-0.6B bf16.
  Gemma 4 E2B 4-bit is far noisier: mlx_lm itself differs by mean 0.13 nat
  (max 5.0) between a full forward and 300-token chunks, so use a larger
  threshold or judge with `replay_probe.py` + mlx_lm.
* `sampler_stats.py` excludes configurations with fewer than 3 chi-square bins
  from the p-value KS test (their p-values are degenerate).
