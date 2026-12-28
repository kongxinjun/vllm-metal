# hunt/round10

Round 10 upgraded bug-hunting harness targeting `086c2ad2..origin/main` (`26633d0f`, vLLM 0.36.0) on Apple Silicon.

## Core Infrastructure

| File | Role |
|---|---|
| `common_r10.py` | Process-group-isolated runner, swap guard, JSONL logger, and expanded Tiny model factory (padded-vocab Qwen3, LongRoPE Phi-3, ShortConv LFM2, Mamba-2 hybrid, GDN hybrid, FP8 / non-FP8 quant configs) |
| `surface_diff_v036.py` | Enumerates vLLM 0.36.0 `EngineArgs`, `SamplingParams`, `PoolingParams`, HTTP request models, and MRv2 Triton overrides, and diffs against v0.35.0 |
| `diff_oracle.py` | Differential oracle for `MLX vs PyTorch-MPS` and `Mixed Batch vs Serial Reference` parity |
| `stateful_scheduler_sm.py` | Reproducible multi-step stateful scheduler driver (prefill, chunked prefill, decode, prefix hit, abort mid-block, tight-KV preemption, sleep/wake) |

## Attack Suites

| Priority | File | Target |
|---|---|---|
| P0-1 | `v036_contract_diff_r10.py` | `#1727` vLLM 0.36.0 contract drift & MRv2 override audit |
| P0-2 | `mps_structured_and_split_kv_r10.py` | `#1726` MPS structured outputs & `#1683` MPS split-buffer KV cache |
| P0-3 | `mps_fp8_contract_and_kernel_r10.py` | `#1668` MPS W8A8 E4M3 FP8 linear contract & kernel boundaries |
| P0-4 | `hybrid_align_mamba_shortconv_r10.py` | `#1539` Align deferred materialization, `#1725` Mamba-2 mixed decode, `#1575` LFM ShortConv kernel, `#1710` LongRoPE |
| P1-1 | `mla_splitkv_r10.py` | `#1526` MLA 16x8x4 `simdgroup_matrix` & analytical Split-KV |
| P1-2 | `kv_offload_v036_r10.py` | `#1727` `fs_tier` partial-load & `#1710` `longrope_short` namespace |
| Probes | `probes/` | Standalone minimal reproducers verified on clean `origin/main` |
