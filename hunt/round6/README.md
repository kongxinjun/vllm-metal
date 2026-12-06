# Round-6 bug-hunt harness (vllm-metal, Apple Silicon)

Baseline: upstream main 576f9b2. Brings `hunt/round3`, `hunt/round4` and
`hunt/round5` forward unchanged (they still run on this main) and adds
targeted tests for every high/medium-risk change merged after 7eae0a8.
Local tooling only; nothing here is meant for upstream as-is.

## Setup

```sh
source <vllm-metal venv>/bin/activate
DEVELOPER_DIR=/Applications/Xcode-26.3.app/Contents/Developer python -m vllm_metal.metal.build
uv pip install --target /tmp/r6/extra --no-deps mlx-vlm==0.8.3 hypothesis sortedcontainers
export PYTHONPATH=/tmp/r6/extra:$PWD HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo0 PYTORCH_ENABLE_MPS_FALLBACK=0
export TMPDIR=/tmp/r6/tmp   # private torch-inductor cache root, see repro_logprobs_compile.py
python -c "import vllm_metal; print(vllm_metal.__file__)"   # must be this worktree
```

Never use `python -I` (drops PYTHONPATH, imports another checkout).

## Targeted tests

| script | PR | what | oracle |
|---|---|---|---|
| `paged_attn_fuzz.py --mode enum` | #1483 | every head size x dtype x block x scenario (decode, split-KV, spec window, prefill, mixed, window, sinks, softcap) + TurboQuant on TQ heads + all GQA geometries; any `Unable to load function` = routing reaches a pruned kernel | FP32 attention (round-5 fuzzer) |
| `paged_attn_fuzz.py --mode mixed --repeat 3` | #1189 | mixed prefill/decode splits incl. one short decode row, split-KV decode next to prefill; each case replayed, outputs must be bit-identical (missing barrier => nondeterminism) | same |
| `paged_attn_fuzz.py --mode gqa-window` | #1401 | sliding windows on all GQA decode geometries (incl. 8/4/256, 8/2/256, 16/8/256, 32/16/128), lengths straddling the window, mixed batches | same |
| `gqa_window_parity.py` + `gqa_vs_mlx_lm.py` | #1401 | Gemma 3 4B, 28 concurrent ~2-3k-token decodes (enough work to admit GQA on sliding layers), producer allowed vs `VLLM_METAL_DISABLE_GQA_DECODE=1`; both scored against mlx_lm | mlx_lm |
| `sampling_filter_fuzz.py` | #1474 #1473 | MLX `sampling_filter` vs MPS `apply_top_k_top_p` vs float64; ties, 1/16-logit bin grids, flat rows, tails > 16 nats, -inf/+inf, top-k / nucleus past the 1024 candidate buffer, extreme T / top-p / min-p, fp16/bf16/fp32 | float64 vLLM semantics |
| `sampler_stats.py` | #1474 | round-4 chi-square on the new kernel with large-vocab / >1024-candidate configs | analytic distribution |
| `gguf_raw_fuzz.py` | #1406 #1458 | IQ2_XS / IQ2_XXS added; SIMD fast vs legacy qmv; row counts not multiple of NR; B=1..9,40; MoE `gather_matmul` with shared and per-assignment x | gguf-py dequant + float64 |
| `test_fs_tier_stateful.py` | #1470 #1398 | hypothesis state machine: stores/loads in flight, injected write errors, restarts; accounting vs disk, temp files, LRU vs model (`FS_MODEL_DISTINCT=1` intended distinct reservation, `0` main's per-job count) | reference LRU model |
| `vlm_mixed_parity.py` | #1484 | Qwen3-VL image + text requests mixed, 96-token budget, repeated images (mm cache), batch vs solo; solo vs `mlx_vlm.generate` | solo / mlx-vlm |
| `determinism.py` | #1189 | 48 mixed requests, three fresh engines, tokens and logprobs must be bit-identical | run-to-run |
| `gguf_tiny_e2e.py` | #1448 #1469 GGUF MoE | tiny random GGUFs from the loader-test writers (qwen3moe, qwen35, merged GDN inputs, qwen35moe, dense Gemma 4) served end to end; `--oracle loader` compares with vllm-metal's own loaded model. Use `MLX_ENABLE_TF32=0` | source model / loader |
| `offload_serve_probe.py`, `offload_roundtrip.py` | #1388 | offload restore via `vllm serve`, reading external prefix-cache hits from `/metrics` (round 5's 1 GiB in-order replay never restored anything) | cold run |
| `gdn_lazy_fuzz.py` | lazy GDN | conv/recurrent decode+prefill kernels plus deferred state updates over a multi-step schedule (join/leave, slot reorder, zero/copy/flush) | float64 recurrence |
| `dflash_random_draft.py` | #1451 | random one-layer DFlash draft (native and Speculators layout); greedy spec vs no-spec; `--blocks`, `--schedule`, `--mixed` | target-only run, mlx_lm at divergences |
| `prism_parity.py` | #1378 | Ternary-Bonsai served vs mlx-vlm language model | mlx-vlm |
| `awq_parity.py` | #1333 | AWQ served at fp16/bf16 vs numpy dequantization (AutoAWQ nibble order) | numpy + mlx_lm fp32 |
| `mla_tiny_e2e.py` | MLA | tiny random DeepSeek-V2 dense/MoE served vs mlx_lm | mlx_lm |
| `test_tq_prefill_plan.py` | TQ prefill | hypothesis property test of the bounded-materialization planner: gather sources, dedup, restore permutation, workspace cap, admission threshold (CPU only) | brute force |
| `resource_soak.py` | round-4 suspicion | hour-scale soak, one request-shape bucket per cycle, footprint split by category; `--analyze` | per-bucket growth |

## Repros

| script | finding |
|---|---|
| `repro_logprobs_compile.py nocc|stale` | a logprobs request needs a working clang++ at runtime (torch inductor); without one, or with a stale inductor precompiled header, EngineCore dies |
