# hunt/round7

Round 7 harness: input-contract matrices instead of numeric fuzzing. Report:
`memory/scans/2026-12-09-vllm-metal-round7.md` (owner's bot memory, not in this repo).

Environment used: worktree on vllm-metal main 82babc4 (vLLM 0.35.0), shared venv
plus a PYTHONPATH overlay with the vLLM 0.35.0 macOS wheel, mlx-vlm 0.8.3,
xgrammar 0.2.9, compressed-tensors 0.20.1, allpairspy. Set `MLX_ENABLE_TF32=0`
for float32 parity on M5.

## Contract matrices (B)

| file | what |
|---|---|
| `contract/enumerate_surface.py` | Lists serve CLI / EngineArgs / SamplingParams / PoolingParams / HTTP request fields from the installed vLLM (`surface_v035.json`) |
| `contract/engine_arg_matrix.py` | One fresh in-process engine per engine argument; startup outcome, two normal requests, per-argument semantic probes. `run <model> <out.jsonl> [--kind dense|hybrid] [--only a,b]` |
| `contract/sampling_matrix.py` | SamplingParams single sweep + allpairs; canary after every request; semantic checks per field |
| `contract/schema_fuzz.sh` | schemathesis against `/openapi.json` with health + canary checks |
| `contract/quant_ignored.py` | Is `--quantization <online method>` applied? compares prompt logprobs with no quantization |
| `contract/topk_edge2.py`, `repro_topk_http.sh` | Minimal repro: top_k >= 2**31 with top_p < 1 kills the EngineCore |
| `contract/engine_seed.py` | Engine-level seed reproducibility across fresh processes |

## Architecture sweep (D)

| file | what |
|---|---|
| `arch_sweep.py` | Tiny random float32 checkpoint per HF architecture; teacher-forced prompt logprobs and greedy vs mlx_lm. `run <out.jsonl> [names...]` |
| `fix_arch_configs.py` | Adds the flat config keys mlx-lm still needs (transformers 5 nests rope params) |
| `real_parity.py`, `cmp_parity.py` | Same comparison on a real checkpoint (`R7_F32=1` for float32) |
| `fixtests/test_cohere2_paged.py`, `fixtests/test_afmoe_paged.py` | Layer-level regressions written for the two attention-contract findings |

## Environment / lifecycle (E)

| file | what |
|---|---|
| `e_env.py` | No toolchain + cold caches, read-only dirs, HF offline, odd paths, memory edges |
| `e_lifecycle.py`, `run_lifecycle.sh` | Aborts mid-prefill / mid-spec, sleep interleave, LoRA churn, api-server-count 2, shutdown with in-flight requests; fds/threads/RSS per phase |
| `e_kvstore_corrupt.py` | Truncate or overwrite fs-tier KV block files between restarts |

## #1520 (A)

| file | what |
|---|---|
| `bench_point.sh` | One SiliconBench point: start `vllm serve`, run SiliconBench `benchmark.py`, stop. Swap guard stops the point when swap grows > 1.5 GB |
| `run_matrix_a.sh` | Configs x reps x concurrency, one server per level, waits for load average < 8 |
| `blocks_scaling.py`, `make_tiny_qwen35.py` | Decode ITL vs KV block count on a tiny GDN hybrid |
| `fakews/sitecustomize.py` | Fakes a smaller Metal recommended working set (pool at the wired limit) |
| `memmon.sh` | 1 Hz wired/free/compressed/swap log |

The 08/21 build (acce614 = dev20260821152549) needs its own venv: vLLM 0.27.1 cp312
wheel, `uv pip install -e .` (maturin), and `kernels<0.11` for transformers 5.12.
`VLLM_METAL_MEMORY_FRACTION` was removed in #756 (09-14); pass
`--gpu-memory-utilization` to compare builds across that date.
