# hunt/round9

Round 9 harness targeting changes merged in `7040e63..086c2ad2` (25+ PRs) and
fine-grained vLLM contract / kernel / lifecycle boundaries on Apple Silicon.

## Modules

| File | Focus |
|---|---|
| `common.py` | Tiny Qwen3 / Qwen3MoE / LoRA builders, swap guard, process-group-isolated subprocess runner, JSONL logger |
| `masked_and_prompt_logprobs.py` | Face 1: `--masked-token-ids` (#1591) & `prompt_logprob_start` (#1641) full interaction matrix (xgrammar, spec decode, prefix cache, chunked prefill, mixed batch, MPS, pooling) |
| `mps_logprobs_and_moe.py` | Face 2: PyTorch-MPS MRv2 logprobs (#1355) & unquantized MoE `grouped_mm` (#1660/#1665/#1667) unit + E2E parity |
| `kv_offload_and_lifecycle.py` | Face 3: KV Offload safetensors isolation (#1655/#1635), corrupt disk block handling, `MetalConfig` singleton sticky state audit (#1656 siblings) |
| `new_kernels_r9.py` | Face 4: NAX D256/D512 + per-query sinks (#1654/#1674), Qwen4 QSA (#1644), GGUF Q4_K (#1681), NgramProposer (#1676) |
| `contract_matrix_r9.py` | Face 5: Pooling registry & variant audit (#1663 siblings), `--hf-overrides` comparison, `SamplingParams` + multi-LoRA edge matrix |
| `e2e_chaos_r9.py` | Face 6: Multi-wave mixed workload chaos (normal + `prompt_logprob_start` + xgrammar + `--masked-token-ids` + tight-KV preemption + sleep/wake + canary) |
| `probes/` | Standalone minimal reproducers for verified candidate bugs |
