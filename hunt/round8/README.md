# hunt/round8

Round 8 harness: fine-grained contract, lifecycle, and new-feature stress suite
targeting changes merged into `vllm-metal` after Round 7 (`82babc4..7040e63`).

## Modules

| File | Focus |
|---|---|
| `common.py` | Tiny Qwen3/LoRA checkpoint builders, swap guard, process-group-isolated runner, JSONL logger |
| `xgrammar_matrix.py` | MLX xgrammar structured output (#1555): schema/regex/choice/EBNF/json_object, mixed batches, sampling combos, unsatisfiable `-inf` intersections, padded vocab, chunked prefill, prefix cache, LoRA, spec decode |
| `mps_contract_matrix.py` | PyTorch-MPS sampling (#1534, #1598) & feature gating (#1567): allowed_token_ids, logit_bias, min_tokens, penalties, top_k int32 overflow, OOB IDs, mixed batch, MPS/pooling/generate gating matrix |
| `spec_decode_lifecycle.py` | Speculative decoding async overlap & deferred readback (#1553, #1631): greedy oracle, prefix cache, chunked prefill, structured output, sleep/wake, tight-KV preemption, HTTP mid-decode abort waves |
| `new_kernels_and_archs.py` | Newly merged kernels & archs: NAX packed prefill (#1638), shared packed lookup (#1573), GQA multi-row window decode (#1524), Inkling fused short conv (#1528), and `mamba_cache_dtype` runtime probe |
| `pooling_and_vlm.py` | Real Encoder/Pooling (`BAAI/bge-small-en-v1.5`) HF parity + `PoolingParams` + HTTP endpoints; VLM multimodal image edge cases (1x1, 16x16, 1024x16, RGBA, grayscale, multi-image, corrupt base64, structured output) |
| `check_round7_carryover.py` | Quick status check on Round 7 carryover items (`--hf-overrides` and `afmoe`) |
| `probes/` | Standalone minimal reproducers for candidate bugs found in Round 8 |
