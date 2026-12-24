# vllm-metal Bug Hunt Suites

- `round9/` — Round 9 (`086c2ad2`, post-`7040e63` 25 PRs): `--masked-token-ids` (#1591), `prompt_logprob_start` (#1641), PyTorch-MPS MRv2 logprobs (#1355) & unquantized MoE `grouped_mm` (#1660/#1665/#1667), KV offload safetensors isolation (#1655/#1635) & `MetalConfig` singleton audit (#1656), new kernels (#1654/#1674/#1644/#1614/#1681/#1679/#1659/#1676), full contract matrix (`--hf-overrides`, pooling registry, `SamplingParams`, LoRA), E2E mixed chaos, and standalone minimal reproducers under `round9/probes/`.
