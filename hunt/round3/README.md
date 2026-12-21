# vllm-metal round-3 bug hunt harness (2026-11-30, upstream main f2717e6)

Not for upstream. Scripts used for the round-3 report.

- `serve.sh` — start `vllm serve` in the background with the hunt env and wait for /health.
- `greedy_diff.py` — collect greedy completions (top-5 logprobs) and diff two runs, separating near-ties from real divergences.
- `leak_probe.py` — rounds of mixed requests (incl. streaming aborts) while sampling EngineCore `footprint`.
- `hf_overrides_rope.py` — shows `--hf-overrides` rope_scaling never reaches the MLX model (server vs mlx_lm with/without YaRN).
- `yarn_long_ctx.py` — per-bucket prompt logprobs over ~48k tokens (server vs mlx_lm plain/YaRN).
- `yarn_needle.py` — needle retrieval at 45k/100k tokens, mlx_lm plain vs YaRN, or against a running server (`--server-port`).
