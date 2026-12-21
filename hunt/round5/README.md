# Round-5 bug-hunt harness (vllm-metal, Apple Silicon)

Round 5 targeted recently merged code and open user issues. It reuses the
round-4 harness (`hunt/round4` on this fork) and adds parity oracles for new
model families and repros for the candidates. Local tooling only.

## Setup

```sh
source <vllm-metal venv>/bin/activate
DEVELOPER_DIR=/Applications/Xcode-26.3.app/Contents/Developer python -m vllm_metal.metal.build
export PYTHONPATH=$PWD HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo0
mkdir -p /tmp/r5
```

Do not run these with `python -I`: it drops `PYTHONPATH`, and an editable
install of another checkout is then imported instead of this one.

## Oracles

| script | what | oracle |
|---|---|---|
| `teacher_forced_parity.py` | long prompts (cross sliding windows) scored with `prompt_logprobs` through the in-process engine; per-256-position drift segments; `--llm-kwargs` for chunking/TQ, `--lora` for a PEFT adapter | `ref`: mlx_lm full forward (with `--lora`: linears wrapped by hand); `ref-tf`: transformers fp32, which dequantizes a GGUF with gguf-py (independent of vllm-metal's GGUF code) |
| `tq_oracle.py` | TurboQuant end-to-end error | mlx_lm with K/V passed through vllm-metal's Python `turbo_quant_encode_*`/`decode_*`; separates algorithmic error from kernel error |
| `prompt_logprobs_metamorphic.py` | round-4 script plus `--extra` (LLM kwargs JSON) and a mean-of-means line | metamorphic |
| `engine_invariant_fuzz.py` | round-4 fuzzer; reads nested `text_config` for LoRA shapes | invariants + solo greedy |
| `paged_attn_fuzz.py` | round-4 fuzzer plus `--heads` (e.g. `112,192`) | FP32 attention |
| `offload_roundtrip.py` | greedy output after KV offload restore vs cold; `--no-offload` / `--no-prefix` controls | cold run |

## Repros

| script | finding |
|---|---|
| `repro_head_size.py --head-dim 32` | head sizes without a kernel instance start fine and kill EngineCore on the first request |
| `repro_looped_draft.py --model mlx-community/Nanbeige4.2-3B-OptiQ-4bit` | looped model as draft fails at startup with a KV-layer-count error |
| `vlm_spec_refusal.py spec|nospec` | Qwen3-VL + ngram (#1364); used to validate PR #1462 |

## Calibration

* Nanbeige 4.2 3B OptiQ-4bit vs mlx_lm: mean |Δlogprob| ≈ 0.06 (top-1 97 %);
  Gemma 3 4B QAT ≈ 0.035; Gemma 3 1B QAT ≈ 0.009; Gemma 3 270m GGUF vs
  transformers-dequant ≈ 0.05.
* TurboQuant on Qwen3-0.6B: K q8_0 alone costs ≈ 0.10 nat/token and K q4_0
  ≈ 0.92 (Qwen3 keys have outlier channels, max |k| ≈ 492 vs median ≈ 1).
  The served result matches the Python-reference simulation, so use
  `tq_oracle.py`, not bf16, as the TQ baseline.
