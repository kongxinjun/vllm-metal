# SPDX-License-Identifier: Apache-2.0
"""MLA end to end: a tiny random DeepSeek-V2 (dense and MoE) served vs mlx_lm.

Earlier rounds fuzzed only the single-pass MLA decode kernel. This serves a
random checkpoint (mlx_lm parameter names, bf16 or f32) through the engine,
with chunked prefill, prefix caching, mixed lengths and greedy decode, and
compares teacher-forced prompt logprobs and greedy continuations with the
mlx_lm model the checkpoint came from.

    python hunt/round6/mla_tiny_e2e.py --dtype float32
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models import deepseek_v2  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests.test_gguf_loader import _write_minimal_tokenizer  # noqa: E402


def build(path: Path, moe: bool, dtype: str):
    args = deepseek_v2.ModelArgs(
        vocab_size=512, hidden_size=256, intermediate_size=512, moe_intermediate_size=128,
        num_hidden_layers=3, num_attention_heads=8, num_key_value_heads=8,
        n_shared_experts=1 if moe else None, n_routed_experts=8 if moe else None,
        num_experts_per_tok=2 if moe else None, first_k_dense_replace=1 if moe else 0,
        kv_lora_rank=128, q_lora_rank=192, qk_rope_head_dim=32, v_head_dim=64,
        qk_nope_head_dim=64, max_position_embeddings=4096, topk_method="greedy",
        rope_scaling={"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 1024,
                      "beta_fast": 32, "beta_slow": 1, "mscale": 0.707, "mscale_all_dim": 0.707})
    model = deepseek_v2.Model(args)
    rng = np.random.default_rng(0)
    weights = []
    for name, p in tree_flatten(model.parameters()):
        v = rng.standard_normal(p.shape).astype(np.float32)
        v = 1 + 0.1 * v if "norm" in name else v / np.sqrt(p.shape[-1])
        weights.append((name, mx.array(v)))
    model.load_weights(weights)
    mxdt = {"float32": mx.float32, "bfloat16": mx.bfloat16}[dtype]
    model.set_dtype(mxdt)
    path.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(path / "model.safetensors"), dict(tree_flatten(model.parameters())),
                        metadata={"format": "mlx"})
    cfg = {**{k: v for k, v in asdict(args).items() if v is not None}, "architectures": ["DeepseekV2ForCausalLM"], "torch_dtype": dtype,
           "tie_word_embeddings": False}
    (path / "config.json").write_text(json.dumps(cfg))
    _write_minimal_tokenizer(str(path), args.vocab_size)
    model.eval()
    return model


def prompts(seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    base = [rng.randrange(3, 512) for _ in range(400)]
    out = []
    for i in range(10):
        if i % 3 == 0:
            out.append(base[: rng.choice([50, 200, 400])] + [rng.randrange(3, 512) for _ in range(rng.randint(1, 40))])
        else:
            out.append([rng.randrange(3, 512) for _ in range(rng.choice([1, 5, 31, 64, 129, 700]))])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--budget", type=int, default=64)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    import vllm_metal
    print("vllm_metal from", vllm_metal.__file__, flush=True)
    for moe in (False, True):
        path = Path(tempfile.mkdtemp(prefix="mla-", dir=os.environ.get("TMPDIR", "/tmp")))
        ref = build(path, moe, a.dtype)
        ps = prompts(1)
        llm = LLM(model=str(path), dtype=a.dtype, max_model_len=1024, gpu_memory_utilization=0.08,
                  max_num_batched_tokens=a.budget, enable_prefix_caching=True, max_num_seqs=8)
        res = llm.generate([TokensPrompt(prompt_token_ids=p) for p in ps],
                           SamplingParams(max_tokens=16, temperature=0.0, prompt_logprobs=0, logprobs=1))
        errs, gen_ok = [], 0
        for p, r in zip(ps, res):
            seq = p + list(r.outputs[0].token_ids)
            logits = ref(mx.array([seq])).astype(mx.float32)
            lp = np.array((logits - mx.logsumexp(logits, axis=-1, keepdims=True))[0])
            got = [next(iter(d.values())).logprob for d in r.prompt_logprobs[1:]]
            errs.extend(abs(g - lp[t - 1, p[t]]) for t, g in zip(range(1, len(p)), got))
            # Greedy continuation: each emitted token must be the reference argmax
            # (or within 1e-3 of it, for f32 ties).
            ok = all(lp[len(p) - 1 + j, tok] >= lp[len(p) - 1 + j].max() - 1e-3
                     for j, tok in enumerate(r.outputs[0].token_ids))
            gen_ok += ok
        e = np.array(errs)
        print(f"{'MoE' if moe else 'dense'} {a.dtype}: prompt logprobs mean |served - mlx_lm| {e.mean():.2e} "
              f"max {e.max():.2e}; greedy continuations consistent with reference argmax: {gen_ok}/{len(ps)}",
              flush=True)
        del llm


if __name__ == "__main__":
    main()
