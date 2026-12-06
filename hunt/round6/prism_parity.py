# SPDX-License-Identifier: Apache-2.0
"""Prism Ternary-Bonsai (prism_hadamard_qwen35, #1378) served vs mlx-vlm.

Teacher-forced: each prompt's served ``prompt_logprobs`` (chunked prefill and
prefix caching on, GDN hybrid state) against the mlx-vlm language model's full
forward on the same token ids. A dense Qwen3.5 checkpoint is the noise
calibration when given (``--calib``).

    python hunt/round6/prism_parity.py --model ~/.cache/hunt-models/Ternary-Bonsai-2-2B-mlx-2bit
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def prompts(tok, n: int) -> list[list[int]]:
    ids = tok.encode("\n".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md"))))
    rng = random.Random(0)
    shared = ids[:500]
    out = []
    for i in range(n):
        start = rng.randrange(len(ids) - 3000)
        body = ids[start:start + rng.choice([64, 300, 900, 1800])]
        out.append(shared + body if i % 3 == 0 else body)
    return out


def served(model: str, ps, budget: int):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(model=model, max_model_len=4096, gpu_memory_utilization=0.25,
              max_num_batched_tokens=budget, enable_prefix_caching=True, max_num_seqs=8,
              limit_mm_per_prompt={"image": 0, "video": 0})
    res = llm.generate([TokensPrompt(prompt_token_ids=p) for p in ps],
                       SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0))
    out = [[next(iter(d.values())).logprob for d in r.prompt_logprobs[1:]] for r in res]
    del llm
    return out


def reference(model: str, ps):
    from mlx_vlm import load

    m, _ = load(model)
    lm = m.language_model
    out = []
    for p in ps:
        res = lm(mx.array([p]))
        logits = (res.logits if hasattr(res, "logits") else res).astype(mx.float32)
        lp = np.array((logits - mx.logsumexp(logits, axis=-1, keepdims=True))[0])
        out.append([float(lp[t - 1, p[t]]) for t in range(1, len(p))])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / ".cache/hunt-models/Ternary-Bonsai-2-2B-mlx-2bit"))
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--budget", type=int, default=256)
    a = ap.parse_args()
    import vllm_metal
    from transformers import AutoTokenizer

    print("vllm_metal from", vllm_metal.__file__, flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    ps = prompts(tok, a.n)
    got = served(a.model, ps, a.budget)
    ref = reference(a.model, ps)
    all_d = []
    for i, (g, r) in enumerate(zip(got, ref)):
        d = np.abs(np.array(g) - np.array(r))
        all_d.append(d)
        seg = [f"{d[j:j + 256].mean():.3f}" for j in range(0, len(d), 256)]
        print(f"prompt {i} len {len(ps[i])}: mean {d.mean():.4f} max {d.max():.3f}; per-256 {' '.join(seg)}")
    flat = np.concatenate(all_d)
    print(f"ALL: mean |served - mlx-vlm| {flat.mean():.4f}, p99 {np.percentile(flat, 99):.3f}, max {flat.max():.3f}")


if __name__ == "__main__":
    main()
