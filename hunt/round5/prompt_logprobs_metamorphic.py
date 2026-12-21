# SPDX-License-Identifier: Apache-2.0
"""Metamorphic check: prompt logprobs must not depend on how a prompt is fed.

Run once per configuration with ``--dump``; then ``--compare`` two dumps.
Configurations differ in chunked-prefill budget, prefix caching (prompts share
prefixes and repeat, so later ones hit the cache), KV budget (preemption),
batch size and block size. Per prompt position we compare the logprob of the
actual next token; differences beyond bf16 noise point at wrong positions,
stale cache reads or mis-assembled chunks.

  python hunt/round4/prompt_logprobs_metamorphic.py --dump /tmp/r5/plp_ref.json \
      --batched-tokens 4096 --no-prefix-caching
  python hunt/round4/prompt_logprobs_metamorphic.py --dump /tmp/r5/plp_chunk.json \
      --batched-tokens 48 --blocks 80
  python hunt/round4/prompt_logprobs_metamorphic.py --compare /tmp/r5/plp_ref.json /tmp/r5/plp_chunk.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
ROOT = Path(__file__).resolve().parents[2]


def prompts(tokenizer, seed: int, n: int) -> list[list[int]]:
    text = "\n".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md")))
    toks = tokenizer.encode(text)
    rng = random.Random(seed)
    base = rng.randrange(0, len(toks) - 3000)
    out = []
    for i in range(n):
        r = rng.random()
        if r < 0.4:
            p = toks[base : base + rng.randint(20, 700)]
        elif r < 0.6 and out:
            p = list(rng.choice(out))  # exact repeat -> full prefix hit
        else:
            s = rng.randrange(0, len(toks) - 800)
            p = toks[s : s + rng.randint(2, 700)]
        out.append(p)
    return out


def dump_mlx_ref(args) -> None:
    """Unpaged full-context mlx_lm prompt logprobs for the same prompts."""
    import mlx.core as mx
    from mlx_lm import load

    model, tok = load(args.model)
    ps = prompts(tok._tokenizer if hasattr(tok, "_tokenizer") else tok, args.seed, args.n)
    res = {}
    for i, p in enumerate(ps):
        logits = model(mx.array(p)[None])[0].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = mx.array(p[1:])
        vals = mx.take_along_axis(lp[:-1], tgt[:, None], axis=-1)[:, 0] if len(p) > 1 else mx.array([])
        res[i] = {"prompt": p, "plp": [None] + vals.tolist(), "out": []}
    Path(args.dump).write_text(json.dumps(res))
    print(f"dumped mlx_lm reference for {len(res)} prompts to {args.dump}")


def dump(args) -> None:
    from vllm import LLM, SamplingParams

    kw = dict(
        max_model_len=1024,
        max_num_batched_tokens=args.batched_tokens,
        enable_prefix_caching=not args.no_prefix_caching,
        max_num_seqs=args.max_num_seqs,
        seed=0,
        gpu_memory_utilization=args.gpu_util,
    )
    if args.blocks:
        kw["num_gpu_blocks_override"] = args.blocks
    if args.block_size:
        kw["block_size"] = args.block_size
    kw.update(json.loads(args.extra))
    llm = LLM(args.model, **kw)
    ps = prompts(llm.get_tokenizer(), args.seed, args.n)
    sp = SamplingParams(temperature=0.0, max_tokens=4, prompt_logprobs=0, logprobs=0)
    res = {}
    if args.one_by_one:
        outs = [llm.generate([{"prompt_token_ids": p}], sp, use_tqdm=False)[0] for p in ps]
    else:
        outs = llm.generate([{"prompt_token_ids": p} for p in ps], sp, use_tqdm=False)
    for i, (p, o) in enumerate(zip(ps, outs)):
        lp = [None] + [d[t].logprob for d, t in zip(o.prompt_logprobs[1:], p[1:])]
        res[i] = {"prompt": p, "plp": lp, "out": list(o.outputs[0].token_ids)}
    Path(args.dump).write_text(json.dumps(res))
    print(f"dumped {len(res)} prompts to {args.dump}")


def compare(a_path: str, b_path: str, tol: float) -> int:
    a, b = json.loads(Path(a_path).read_text()), json.loads(Path(b_path).read_text())
    worst, bad = [], 0
    for k in a:
        assert a[k]["prompt"] == b[k]["prompt"], f"prompt {k} differs"
        x = np.array(a[k]["plp"][1:], dtype=float)
        y = np.array(b[k]["plp"][1:], dtype=float)
        if x.size == 0:
            continue
        d = np.abs(x - y)
        worst.append((float(d.max()), float(d.mean()), k, int(d.argmax()) + 1, len(a[k]["prompt"])))
        if d.max() > tol:
            bad += 1
    means = [w[1] for w in worst]
    print(f"mean of per-prompt mean |d| = {np.mean(means):.4f}")
    worst.sort(reverse=True)
    for w in worst[:8]:
        print(f"prompt {w[2]}: max|d|={w[0]:.4f} mean={w[1]:.5f} at pos {w[3]}/{w[4]}")
    print(f"{len(worst)} prompts, {bad} with max diff > {tol}")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--dump")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--tol", type=float, default=0.6)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batched-tokens", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--blocks", type=int, default=0)
    ap.add_argument("--gpu-util", type=float, default=0.3)
    ap.add_argument("--block-size", type=int, default=0)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--one-by-one", action="store_true")
    ap.add_argument("--mlx-ref", action="store_true", help="dump unpaged mlx_lm logprobs")
    ap.add_argument("--extra", default="{}", help="extra LLM kwargs as JSON")
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare, args.tol)
    (dump_mlx_ref if args.mlx_ref else dump)(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
