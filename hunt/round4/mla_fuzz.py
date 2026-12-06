# SPDX-License-Identifier: Apache-2.0
"""Single-pass MLA decode kernel vs the dense absorbed-MLA oracle.

Random decode batches: per-row context 1..6000, heads 1..128, heads_per_tg
1/2, block 16/32, shuffled block tables, NaN in every unwritten latent slot.

Usage: python hunt/round4/mla_fuzz.py --cases 200
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vllm_metal.metal import metal_mla_paged_attention  # noqa: E402

RANK, ROPE = 512, 64


def one(rng: random.Random) -> str | None:
    dt = rng.choice([mx.float16, mx.bfloat16])
    heads = rng.choice([1, 2, 3, 8, 16, 32, 128])
    g = rng.choice([1, 2]) if heads % 2 == 0 else 1
    block = rng.choice([16, 32])
    n = rng.randint(1, 8)
    lens = [rng.choice([1, block - 1, block, block + 1, rng.randint(1, 6000)]) for _ in range(n)]
    counts = [-(-x // block) for x in lens]
    total = sum(counts) + 2
    order = np.random.default_rng(rng.randrange(1 << 30)).permutation(total)
    tables, off = [], 0
    for c in counts:
        tables.append(order[off : off + c].tolist())
        off += c
    width = max(counts)
    table_np = np.array([t + [0] * (width - len(t)) for t in tables], np.int32)
    gen = np.random.default_rng(rng.randrange(1 << 30))
    cache = gen.standard_normal((total, block, RANK + ROPE)).astype(np.float32)
    valid = np.zeros((total, block), bool)
    for t, x in zip(tables, lens):
        f = np.zeros(len(t) * block, bool)
        f[:x] = True
        valid[t] = f.reshape(len(t), block)
    poisoned = cache.copy()
    poisoned[~valid] = np.nan
    qn = gen.standard_normal((n, heads, RANK)).astype(np.float32)
    qp = gen.standard_normal((n, heads, ROPE)).astype(np.float32)
    scale = rng.choice([0.04, 0.0625, 0.125])
    out = metal_mla_paged_attention(
        q_nope=mx.array(qn).astype(dt), q_pe=mx.array(qp).astype(dt),
        latent_cache=mx.array(poisoned).astype(dt), block_tables=mx.array(table_np),
        context_lens=mx.array(lens, dtype=mx.uint32),
        cu_seqlens_q=mx.array(list(range(n + 1)), dtype=mx.int32), scale=scale, heads_per_tg=g)
    o = np.array(out.astype(mx.float32))
    # Oracle on dtype-rounded inputs.
    rd = lambda a: np.array(mx.array(a).astype(dt).astype(mx.float32)).astype(np.float64)  # noqa: E731
    qn, qp, cache = rd(qn), rd(qp), rd(cache)
    ref = []
    for i, (t, x) in enumerate(zip(tables, lens)):
        lat = cache[t].reshape(-1, RANK + ROPE)[:x]
        s = scale * (qn[i] @ lat[:, :RANK].T + qp[i] @ lat[:, RANK:].T)
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        ref.append(p @ lat[:, :RANK])
    ref = np.stack(ref)
    tol = 2e-2 if dt == mx.bfloat16 else 3e-3
    err = np.abs(o - ref)
    rel = np.linalg.norm(np.nan_to_num(o - ref, nan=1e9)) / np.linalg.norm(ref)
    if not np.isfinite(o).all() or rel > tol:
        return f"dt={dt} heads={heads} G={g} block={block} lens={lens} rel_l2={rel:.3g} nonfinite={int((~np.isfinite(o)).sum())} max={np.nanmax(err):.3g}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    fails = 0
    for i in range(args.cases):
        err = one(rng)
        if err:
            fails += 1
            print(f"[{i}] FAIL {err}", flush=True)
    print(f"mla decode: {args.cases} cases, {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
