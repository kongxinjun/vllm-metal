# SPDX-License-Identifier: Apache-2.0
"""Differential fuzzer for ``gdn_linear_attention`` (gated delta recurrence).

Reference (float64 numpy), per request and value head, state S [Dv, Dk]:
    S *= g_t ; delta = (v_t - S k_t) * beta_t ; S += delta k_t^T ; y_t = S q_t
Ragged ``cu_seqlens`` (including empty requests), shuffled pool slots, PAD
rows (slot -1) and untouched pool slots holding a sentinel are all checked.

Usage: python hunt/round4/gdn_fuzz.py --cases 300
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vllm_metal.metal import get_ops  # noqa: E402

DT = {"f32": mx.float32, "bf16": mx.bfloat16, "f16": mx.float16}
TOL = {"f32": 2e-3, "bf16": 6e-2, "f16": 2e-2}
SENTINEL = 777.0


def one(rng: random.Random, ops) -> str | None:
    name = rng.choice(list(DT))
    dt = DT[name]
    hk = rng.choice([1, 2, 4])
    hv = hk * rng.choice([1, 2, 3])
    dk = rng.choice([32, 64, 128, 256])
    dv = rng.choice([32, 64, 128, 96])
    nreq = rng.randint(1, 6)
    lens = [rng.choice([0, 1, 1, 2, 7, 33, 100]) for _ in range(nreq)]
    if sum(lens) == 0:
        lens[0] = 1
    pool_slots = nreq + 3
    slots = rng.sample(range(pool_slots), nreq)
    for i in range(nreq):
        if rng.random() < 0.1:
            slots[i] = -1
    T = sum(lens)
    g64 = np.random.default_rng(rng.randrange(1 << 30))
    q = g64.standard_normal((T, hk, dk)) / np.sqrt(dk)
    k = g64.standard_normal((T, hk, dk))
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = g64.standard_normal((T, hv, dv))
    g = np.exp(-np.abs(g64.standard_normal((T, hv))) * 0.3)
    beta = 1 / (1 + np.exp(-g64.standard_normal((T, hv))))
    pool = g64.standard_normal((pool_slots, hv, dv, dk)) * 0.1
    touched = {s for s, n in zip(slots, lens) if s >= 0}
    for s in range(pool_slots):
        if s not in touched:
            pool[s] = SENTINEL
    cast = lambda a: mx.array(a.astype(np.float32)).astype(dt)  # noqa: E731
    qm, km, vm, gm, bm, pm = map(cast, (q, k, v, g, beta, pool))
    # Round inputs through the kernel dtype so the oracle sees the same values.
    q, k, v, g, beta, pool = (np.array(a.astype(mx.float32)).astype(np.float64) for a in (qm, km, vm, gm, bm, pm))
    cu = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    y, new_pool = ops.gdn_linear_attention(
        qm, km, vm, gm, bm, pm, mx.array(cu), mx.array(slots, dtype=mx.int32), hk, hv, dk, dv
    )
    mx.eval(y, new_pool)
    y = np.array(y.astype(mx.float32))
    new_pool = np.array(new_pool.astype(mx.float32))
    exp_pool = pool.copy()
    exp_y = np.full((T, hv, dv), np.nan)
    for r in range(nreq):
        s = slots[r]
        if s < 0:
            continue
        for h in range(hv):
            S = pool[s, h].copy()
            kh = h // (hv // hk)
            for t in range(cu[r], cu[r + 1]):
                S *= g[t, h]
                delta = (v[t, h] - S @ k[t, kh]) * beta[t, h]
                S += np.outer(delta, k[t, kh])
                exp_y[t, h] = S @ q[t, kh]
            exp_pool[s, h] = S
    tol = TOL[name]
    live = ~np.isnan(exp_y)
    yerr = np.abs(y[live] - exp_y[live]).max(initial=0)
    perr = np.abs(new_pool - exp_pool).max()
    scale = max(1.0, np.abs(exp_pool).max())
    if not np.isfinite(y[live]).all() or yerr > tol * max(1, np.abs(exp_y[live]).max(initial=1)) or perr > tol * scale:
        return f"{name} hk={hk} hv={hv} dk={dk} dv={dv} lens={lens} slots={slots} yerr={yerr:.3g} perr={perr:.3g}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ops = get_ops()
    rng = random.Random(args.seed)
    fails = 0
    for i in range(args.cases):
        err = one(rng, ops)
        if err:
            fails += 1
            print(f"[{i}] FAIL {err}", flush=True)
    print(f"gdn_linear_attention: {args.cases} cases, {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
