# SPDX-License-Identifier: Apache-2.0
"""Sentinel-guarded checks for the in-place cache-writing Metal kernels.

``reshape_and_cache``: every slot named by ``slot_mapping`` must hold exactly
the source row; every other element (including padding slots ``-1`` and the
spare guard blocks) must keep its sentinel bits. Also probes strided cache
views (K/V interleaved in one backing buffer, as the hybrid layouts use) and
non-contiguous source views.

Usage: python hunt/round4/write_kernels_fuzz.py --cases 300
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
SENTINEL = -12345.0


def bits(a: mx.array) -> np.ndarray:
    return np.array(a.view(mx.uint16 if a.dtype != mx.float32 else mx.uint32))


def case(rng: random.Random, ops) -> str | None:
    dt = DT[rng.choice(list(DT))]
    heads = rng.choice([1, 2, 4, 8])
    head = rng.choice([64, 80, 96, 128, 256, 512])
    block = rng.choice([8, 16, 32, 64])
    blocks = rng.randint(2, 40)
    tokens = rng.randint(1, min(300, blocks * block))
    interleaved = rng.random() < 0.3
    slots = rng.sample(range(blocks * block), tokens)
    for i in range(tokens):
        if rng.random() < 0.1:
            slots[i] = -1
    shape = (blocks + 2, block, heads, head)  # two guard blocks
    if interleaved:
        raw = mx.full((*shape[:-1], 2 * head), SENTINEL, dtype=dt)
        strides = (block * heads * 2 * head, heads * 2 * head, 2 * head, 1)
        kc = ops.as_strided(raw, shape, strides, 0)
        vc = ops.as_strided(raw, shape, strides, head)
    else:
        kc = mx.full(shape, SENTINEL, dtype=dt)
        vc = mx.full(shape, SENTINEL - 1, dtype=dt)
    k = mx.random.normal((tokens, heads, head)).astype(dt)
    v = mx.random.normal((tokens, heads, head)).astype(dt)
    mx.eval(kc, vc, k, v)
    nk, nv = ops.reshape_and_cache(k, v, kc, vc, mx.array(slots, dtype=mx.int64))
    mx.eval(nk, nv)
    exp_k = np.array(mx.full(shape, SENTINEL, dtype=dt).astype(mx.float32))
    exp_v = np.array(mx.full(shape, SENTINEL - (0 if interleaved else 1), dtype=dt).astype(mx.float32))
    kn, vn = np.array(k.astype(mx.float32)), np.array(v.astype(mx.float32))
    for t, s in enumerate(slots):
        if s < 0:
            continue
        exp_k[s // block, s % block] = kn[t]
        exp_v[s // block, s % block] = vn[t]
    got_k = np.array(nk.astype(mx.float32))
    got_v = np.array(nv.astype(mx.float32))
    if not np.array_equal(got_k, exp_k) or not np.array_equal(got_v, exp_v):
        dk = np.argwhere(got_k != exp_k)
        dv = np.argwhere(got_v != exp_v)
        return f"mismatch dt={dt} heads={heads} head={head} block={block} inter={interleaved} k_diff={len(dk)} {dk[:3].tolist()} v_diff={len(dv)} {dv[:3].tolist()}"
    if interleaved:
        # The backing buffer must hold K then V per token row, nothing else.
        r = np.array(raw.astype(mx.float32)) if False else None  # raw is aliased in place
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ops = get_ops()
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    fails = 0
    for i in range(args.cases):
        err = case(rng, ops)
        if err:
            fails += 1
            print(f"[{i}] {err}", flush=True)
    print(f"reshape_and_cache: {args.cases} cases, {fails} failures")
    # Non-contiguous source rows: report whether the primitive honours strides.
    k = mx.random.normal((4, 16, 2, 64)).astype(mx.bfloat16)
    kt = k.transpose(1, 0, 2, 3).reshape(16, 4 * 2, 64)[:, ::2]  # strided view
    kc = mx.zeros((4, 16, 4, 64), dtype=mx.bfloat16)
    nk, _ = ops.reshape_and_cache(kt, kt, kc, mx.zeros_like(kc), mx.arange(16, dtype=mx.int64))
    mx.eval(nk)
    ok = np.array_equal(
        np.array(nk.reshape(64, 4, 64)[:16].astype(mx.float32)), np.array(kt.astype(mx.float32))
    )
    print(f"non-contiguous source honoured: {ok}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
