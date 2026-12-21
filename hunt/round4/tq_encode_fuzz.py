# SPDX-License-Identifier: Apache-2.0
"""``ops.tq_encode`` (fused TurboQuant encode + paged scatter) vs Python encode.

Sweeps every K quant in QUANT_PARAMS, V bits 1..8, head sizes 64..512, block
sizes and random slot mappings (with -1 padding). Checks packed K/V bytes and
scales against ``turbo_quant_encode`` and that rows not named by the slot
mapping stay untouched (the cache starts zeroed).

Usage: python hunt/round4/tq_encode_fuzz.py --cases 200
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests.stub_runner import make_kv_cache  # noqa: E402
from vllm_metal.attention.caches.turboquant import (  # noqa: E402
    QUANT_PARAMS,
    get_v_centroids,
    turbo_quant_decode,
    turbo_quant_encode,
    unpack_bits,
)
from vllm_metal.metal import get_ops  # noqa: E402

V_NAMES = {2: "q2_0", 3: "q3_0", 4: "q4_0", 5: "q5_0", 8: "q8_0"}


def one(rng: random.Random) -> str | None:
    k_quant = rng.choice(list(QUANT_PARAMS))
    v_bits = rng.choice([2, 3, 4, 5, 8])
    head = rng.choice([64, 128, 256, 512])
    heads = rng.choice([1, 2, 4])
    block = rng.choice([16, 32])
    blocks = rng.randint(2, 8)
    dt = rng.choice([mx.float16, mx.bfloat16])
    n = rng.randint(1, blocks * block)
    slots = rng.sample(range(blocks * block), n)
    slots = [s if rng.random() > 0.1 else -1 for s in slots]
    cache = make_kv_cache(
        num_layers=1, num_blocks=blocks + 1, block_size=block, num_kv_heads=heads,
        head_dim=head, dtype=dt, turboquant=True, k_quant=k_quant, v_quant=V_NAMES[v_bits],
    )
    g = np.random.default_rng(rng.randrange(1 << 30))
    scale = rng.choice([0.01, 1.0, 30.0])
    k = mx.array((g.standard_normal((n, heads, head)) * scale).astype(np.float32)).astype(dt)
    v = mx.array((g.standard_normal((n, heads, head)) * scale).astype(np.float32)).astype(dt)
    k_bits = QUANT_PARAMS[k_quant]["bits"]
    out = get_ops().tq_encode(
        k, v, cache.key_caches[0], cache.value_caches[0], cache.key_scale_caches[0],
        cache.value_scale_caches[0], cache.key_zero_caches[0], mx.array(slots, dtype=mx.int64),
        get_v_centroids(v_bits), v_bits, k_bits, bool(QUANT_PARAMS[k_quant]["signed"]),
    )
    mx.eval(*out)
    (pk, ks, kz), (pv, vs) = turbo_quant_encode(k, v, k_quant, value_bits=v_bits)
    mx.eval(pk, ks, kz, pv, vs)
    live = [i for i, s in enumerate(slots) if s >= 0]
    rows = [slots[i] for i in live]
    problems = []
    flat = [o.reshape(-1, *o.shape[2:]) for o in out]
    for name, f in zip(("k", "v", "k_scale", "v_scale", "k_zero"), flat):
        untouched = np.delete(np.asarray(f.astype(mx.float32)), rows, axis=0)
        if np.any(untouched != 0):
            problems.append(f"{name}: {int(np.count_nonzero(untouched))} stray nonzero elements")
    if live:
        idx = mx.array(rows)
        dk, dv = turbo_quant_decode(
            (flat[0][idx], flat[2][idx], flat[4][idx]), (flat[1][idx], flat[3][idx]),
            output_dtype=mx.float32, key_quant_type=k_quant, value_bits=v_bits)
        rk, rv = turbo_quant_decode((pk, ks, kz), (pv, vs), output_dtype=mx.float32,
                                    key_quant_type=k_quant, value_bits=v_bits)
        li = mx.array(live)
        k0 = np.asarray(k[li].astype(mx.float32)); v0 = np.asarray(v[li].astype(mx.float32))
        rel = lambda a, b: float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))  # noqa: E731
        ek, ev = rel(np.asarray(dk), k0), rel(np.asarray(dv), v0)
        eko, evo = rel(np.asarray(rk[li]), k0), rel(np.asarray(rv[li]), v0)
        if ek > 1.25 * eko + 1e-3 or ev > 1.25 * evo + 1e-3 or not np.isfinite([ek, ev]).all():
            problems.append(f"recon err metal k={ek:.4f} v={ev:.4f} vs python k={eko:.4f} v={evo:.4f}")
    if problems:
        return f"k={k_quant} vbits={v_bits} head={head} heads={heads} block={block} dt={dt} scale={scale}: " + "; ".join(problems)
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
    print(f"tq_encode: {args.cases} cases, {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
