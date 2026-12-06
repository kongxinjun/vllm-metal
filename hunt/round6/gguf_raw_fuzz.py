# SPDX-License-Identifier: Apache-2.0
"""GGUF raw-block kernels after #1406 (SIMD QMV) and #1458 (IQ2_XS / IQ2_XXS).

Extends ``hunt/round4/gguf_raw_fuzz.py``:

* new qtypes IQ2_XS (74-byte) and IQ2_XXS (66-byte) superblocks;
* both qmv implementations: the SIMD fast path (Q2_K/Q3_K/Q6_K, default on)
  and the legacy per-row kernel, forced through ``_use_fast_qmv``;
* output row counts that are not multiples of the SIMD kernel's 4/2-row
  groups, every batch 1..9 around the NR switch (B<=4 vs 5..8) and the
  dequantize+GEMM cut-over (>8), fp16/bf16/fp32 activations;
* MoE ``gather_matmul`` with both x layouts the fast gather kernel accepts
  (x shared per token with top-k indices, and one x per assignment), expert
  ids in random order and repeated, assignments per expert around the 8 (fast)
  / 2 (legacy) cut-over.

Oracle: ``gguf.quants.dequantize`` (independent of vllm-metal) + float64 GEMM.

    MLX_ENABLE_TF32=0 python hunt/round6/gguf_raw_fuzz.py --cases 400
"""

from __future__ import annotations

import argparse
import importlib.util
import random
from pathlib import Path

import gguf
import mlx.core as mx
import numpy as np

_spec = importlib.util.spec_from_file_location(
    "r4gguf", Path(__file__).resolve().parents[1] / "round4" / "gguf_raw_fuzz.py")
r4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r4)

from vllm_metal.gguf.raw_block import GGUFRawBlockTensor  # noqa: E402

Q = gguf.GGMLQuantizationType
r4.LAYOUT.update({Q.IQ2_XS: (74, (0,)), Q.IQ2_XXS: (66, (0,))})
RAW = list(r4.LAYOUT)
TOL = {mx.float32: 5e-5, mx.float16: 2e-2, mx.bfloat16: 2e-2}


def tensor(g, qtype, rows, sb, fast):
    raw = r4.random_blocks(g, qtype, rows, sb)
    oracle = gguf.quants.dequantize(raw, qtype).astype(np.float32)
    if not np.isfinite(oracle).all():
        return None, None
    qt = GGUFRawBlockTensor.from_raw_blocks(raw, (rows, sb * 256), qtype)
    object.__setattr__(qt, "_use_fast_qmv", fast and qt._use_fast_qmv)
    return qt, oracle


def check(out, ref, dt, what):
    out = np.array(out.astype(mx.float32)).astype(np.float64)
    err = np.abs(out - ref).max()
    scale = np.abs(ref).max() + 1e-6
    if not np.isfinite(err) or err > TOL[dt] * scale:
        return f"{what}: rel err {err / scale:.3g}"
    return None


def dense_case(rng: random.Random) -> str | None:
    qtype = rng.choice(RAW)
    rows = rng.choice([1, 2, 3, 4, 5, 6, 7, 9, 13, 33, 130])
    sb = rng.choice([1, 2, 3, 5, 16])
    fast = rng.random() < 0.7
    g = np.random.default_rng(rng.randrange(1 << 30))
    qt, oracle = tensor(g, qtype, rows, sb, fast)
    if qt is None:
        return None
    emb = qt.embedding(mx.array(rng.sample(range(rows), min(rows, 5))), output_dtype=mx.float32)
    mx.eval(emb)
    for batch in (rng.randint(1, 4), rng.randint(5, 8), 9, 40):
        dt = rng.choice([mx.float32, mx.float16, mx.bfloat16])
        x = mx.array(g.standard_normal((batch, sb * 256)).astype(np.float32)).astype(dt)
        ref = np.array(x.astype(mx.float32)).astype(np.float64) @ oracle.astype(np.float64).T
        bad = check(qt.matmul(x), ref, dt,
                    f"{qtype.name} fast={qt._use_fast_qmv} rows={rows} sb={sb} B={batch} {dt}")
        if bad:
            return bad
    return None


def gather_case(rng: random.Random) -> str | None:
    qtype = rng.choice(RAW)
    experts = rng.choice([2, 4, 8, 16])
    rpe = rng.choice([1, 3, 4, 5, 8, 33])
    sb = rng.choice([1, 2, 4])
    fast = rng.random() < 0.7
    g = np.random.default_rng(rng.randrange(1 << 30))
    qt, oracle = tensor(g, qtype, experts * rpe, sb, fast)
    if qt is None:
        return None
    tokens = rng.choice([1, 2, 3, 5, 9])
    k = rng.choice([1, 2, 4, 8])
    dt = rng.choice([mx.float32, mx.float16, mx.bfloat16])
    idx_np = np.array([[rng.randrange(experts) for _ in range(k)] for _ in range(tokens)], np.uint32)
    if rng.random() < 0.5:  # x shared by the token's k experts (switch-MLP layout)
        x_np = g.standard_normal((tokens, 1, 1, sb * 256)).astype(np.float32)
        layout = "shared"
    else:  # one x per assignment
        x_np = g.standard_normal((tokens, k, 1, sb * 256)).astype(np.float32)
        layout = "per-assignment"
    x = mx.array(x_np).astype(dt)
    out = qt.gather_matmul(x, mx.array(idx_np), num_experts=experts)
    w = oracle.reshape(experts, rpe, sb * 256).astype(np.float64)
    xf = np.array(x.astype(mx.float32)).astype(np.float64)
    ref = np.zeros((tokens, k, 1, rpe))
    for t in range(tokens):
        for j in range(k):
            xv = xf[t, 0 if layout == "shared" else j, 0]
            ref[t, j, 0] = w[idx_np[t, j]] @ xv
    return check(out, ref, dt, f"gather {qtype.name} fast={qt._use_fast_qmv} E={experts} rpe={rpe} "
                               f"sb={sb} T={tokens} k={k} {layout} {dt}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    fails = 0
    for i in range(args.cases):
        err = (gather_case if rng.random() < 0.4 else dense_case)(rng)
        if err:
            fails += 1
            print(f"[{i}] FAIL {err}", flush=True)
    print(f"gguf raw-block round6: {args.cases} cases, {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
