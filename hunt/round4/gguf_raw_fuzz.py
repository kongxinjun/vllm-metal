# SPDX-License-Identifier: Apache-2.0
"""GGUF raw-block kernels vs gguf-py on fully random block bytes.

The unit tests build K-quant blocks field by field; here every byte is random
(so grid indices, sign masks and packed scales take arbitrary values) except
the fp16 super-scales, which are set to finite random values. Checks the
dequantize (embedding) path bit-exactly and the qmv / gemm matmul paths
against a float64 dense oracle, over random row counts and superblock widths.

Usage: MLX_ENABLE_TF32=0 python hunt/round4/gguf_raw_fuzz.py --cases 200
(M5 runs float32 GEMMs as TF32 by default, ~8e-4 relative error.)
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import gguf
import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vllm_metal.gguf.mlx_native import GGUFMLXQuantizedTensor  # noqa: E402
from vllm_metal.gguf.raw_block import GGUFRawBlockTensor  # noqa: E402

Q = gguf.GGMLQuantizationType
# (block bytes, offsets of fp16 super-scales)
LAYOUT = {
    Q.Q2_K: (84, (80, 82)),
    Q.Q3_K: (110, (108,)),
    Q.Q6_K: (210, (208,)),
    Q.IQ3_XXS: (98, (0,)),
    Q.IQ2_S: (82, (0,)),
}


# MLX-native affine repack: (block bytes, elements per block, fp16 scale offsets)
AFFINE_LAYOUT = {
    Q.Q8_0: (34, 32, (0,)), Q.Q4_0: (18, 32, (0,)), Q.Q4_1: (20, 32, (0, 2)),
    Q.Q5_0: (22, 32, (0,)), Q.Q5_1: (24, 32, (0, 2)), Q.Q4_K: (144, 256, (0, 2)),
    Q.Q5_K: (176, 256, (0, 2)), Q.IQ4_NL: (18, 32, (0,)), Q.IQ4_XS: (136, 256, (0,)),
    Q.IQ3_S: (110, 256, (0,)),
}


def random_blocks(g: np.random.Generator, qtype, rows: int, superblocks: int) -> np.ndarray:
    nbytes, scale_offs = LAYOUT[qtype] if qtype in LAYOUT else (
        AFFINE_LAYOUT[qtype][0], AFFINE_LAYOUT[qtype][2])
    raw = g.integers(0, 256, size=(rows, superblocks, nbytes), dtype=np.uint8)
    for off in scale_offs:
        d = (g.standard_normal((rows, superblocks)) * 0.02).astype(np.float16)
        raw[..., off : off + 2] = d.view(np.uint8).reshape(rows, superblocks, 2)
    return raw.reshape(rows, superblocks * nbytes)


def one(rng: random.Random) -> str | None:
    qtype = rng.choice([*LAYOUT, *AFFINE_LAYOUT])
    rows = rng.choice([1, 2, 3, 7, 16, 33])
    sb = rng.choice([1, 2, 3, 5, 16, 17])
    g = np.random.default_rng(rng.randrange(1 << 30))
    per = 256 if qtype in LAYOUT else AFFINE_LAYOUT[qtype][1]
    width = sb * 256  # keep widths multiple of every block size
    raw = random_blocks(g, qtype, rows, width // per)
    oracle = gguf.quants.dequantize(raw, qtype).astype(np.float32)
    if not np.isfinite(oracle).all():
        return None
    cls = GGUFRawBlockTensor if qtype in LAYOUT else GGUFMLXQuantizedTensor
    qt = cls.from_raw_blocks(raw, (rows, width), qtype)
    if qtype in LAYOUT:
        emb = qt.embedding(mx.arange(rows), output_dtype=mx.float32)
    else:
        # The affine repack is exact; fp16 scales only round on fp16 outputs.
        emb = mx.dequantize(qt.qweight, qt.scales.astype(mx.float32), qt.biases.astype(mx.float32),
                            group_size=qt.group_size, bits=qt.bits)
    mx.eval(emb)
    if not np.array_equal(np.array(emb), oracle):
        d = np.argwhere(np.array(emb) != oracle)
        return f"{qtype.name} rows={rows} sb={sb}: dequant mismatch at {d[:3].tolist()} ({len(d)} elems)"
    for batch in (1, 3, 9, 40):
        for dt in (mx.float32, mx.bfloat16):
            x = mx.array(g.standard_normal((batch, sb * 256)).astype(np.float32)).astype(dt)
            out = qt.matmul(x)
            mx.eval(out)
            ref = np.array(x.astype(mx.float32)).astype(np.float64) @ oracle.astype(np.float64).T
            err = np.abs(np.array(out.astype(mx.float32)) - ref).max()
            scale = np.abs(ref).max() + 1e-6
            tol = (5e-5 if qtype in LAYOUT else 1e-3) if dt == mx.float32 else 2e-2
            if not np.isfinite(err) or err > tol * scale:
                return f"{qtype.name} rows={rows} sb={sb} batch={batch} {dt}: matmul rel err {err / scale:.3g}"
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
    print(f"gguf raw-block: {args.cases} cases, {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
