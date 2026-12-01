# SPDX-License-Identifier: Apache-2.0
"""Differential fuzzer: ``paged_attention_primitive`` vs an FP32 CPU oracle.

Every unwritten KV slot (unreferenced blocks and the tail of each partially
filled block) is poisoned, mirroring the production pool, which is allocated
with ``torch.empty`` and relies on the kernels masking past ``seq_len``.

Usage:
    python hunt/round4/paged_attn_fuzz.py --cases 300 --seed 0 [--poison nan|big]
    python hunt/round4/paged_attn_fuzz.py --replay '<json case>'
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import traceback
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests.gqa_test_utils import _grouped_paged_reference  # noqa: E402
from vllm_metal.metal import get_ops, paged_attention_capabilities  # noqa: E402
from vllm_metal.attention.nax_split import nax_split_kwargs, nax_tile_work  # noqa: E402

DTYPES = {"bf16": mx.bfloat16, "f16": mx.float16, "f32": mx.float32}
TOL = {"bf16": (3e-2, 2e-2, 2e-2), "f16": (1.5e-2, 2e-2, 6e-3), "f32": (2e-3, 2e-3, 1e-3)}


HEADS = [[64, 64, 96, 128, 128, 256, 512, 80]]


def reference(*, query, key_cache, value_cache, query_lens, kv_lens, block_tables,
              scale, sliding_window, soft_cap, sink):
    """FP32 CPU oracle; learned sinks join the softmax denominator only."""
    if sink is None:
        return _grouped_paged_reference(
            query=query, key_cache=key_cache, value_cache=value_cache,
            query_lens=query_lens, kv_lens=kv_lens, block_tables=block_tables,
            scale=scale, sliding_window=sliding_window, soft_cap=soft_cap)
    _, block, kvh, head = key_cache.shape
    qh = query.shape[1]
    g = qh // kvh
    q = np.array(query.astype(mx.float32))
    kc = np.array(key_cache.astype(mx.float32))
    vc = np.array(value_cache.astype(mx.float32))
    outs, off = [], 0
    for i, (ql, kl) in enumerate(zip(query_lens, kv_lens)):
        pages = block_tables[i, : -(-kl // block)]
        k = kc[pages].reshape(-1, kvh, head)[:kl]
        v = vc[pages].reshape(-1, kvh, head)[:kl]
        qq = q[off : off + ql].reshape(ql, kvh, g, head)
        s = np.einsum("qkgd,nkd->qkgn", qq * scale, k)
        if soft_cap > 0:
            s = soft_cap * np.tanh(s / soft_cap)
        qpos = (kl - ql + np.arange(ql))[:, None]
        kpos = np.arange(kl)[None, :]
        allowed = kpos <= qpos
        if sliding_window is not None:
            allowed &= kpos > qpos - sliding_window
        s = np.where(allowed[:, None, None, :], s, -np.inf)
        m = np.maximum(s.max(-1, keepdims=True), sink)
        e = np.exp(s - m)
        den = e.sum(-1, keepdims=True) + np.exp(sink - m)
        o = np.einsum("qkgn,nkd->qkgd", e / den, v)
        outs.append(o.reshape(ql, qh, head))
        off += ql
    return mx.array(np.concatenate(outs, 0))


GQA_GEOMETRIES = [(32, 8, 128, 16), (24, 8, 128, 16), (24, 4, 256, 16), (24, 4, 256, 32),
                  (16, 2, 128, 16), (16, 2, 256, 16), (16, 2, 256, 32)]


def gqa_case(rng: random.Random) -> dict:
    """Decode-only batches on the GQA-shared producer geometries."""
    qh, kvh, head, block = rng.choice(GQA_GEOMETRIES)
    n = rng.choice([1, 2, 3, 5, 8, 16])
    lens = []
    for _ in range(n):
        if rng.random() < 0.5:
            lens.append(max(1, rng.choice([256, 512, 1024, 4096, 8192]) + rng.choice([-1, 0, 1, 17])))
        else:
            lens.append(rng.randint(1, 12000))
    return {
        "head": head, "kv_heads": kvh, "q_heads": qh, "block": block,
        "dtype": rng.choice(["bf16", "f16"]), "decode": [[1, x] for x in lens],
        "prefill": [], "window": -1, "softcap": 0.0, "sink": None,
        "nax": True, "interleave": rng.random() < 0.7, "seed": rng.randrange(1 << 30),
    }


def gqa6_case(rng: random.Random) -> dict:
    """Single bf16 prefill on the M5 grouped NAX shader (heads/kv == 6, hs256)."""
    kvh = rng.choice([1, 2, 4, 8])
    q = rng.choice([2, 15, 16, 17, 63, 64, 65, 200, 511, 512, 513, 1024, 1500, 2048])
    ctx = rng.choice([0, 0, 1, 15, 16, 100, 1000, 3000])
    return {
        "head": 256, "kv_heads": kvh, "q_heads": 6 * kvh, "block": 16, "dtype": "bf16",
        "decode": [], "prefill": [[q, q + ctx]], "window": -1, "softcap": 0.0,
        "sink": None, "nax": True, "interleave": rng.random() < 0.7,
        "seed": rng.randrange(1 << 30),
    }


def random_case(rng: random.Random, mode: str = "mixed") -> dict:
    if mode == "gqa6":
        return gqa6_case(rng)
    if mode == "tq":
        case = gqa_case(rng) if rng.random() < 0.3 else _random_case(rng)
        if case["head"] not in (64, 128, 256, 512) or case["dtype"] == "f32":
            case["head"], case["dtype"] = 128, "bf16"
        case["sink"] = None
        case["tq"] = rng.choice(["q8_0", "int8", "uint8", "q5_0", "q4_0", "int4", "uint4", "int2", "uint2"])
        case["tq_vbits"] = rng.choice([2, 3, 4, 5, 8])
        return case
    if rng.random() < 0.25:
        return gqa_case(rng)
    return _random_case(rng)


def _random_case(rng: random.Random) -> dict:
    head = rng.choice(HEADS[0])
    kv_heads = rng.choice([1, 2, 4, 8])
    ratio = rng.choice([1, 2, 4, 5, 8])
    block = rng.choice([8, 16, 32])
    n_dec = rng.choice([0, 0, 1, 2, 3, 6])
    n_pre = rng.choice([0, 1, 1, 2, 3])
    if n_dec + n_pre == 0:
        n_pre = 1
    big = head <= 128

    def kv_len():
        edge = rng.random() < 0.5
        if edge:
            base = rng.choice([1, 2, 3]) * block * rng.choice([1, 2, 8, 16])
            return max(1, base + rng.choice([-1, 0, 1]))
        return rng.randint(1, 1200 if big else 400)

    spec = rng.random() < 0.25
    long_ctx = rng.random() < 0.2
    decode = []
    for _ in range(n_dec):
        q = rng.randint(2, 6) if spec else 1
        kv = rng.randint(2000, 20000 if big else 6000) if long_ctx else kv_len()
        decode.append([q, max(kv, q)])
    prefill = []
    for _ in range(n_pre):
        q = rng.choice([1, 2, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 128, 129, 257])
        q = min(q, 300 if big else 140)
        ctx = rng.choice([0, 0, rng.randint(0, 300), block, block - 1, 2 * block + 1])
        prefill.append((q, q + ctx))
    return {
        "head": head,
        "kv_heads": kv_heads,
        "q_heads": kv_heads * ratio,
        "block": block,
        "dtype": rng.choice(["bf16", "bf16", "f16", "f32"]),
        "decode": decode,
        "prefill": prefill,
        "window": rng.choice([-1, -1, -1, rng.randint(1, 300), block, 128, 512]),
        "softcap": rng.choice([0.0, 0.0, 0.0, 30.0]),
        "sink": rng.choice([None, None, None, -1.0, 2.0]),
        "nax": rng.choice([True, False]),
        "interleave": rng.random() < 0.7,
        "seed": rng.randrange(1 << 30),
    }


def run_case(case: dict, poison: str) -> dict:
    ops = get_ops()
    caps = paged_attention_capabilities(ops)
    ops.set_nax_enabled(case["nax"])
    ops._set_paged_dispatch_diagnostics(True)
    mx.random.seed(case["seed"])
    rng = np.random.default_rng(case["seed"])
    dtype = DTYPES[case["dtype"]]
    head, kvh, qh, block = case["head"], case["kv_heads"], case["q_heads"], case["block"]
    q_lens = [q for q, _ in case["decode"]] + [q for q, _ in case["prefill"]]
    kv_lens = [kv for _, kv in case["decode"]] + [kv for _, kv in case["prefill"]]
    n_blocks = [-(-n // block) for n in kv_lens]
    total = sum(n_blocks) + 3  # spare blocks never referenced
    order = rng.permutation(total) if case["interleave"] else np.arange(total)
    tables, off = [], 0
    for c in n_blocks:
        tables.append([int(x) for x in order[off : off + c]])
        off += c
    width = max(n_blocks)
    table_np = np.array([t + [0] * (width - len(t)) for t in tables], np.int32)

    shape = (total, block, kvh, head)
    k = np.random.default_rng(case["seed"] + 1).standard_normal(shape).astype(np.float32)
    v = np.random.default_rng(case["seed"] + 2).standard_normal(shape).astype(np.float32)
    valid = np.zeros((total, block), bool)
    for t, n in zip(tables, kv_lens):
        flat = np.zeros(len(t) * block, bool)
        flat[:n] = True
        valid[t] = flat.reshape(len(t), block)
    fill_k, fill_v = (np.nan, np.nan) if poison == "nan" else (60.0, 1e4)
    k_p, v_p = k.copy(), v.copy()
    k_p[~valid] = fill_k
    v_p[~valid] = fill_v
    key_cache = mx.array(k_p).astype(dtype)
    value_cache = mx.array(v_p).astype(dtype)
    key_ref = mx.array(k).astype(dtype)
    value_ref = mx.array(v).astype(dtype)
    tq_kwargs = {}
    if case.get("tq"):
        from vllm_metal.attention.caches.turboquant import (
            get_v_centroids, turbo_quant_decode, turbo_quant_encode)

        kq, vb = case["tq"], case.get("tq_vbits", 3)
        (kc, ks, kz), (vc, vs) = turbo_quant_encode(key_ref, value_ref, kq, value_bits=vb)
        key_ref, value_ref = turbo_quant_decode(
            (kc, ks, kz), (vc, vs), output_dtype=dtype, key_quant_type=kq, value_bits=vb)
        bad = np.nan if poison == "nan" else 1e4

        def poisoned(a):
            x = np.array(a.astype(mx.float32))
            x[~valid] = bad
            return mx.array(x).astype(a.dtype)

        key_cache, value_cache = kc, vc
        tq_kwargs = dict(
            key_scale_cache=poisoned(ks), value_scale_cache=poisoned(vs), key_zero_cache=kz,
            v_centroids=get_v_centroids(vb), use_turboquant=True, quant_type=kq, v_bits=vb)
    query = mx.random.normal((sum(q_lens), qh, head)).astype(dtype)
    cu = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
    n_dec = len(case["decode"])
    n_dec_tok = sum(q for q, _ in case["decode"])
    window_q = 1 if case["prefill"] or not n_dec else max(q for q, _ in case["decode"])
    if window_q > 1 and head > 256:
        window_q = 1  # production keeps the expanded layout for wide heads
    ordinary = n_dec == n_dec_tok and window_q == 1
    kwargs = {"window_seqlen_q": window_q, **tq_kwargs}
    if case.get("sink") is not None:
        kwargs["sinks"] = mx.full((qh,), case["sink"], dtype=mx.float32)
    if caps["decode_routing_metadata"]:
        kwargs.update(
            num_decode_requests=n_dec,
            num_decode_tokens=n_dec_tok,
            max_decode_context_len=max(kv for _, kv in case["decode"]) if n_dec else 0,
        )
    if not ordinary:
        pass
    elif caps["gqa_length_plan"] and n_dec > 1 and n_dec == len(kv_lens):
        kwargs["gqa_length_plan"] = ops.gqa_decode_length_plan(kv_lens)
    elif caps["gqa_mixed_decode_plan"] and 0 < n_dec < len(kv_lens):
        kwargs["gqa_length_plan"] = ops.gqa_decode_length_plan(kv_lens[:n_dec])
    if len(q_lens) > n_dec and caps["nax_split_hint"]:
        work = nax_tile_work(cu.tolist(), kv_lens, case["window"])
        pwork = None
        if caps["nax_prefill_split_hint"] and 0 < n_dec < len(kv_lens):
            pwork = nax_tile_work(
                (cu[n_dec:] - cu[n_dec]).tolist(), kv_lens[n_dec:], case["window"]
            )
        kwargs.update(nax_split_kwargs(caps, work, head, prefill_work=pwork))
    scale = case.get("scale", head**-0.5)  # Gemma 4 uses 1.0 (q/k norms)
    out = ops.paged_attention_primitive(
        query,
        key_cache,
        value_cache,
        kvh,
        scale,
        case["softcap"],
        mx.array(table_np),
        mx.array(kv_lens, dtype=mx.int32),
        mx.array(cu),
        block,
        max(kv_lens),
        case["window"],
        **kwargs,
    )
    mx.eval(out)
    family = ops.last_paged_dispatch() if hasattr(ops, "last_paged_dispatch") else "?"
    ref = reference(
        query=query,
        key_cache=key_ref,
        value_cache=value_ref,
        query_lens=q_lens,
        kv_lens=kv_lens,
        block_tables=table_np,
        scale=scale,
        sliding_window=None if case["window"] < 0 else case["window"],
        soft_cap=case["softcap"],
        sink=case.get("sink"),
    )
    o = np.array(out.astype(mx.float32))
    r = np.array(ref.astype(mx.float32))
    atol, rtol, l2tol = TOL[case["dtype"]]
    nonfinite = int((~np.isfinite(o)).sum())
    err = np.abs(o - r)
    bad = err > atol + rtol * np.abs(r)
    rel_l2 = float(np.linalg.norm(np.nan_to_num(o - r, nan=1e9)) / max(np.linalg.norm(r), 1e-10))
    rows_bad = sorted(set(np.nonzero(bad.any(axis=(1, 2)))[0].tolist()))
    ok = nonfinite == 0 and not bad.any() and rel_l2 < l2tol
    return {
        "ok": ok,
        "family": family,
        "nonfinite": nonfinite,
        "max_err": float(np.nan_to_num(err, nan=np.inf).max()),
        "rel_l2": rel_l2,
        "bad_rows": rows_bad[:20],
        "n_bad_rows": len(rows_bad),
        "cu": cu.tolist(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=200)
    ap.add_argument("--heads", default="64,64,96,128,128,256,512,80")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poison", choices=["nan", "big"], default="nan")
    ap.add_argument("--replay")
    ap.add_argument("--mode", choices=["mixed", "gqa6", "tq"], default="mixed")
    ap.add_argument("--out", default="/tmp/r5/paged_fuzz.jsonl")
    args = ap.parse_args()
    HEADS[0] = [int(h) for h in args.heads.split(",")]
    cases = (
        [json.loads(args.replay)]
        if args.replay
        else [random_case(random.Random(args.seed * 100003 + i), args.mode) for i in range(args.cases)]
    )
    fails = 0
    with open(args.out, "a") as fh:
        for i, case in enumerate(cases):
            try:
                res = run_case(case, args.poison)
            except Exception as exc:  # record rejections/crashes, keep fuzzing
                res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
                if args.replay:
                    traceback.print_exc()
            res.update(case=case, poison=args.poison)
            fh.write(json.dumps(res) + "\n")
            if not res["ok"]:
                fails += 1
                print(f"[{i}] FAIL {json.dumps(res)}", flush=True)
            elif args.replay:
                print(json.dumps(res))
    print(f"done: {len(cases)} cases, {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
