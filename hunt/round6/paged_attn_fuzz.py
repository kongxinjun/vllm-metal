# SPDX-License-Identifier: Apache-2.0
"""Round-6 front-end for the round-5 paged-attention differential fuzzer.

New modes, each aimed at a change merged after 7eae0a8:

* ``mixed`` (#1189): mixed prefill/decode batches now always split into a
  concurrent prefill half and decode half, with no decode-work floor. Cases
  favour one short decode row next to a short prefill (the floor's old
  territory), long decode rows (split-KV reduce inside the scope), windows,
  sinks, softcap and NAX on/off. ``--repeat N`` replays every case N times
  and requires bit-identical output: a missing barrier in the concurrent
  scope shows up as run-to-run nondeterminism before it shows up as error.
* ``gqa-window`` (#1401): sliding-window layers on every calibrated GQA
  decode geometry (incl. the new 8/4/256, 8/2/256, 16/8/256, 32/16/128),
  ragged lengths straddling the window, plus mixed batches whose decode
  prefix carries a GQA length plan.
* ``enum`` (#1483): a deterministic grid over every head size in
  ``KERNEL_HEAD_SIZES`` x dtype x block size x scenario (decode, split-KV,
  spec window, prefill, mixed, window, sinks, softcap, TurboQuant for TQ
  heads). Any "Unable to load function" means routing can reach a kernel
  that is not instantiated.

    python hunt/round6/paged_attn_fuzz.py --mode enum
    python hunt/round6/paged_attn_fuzz.py --mode mixed --cases 400 --repeat 3
    python hunt/round6/paged_attn_fuzz.py --mode gqa-window --cases 300
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import random
import sys
import traceback
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("r5fuzz", HERE.parent / "round5" / "paged_attn_fuzz.py")
r5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r5)

from vllm_metal.metal import get_ops  # noqa: E402
from vllm_metal.metal.constants import KERNEL_HEAD_SIZES, TQ_KERNEL_HEAD_SIZES  # noqa: E402

# (q heads, kv heads, head, block): the calibrated GQA decode table after #1401.
GQA_GEOMETRIES = r5.GQA_GEOMETRIES + [(8, 4, 256, 16), (8, 2, 256, 16), (16, 8, 256, 16), (32, 16, 128, 16)]
TQ_QUANTS = ["q8_0", "int8", "uint8", "q5_0", "q4_0", "int4", "uint4", "int2", "uint2"]


def base(head, kvh, qh, block, dtype, decode, prefill, **kw):
    case = {"head": head, "kv_heads": kvh, "q_heads": qh, "block": block, "dtype": dtype,
            "decode": [list(x) for x in decode], "prefill": [list(x) for x in prefill],
            "window": -1, "softcap": 0.0, "sink": None, "nax": True, "interleave": True,
            "seed": 1234}
    case.update(kw)
    return case


def mixed_case(rng: random.Random) -> dict:
    head = rng.choice([64, 80, 96, 112, 128, 128, 192, 256, 256, 512])
    kvh = rng.choice([1, 2, 4, 8])
    ratio = rng.choice([1, 2, 4, 6, 8])
    block = rng.choice([8, 16, 32])
    n_dec = rng.choice([1, 1, 1, 2, 3, 8])
    n_pre = rng.choice([1, 1, 2, 3])
    small = head <= 128
    decode = []
    for _ in range(n_dec):
        shape = rng.random()
        if shape < 0.4:
            kv = rng.randint(1, 64)  # one short decode row: the removed floor
        elif shape < 0.7:
            kv = rng.randint(64, 1500 if small else 600)
        else:
            kv = rng.randint(2000, 16000 if small else 5000)  # split-KV reduce
        decode.append([1, kv])
    prefill = []
    for _ in range(n_pre):
        q = rng.choice([1, 2, 7, 16, 31, 63, 64, 65, 128, 129, 200])
        ctx = rng.choice([0, 0, rng.randint(1, 300), block, 2 * block + 1])
        prefill.append([q, q + ctx])
    return base(head, kvh, kvh * ratio, block, rng.choice(["bf16", "bf16", "f16", "f32"]),
                decode, prefill,
                window=rng.choice([-1, -1, -1, rng.randint(1, 400), 512, 1024]),
                softcap=rng.choice([0.0, 0.0, 0.0, 50.0]),
                sink=rng.choice([None, None, None, 0.5]),
                nax=rng.choice([True, True, False]),
                interleave=rng.random() < 0.7, seed=rng.randrange(1 << 30))


def gqa_window_case(rng: random.Random) -> dict:
    qh, kvh, head, block = rng.choice(GQA_GEOMETRIES)
    window = rng.choice([-1, 512, 1024, 4096, rng.randint(256, 3000)])
    n = rng.choice([4, 8, 16, 24, 40])
    lens = []
    for _ in range(n):
        if window > 0 and rng.random() < 0.5:
            lens.append(max(1, window + rng.choice([-257, -256, -1, 0, 1, 255, 256, 257, 3000])))
        else:
            lens.append(rng.randint(1, 9000))
    mixed = rng.random() < 0.3
    decode = [[1, x] for x in lens]
    prefill = [[q, q + c] for q, c in [(rng.choice([16, 64, 130]), rng.randint(0, 2000))]] if mixed else []
    return base(head, kvh, qh, block, rng.choice(["bf16", "f16"]), decode, prefill,
                window=window, nax=rng.choice([True, False]), interleave=rng.random() < 0.7,
                seed=rng.randrange(1 << 30))


def enum_cases():
    """Every head size x dtype x block x scenario; TQ only where binding admits it."""
    scen = {
        "decode1": dict(decode=[(1, 37)], prefill=[]),
        "decode_batch": dict(decode=[(1, 300), (1, 17), (1, 1029)], prefill=[]),
        "splitkv": dict(decode=[(1, 9000)], prefill=[]),
        "spec_window": dict(decode=[(3, 200), (4, 77)], prefill=[]),
        "prefill": dict(decode=[], prefill=[(65, 65), (17, 300)]),
        "mixed": dict(decode=[(1, 40), (1, 5000)], prefill=[(33, 90)]),
    }
    for head, dtype, block, (name, sc), extra in itertools.product(
        KERNEL_HEAD_SIZES, ["bf16", "f16", "f32"], [8, 16, 32], scen.items(),
        ["plain", "window", "sinks", "softcap"],
    ):
        kw = {"window": 128} if extra == "window" else {}
        if extra == "sinks":
            kw["sink"] = 0.5
        if extra == "softcap":
            kw["softcap"] = 30.0
        yield base(head, 2, 8, block, dtype, sc["decode"], sc["prefill"], tag=f"{name}/{extra}", **kw)
    for head, dtype, block, (name, sc), kq in itertools.product(
        TQ_KERNEL_HEAD_SIZES, ["bf16", "f16"], [8, 16, 32], scen.items(), TQ_QUANTS,
    ):
        yield base(head, 2, 8, block, dtype, sc["decode"], sc["prefill"], tag=f"{name}/tq",
                   tq=kq, tq_vbits=3)
    # GQA decode geometries, including sliding-window layers.
    for (qh, kvh, head, block), window, dtype in itertools.product(
        GQA_GEOMETRIES, [-1, 1024], ["bf16", "f16"]
    ):
        yield base(head, kvh, qh, block, dtype, [(1, 3000 + 97 * i) for i in range(24)], [],
                   window=window, tag="gqa")
        if head in TQ_KERNEL_HEAD_SIZES and window < 0:
            yield base(head, kvh, qh, block, dtype, [(1, 3000 + 97 * i) for i in range(24)], [],
                       tag="gqa/tq", tq="q8_0", tq_vbits=4)


def run(case: dict, poison: str, repeat: int) -> dict:
    res = r5.run_case(case, poison)
    if repeat > 1 and res.get("ok"):
        # Same inputs, same kwargs: outputs must be bit-identical.
        first = _last_output[0]
        for _ in range(repeat - 1):
            r5.run_case(case, poison)
            if not np.array_equal(first, _last_output[0], equal_nan=True):
                res["ok"] = False
                res["nondeterministic"] = True
                break
    return res


_last_output: list = [None]
_orig_primitive = None


def _capture_outputs():
    """Wrap the primitive so ``run`` can compare raw outputs across repeats."""
    global _orig_primitive
    ops = get_ops()
    _orig_primitive = ops.paged_attention_primitive

    class OpsProxy:
        def __getattr__(self, name):
            return getattr(ops, name)

        def paged_attention_primitive(self, *a, **k):
            out = _orig_primitive(*a, **k)
            mx.eval(out)
            _last_output[0] = np.array(out.astype(mx.float32))
            return out

    proxy = OpsProxy()
    r5.get_ops = lambda: proxy


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mixed", "gqa-window", "enum"], default="mixed")
    ap.add_argument("--cases", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--poison", choices=["nan", "big"], default="nan")
    ap.add_argument("--replay")
    ap.add_argument("--out", default="/tmp/r6/paged_fuzz.jsonl")
    ap.add_argument("--no-nax", action="store_true", help="enum with NAX off (tiled prefill routes)")
    args = ap.parse_args()
    _capture_outputs()
    if args.replay:
        cases = [json.loads(args.replay)]
    elif args.mode == "enum":
        cases = list(enum_cases())
        if args.no_nax:
            for c in cases:
                c["nax"] = False
    else:
        gen = mixed_case if args.mode == "mixed" else gqa_window_case
        cases = [gen(random.Random(args.seed * 100003 + i)) for i in range(args.cases)]
    fails, families, load_errors = 0, {}, set()
    with open(args.out, "a") as fh:
        for i, case in enumerate(cases):
            try:
                res = run(case, args.poison, args.repeat)
            except Exception as exc:  # record rejections/crashes, keep going
                msg = f"{type(exc).__name__}: {exc}"
                res = {"ok": False, "error": msg[:400]}
                if "Unable to load" in msg:
                    load_errors.add(msg[:200])
                if args.replay:
                    traceback.print_exc()
            res.update(case=case, poison=args.poison)
            fh.write(json.dumps(res) + "\n")
            fam = res.get("family", "ERR")
            families[fam] = families.get(fam, 0) + 1
            if not res["ok"]:
                fails += 1
                print(f"[{i}] FAIL {json.dumps(res)[:600]}", flush=True)
    print(f"done: {len(cases)} cases, {fails} failures; families={families}")
    for e in sorted(load_errors):
        print("LOAD ERROR:", e)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
