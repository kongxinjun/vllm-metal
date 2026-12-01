# SPDX-License-Identifier: Apache-2.0
"""Simulated TurboQuant oracle: mlx_lm prompt logprobs with K/V passed through
vllm-metal's own Python TurboQuant encode -> decode before attention.

Reads the prompts of a prompt_logprobs_metamorphic.py dump and writes a dump in
the same format, so it can be compared with the served TurboQuant result:

  python hunt/round5/tq_oracle.py --prompts /tmp/r5/plp_bf16_full.json \
      --k q8_0 --v 8 --dump /tmp/r5/sim_q8_q8.json
  python hunt/round5/prompt_logprobs_metamorphic.py --compare A.json B.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--k", default="q8_0", help="k_quant, or 'none'")
    ap.add_argument("--v", type=int, default=3, help="value bits, 0 = none")
    ap.add_argument("--fp16-kv", action="store_true", help="round K/V to fp16 first")
    args = ap.parse_args()

    from mlx_lm import load
    from mlx_lm.models import base as mbase
    import mlx_lm.models.qwen3 as q3

    from vllm_metal.attention.caches.turboquant import (
        turbo_quant_decode_key,
        turbo_quant_decode_value,
        turbo_quant_encode_key,
        turbo_quant_encode_value,
    )

    orig = mbase.scaled_dot_product_attention

    def sim(queries, keys, values, cache, scale, mask, sinks=None):
        dt = keys.dtype
        k = keys.astype(mx.float16 if args.fp16_kv else mx.float32)
        v = values.astype(mx.float16 if args.fp16_kv else mx.float32)
        if args.k != "none":
            ik, sk, zk = turbo_quant_encode_key(k.astype(mx.float32), args.k)
            k = turbo_quant_decode_key(ik, sk, zk)
        if args.v:
            iv, sv = turbo_quant_encode_value(v.astype(mx.float32), bits=args.v)
            v = turbo_quant_decode_value(iv, sv, bits=args.v)
        return orig(queries, k.astype(dt), v.astype(dt), cache=cache, scale=scale, mask=mask)

    q3.scaled_dot_product_attention = sim
    model, _ = load(args.model)
    src = json.loads(Path(args.prompts).read_text())
    res = {}
    for i, rec in src.items():
        p = rec["prompt"]
        logits = model(mx.array(p)[None])[0].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = mx.array(p[1:])
        vals = mx.take_along_axis(lp[:-1], tgt[:, None], axis=-1)[:, 0] if len(p) > 1 else mx.array([])
        res[i] = {"prompt": p, "plp": [None] + vals.tolist(), "out": []}
    Path(args.dump).write_text(json.dumps(res))
    print("dumped", args.dump)


if __name__ == "__main__":
    main()
