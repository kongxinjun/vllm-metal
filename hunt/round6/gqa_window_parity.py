# SPDX-License-Identifier: Apache-2.0
"""Model-level check for #1401 (sliding-window layers on the GQA decode producer).

The producer only engages when ``heads x full 256-token partitions`` of the
decode batch reaches ``33 x GPU cores``; for a sliding layer the partitions
are counted over ``min(len, window)``. Gemma 3 4B (8 q / 4 kv heads, hs256,
window 1024, the new 8/4/256 geometry) needs ~21+ concurrent rows past the
window before its sliding layers take it, so this runs a batch of N long
prompts, greedy, with sample logprobs, once with the producer allowed and
once with ``VLLM_METAL_DISABLE_GQA_DECODE=1`` (same batch, same schedule), and
compares token-by-token. Divergence is allowed only at a near tie.

    python hunt/round6/gqa_window_parity.py run  --model <path> --out /tmp/r6/gqa_on.json
    VLLM_METAL_DISABLE_GQA_DECODE=1 python hunt/round6/gqa_window_parity.py run ... --out /tmp/r6/gqa_off.json
    python hunt/round6/gqa_window_parity.py compare /tmp/r6/gqa_on.json /tmp/r6/gqa_off.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def prompts(n: int, words: int) -> list[str]:
    docs = sorted(Path(__file__).resolve().parents[2].joinpath("docs").glob("*.md"))
    text = " ".join(p.read_text() for p in docs).split()
    out = []
    for i in range(n):
        start = (i * 997) % (len(text) - words)
        out.append("Summarize the following notes.\n" + " ".join(text[start:start + words + 9 * i]))
    return out


def run(args) -> None:
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import vllm_metal
    print("vllm_metal from", vllm_metal.__file__, "GQA disabled:",
          os.environ.get("VLLM_METAL_DISABLE_GQA_DECODE", "0"), flush=True)
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, max_model_len=args.max_len, gpu_memory_utilization=args.mem,
              max_num_seqs=args.n, max_num_batched_tokens=args.batched, enable_prefix_caching=False)
    tok = llm.get_tokenizer()
    ps = prompts(args.n, args.words)
    lens = [len(tok(p).input_ids) for p in ps]
    print("prompt tokens min/max", min(lens), max(lens), flush=True)
    try:  # Show whether the default plan admits this decode batch.
        from vllm_metal.metal import get_ops
        ops = get_ops()
        for window in (-1, 1024):
            print("admission window", window, "->",
                  ops.gqa_decode_batch_partition_size(8, 4, 256, lens, 20, 16, max(lens), window),
                  flush=True)
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        print("admission probe unavailable:", exc)
    import vllm_metal.attention.impls.sdpa as sdpa
    rows_seen: dict[int, int] = {}
    orig = sdpa._whole_batch_decode_routing_kwargs

    def counting(ctx, n, ops_):  # decode batch sizes that carried a GQA plan
        kw = orig(ctx, n, ops_)
        if "gqa_length_plan" in kw and ctx.num_decode_requests == n:
            rows_seen[n] = rows_seen.get(n, 0) + 1
        return kw

    sdpa._whole_batch_decode_routing_kwargs = counting
    outs = llm.generate(ps, SamplingParams(max_tokens=args.max_tokens, temperature=0.0, logprobs=5))
    print("decode rows with a GQA plan (rows: layer calls):", dict(sorted(rows_seen.items())), flush=True)
    rec = []
    for o in outs:
        c = o.outputs[0]
        rec.append({"tokens": c.token_ids,
                    "lps": [{str(k): v.logprob for k, v in d.items()} for d in c.logprobs]})
    Path(args.out).write_text(json.dumps(rec))


def compare(a_path: str, b_path: str, tie: float) -> None:
    a, b = json.loads(Path(a_path).read_text()), json.loads(Path(b_path).read_text())
    exact = near = fail = 0
    diffs = []
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        n = min(len(x["tokens"]), len(y["tokens"]))
        first = next((t for t in range(n) if x["tokens"][t] != y["tokens"][t]), n)
        for t in range(min(first + 1, n)):  # positions with an identical prefix
            lx, ly = x["lps"][t], y["lps"][t]
            common = set(lx) & set(ly)
            diffs.extend(abs(lx[k] - ly[k]) for k in common)
        div = next((t for t in range(n) if x["tokens"][t] != y["tokens"][t]), None)
        if div is None and len(x["tokens"]) == len(y["tokens"]):
            exact += 1
            continue
        lx = x["lps"][div]
        top = sorted(lx.values(), reverse=True)
        gap = top[0] - top[1] if len(top) > 1 else 99
        ok = str(y["tokens"][div]) in lx and gap < tie
        near += ok
        fail += not ok
        print(f"req {i}: diverge at {div}, a={x['tokens'][div]} b={y['tokens'][div]} top1-top2 gap={gap:.3f}"
              f" {'near-tie' if ok else 'FAIL'}")
    import statistics
    print(f"EXACT {exact}  NEAR_TIE {near}  FAIL {fail};  mean |dlogprob| on shared prefix "
          f"{statistics.mean(diffs):.4f} max {max(diffs):.3f} over {len(diffs)} entries")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "compare"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--model", default=str(Path.home() / ".cache/hunt-models/gemma-3-4b-it-qat-4bit"))
    ap.add_argument("--n", type=int, default=28)
    ap.add_argument("--words", type=int, default=1100)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--batched", type=int, default=32768)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--mem", type=float, default=0.25)
    ap.add_argument("--tie", type=float, default=0.3)
    ap.add_argument("--out", default="/tmp/r6/gqa.json")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    else:
        compare(*a.files, a.tie)
        sys.exit(0)
