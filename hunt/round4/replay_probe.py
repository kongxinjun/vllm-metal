# SPDX-License-Identifier: Apache-2.0
"""Replay one engine_invariant_fuzz round and probe one request in isolation.

Rebuilds round ``--round`` of a seeded fuzz workload (only make_workload
consumes the RNG), then runs the target request under a chosen scenario and
prints the logprobs of its first generated positions:

  alone       target only (fresh engine)
  warm        requests sharing a prefix with the target first, then target
  round       the full round schedule, as the fuzzer runs it
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import engine_invariant_fuzz as F  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402


def common_prefix(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--requests", type=int, default=30)
    ap.add_argument("--longest", type=int, default=600)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--blocks", type=int, default=200)
    ap.add_argument("--batched-tokens", type=int, default=300)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--scenario", choices=["alone", "warm", "round"], default="alone")
    ap.add_argument("--positions", default="")
    ap.add_argument("--extra", default="{}")
    args = ap.parse_args()
    F.LONGEST[0] = args.longest
    llm = LLM(args.model, max_model_len=args.max_model_len, num_gpu_blocks_override=args.blocks,
              max_num_batched_tokens=args.batched_tokens, max_num_seqs=8,
              enable_prefix_caching=not args.no_prefix_caching, seed=args.seed,
              **json.loads(args.extra))
    corpus = F.corpus_tokens(llm.get_tokenizer())
    rng = random.Random(args.seed)
    for _ in range(args.round + 1):
        reqs = F.make_workload(rng, corpus, args.requests, args.max_model_len)
    target = next(r for r in reqs if r["id"] == args.target)
    probe_sp = SamplingParams(temperature=0.0, max_tokens=target["sp"].max_tokens, ignore_eos=True, logprobs=5)
    sharing = [(common_prefix(r["prompt"], target["prompt"]), r["id"]) for r in reqs if r is not target]
    sharing = sorted([s for s in sharing if s[0] >= 16], reverse=True)
    print("target prompt len", len(target["prompt"]), "arrive", target["arrive"], "prefix sharers", sharing[:8])
    if args.scenario == "warm":
        for _, rid in sharing:
            r = next(x for x in reqs if x["id"] == rid)
            llm.generate([{"prompt_token_ids": r["prompt"]}], SamplingParams(max_tokens=1), use_tqdm=False)
    if args.scenario == "round":
        target["sp"] = probe_sp
        outputs, stats = F.run(llm, reqs, rng, 1)
        toks = outputs[args.target][0]
        print("round stats", stats)
        print("tokens", toks[:8])
        lps = F.LOGPROBS[args.target]
    else:
        out = llm.generate([{"prompt_token_ids": target["prompt"]}], probe_sp, use_tqdm=False)[0].outputs[0]
        print("tokens", list(out.token_ids[:8]))
        lps = out.logprobs
    for i in range(3):
        print(f"pos {i}:", {t: round(v.logprob, 3) for t, v in lps[i].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
