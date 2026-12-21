# SPDX-License-Identifier: Apache-2.0
"""Run-to-run determinism of a mixed prefill/decode workload (#1189 race check).

The same requests, submitted the same way, are scheduled identically, so every
attention dispatch sees the same batch; outputs (tokens and sample logprobs)
must then be bit-identical across fresh engines. A missing barrier inside the
concurrent mixed-split scope would show up here as run-to-run differences.

    python hunt/round6/determinism.py run --out /tmp/r6/det_0.json   (x3)
    python hunt/round6/determinism.py compare /tmp/r6/det_*.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
ROOT = Path(__file__).resolve().parents[2]


def run(args) -> None:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(model=args.model, max_model_len=4096, gpu_memory_utilization=0.2,
              max_num_batched_tokens=args.budget, max_num_seqs=32, enable_prefix_caching=False)
    tok = llm.get_tokenizer()
    ids = tok.encode("\n".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md"))))
    rng = random.Random(0)
    reqs, sps = [], []
    for i in range(48):
        start = rng.randrange(len(ids) - 3000)
        reqs.append(TokensPrompt(prompt_token_ids=ids[start:start + rng.choice([3, 30, 200, 700, 2000])]))
        sps.append(SamplingParams(max_tokens=rng.choice([4, 32, 96]), temperature=0.0, logprobs=3,
                                  ignore_eos=True))
    outs = llm.generate(reqs, sps)
    Path(args.out).write_text(json.dumps([
        {"t": list(o.outputs[0].token_ids),
         "lp": [[(k, v.logprob) for k, v in sorted(d.items())] for d in o.outputs[0].logprobs]}
        for o in outs]))


def compare(files: list[str]) -> None:
    runs = [json.loads(Path(f).read_text()) for f in files]
    base = runs[0]
    for f, r in zip(files[1:], runs[1:]):
        tok_diff = sum(a["t"] != b["t"] for a, b in zip(base, r))
        lp_diff = sum(a["lp"] != b["lp"] for a, b in zip(base, r))
        print(f"{files[0]} vs {f}: {tok_diff} requests with different tokens, "
              f"{lp_diff} with different logprobs (of {len(base)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "compare"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--budget", type=int, default=512)
    ap.add_argument("--out", default="/tmp/r6/det.json")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else compare(a.files)
