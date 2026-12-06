# SPDX-License-Identifier: Apache-2.0
"""(round 6: also prints prefix-cache / external hit counters, so a pass
proves blocks were actually restored from the offload tier.)

KV offload round trip: a prompt's greedy output after its GPU blocks were
evicted (restored from the host pool) must match its first, cold output.

  python hunt/round5/offload_roundtrip.py --model M --blocks 120 --offload-gib 1
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--blocks", type=int, default=120)
    ap.add_argument("--offload-gib", type=float, default=1.0)
    ap.add_argument("--extra", default="{}")
    ap.add_argument("--no-offload", action="store_true")
    ap.add_argument("--no-prefix", action="store_true")
    args = ap.parse_args()
    from vllm import LLM, SamplingParams

    kw = dict(max_model_len=2048, num_gpu_blocks_override=args.blocks, gpu_memory_utilization=0.3,
              enable_prefix_caching=True, kv_offloading_size=args.offload_gib)
    if args.no_offload:
        kw.pop("kv_offloading_size")
    if args.no_prefix:
        kw["enable_prefix_caching"] = False
    kw.update(json.loads(args.extra))
    kw["disable_log_stats"] = False
    llm = LLM(args.model, **kw)
    tok = llm.get_tokenizer()
    ids = tok.encode("\n".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md"))))
    prompts = [ids[i * 1500 : i * 1500 + 1200] for i in range(10)]
    sp = SamplingParams(max_tokens=24, temperature=0.0, logprobs=1, ignore_eos=True)
    first = [llm.generate([{"prompt_token_ids": p}], sp, use_tqdm=False)[0].outputs[0] for p in prompts]
    # Prompts 0-2 have been evicted from the GPU by the later ones.
    again = [llm.generate([{"prompt_token_ids": p}], sp, use_tqdm=False)[0].outputs[0] for p in prompts[:4]]
    bad = 0
    for i, (a, b) in enumerate(zip(first, again)):
        same = list(a.token_ids) == list(b.token_ids)
        n = next((j for j, (x, y) in enumerate(zip(a.token_ids, b.token_ids)) if x != y), len(a.token_ids))
        d = max(abs(x[t].logprob - y[t].logprob) for x, y, t in zip(a.logprobs[:n], b.logprobs[:n], a.token_ids[:n])) if n else 0.0
        extra = ""
        if not same:
            extra = f" first diff at {n}: {a.token_ids[n]}({a.logprobs[n][a.token_ids[n]].logprob:.3f}) vs {b.token_ids[n]}({b.logprobs[n][b.token_ids[n]].logprob:.3f})"
        print(f"prompt {i}: same_tokens={same} max_lp_diff_before_div={d:.4f}{extra}")
        bad += not same
    for m in llm.get_metrics():
        if "prefix_cache" in m.name and hasattr(m, "value"):
            print(f"metric {m.name} = {m.value}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
