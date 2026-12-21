# SPDX-License-Identifier: Apache-2.0
"""Score both gqa_window_parity runs against an mlx_lm full forward.

For every request, the generated prefix the two runs share is re-scored by
mlx_lm (prompt + shared output tokens in one forward). The mean |logprob|
error of each run's sampled-token logprob and top-5 entries against mlx_lm
shows which attention path (GQA producer vs per-token) is closer to the
reference, and whether the error grows with position.

    python hunt/round6/gqa_vs_mlx_lm.py /tmp/r6/gqa_0.json /tmp/r6/gqa_1.json --words 950
"""
import argparse, json, statistics, sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gqa_window_parity import prompts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("on"); ap.add_argument("off")
ap.add_argument("--model", default=str(Path.home() / ".cache/hunt-models/gemma-3-4b-it-qat-4bit"))
ap.add_argument("--n", type=int, default=28); ap.add_argument("--words", type=int, default=950)
a = ap.parse_args()
model, tok = load(a.model)
on, off = json.loads(Path(a.on).read_text()), json.loads(Path(a.off).read_text())
err = {"on": [], "off": []}
by_pos = {"on": {}, "off": {}}
for i, p in enumerate(prompts(a.n, a.words)):
    ids = tok.encode(p)
    x, y = on[i], off[i]
    n = min(len(x["tokens"]), len(y["tokens"]))
    first = next((t for t in range(n) if x["tokens"][t] != y["tokens"][t]), n)
    shared = x["tokens"][:first]
    seq = mx.array([ids + shared])
    logits = model(seq).astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    lp = np.array(lp[0, len(ids) - 1: len(ids) - 1 + first + 1])
    for name, run in (("on", x), ("off", y)):
        for t in range(min(first + 1, n)):
            for k, v in run["lps"][t].items():
                e = abs(v - lp[t, int(k)])
                err[name].append(e)
                by_pos[name].setdefault(t // 40, []).append(e)
for name in ("on", "off"):
    e = err[name]
    print(f"GQA {'allowed ' if name == 'on' else 'disabled'}: mean |run - mlx_lm| {statistics.mean(e):.4f} "
          f"p99 {np.percentile(e, 99):.3f} max {max(e):.3f} (n={len(e)}); by 40-token bucket: "
          + " ".join(f"{statistics.mean(v):.3f}" for _, v in sorted(by_pos[name].items())))
