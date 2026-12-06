# SPDX-License-Identifier: Apache-2.0
"""KV offload restore through ``vllm serve``: send 10 long prompts (the later
ones evict the earlier ones from the GPU pool), then the first 4 again, and
report greedy equality plus the server's prefix / external hit counters.

  vllm serve M --port 8363 --kv-offloading-size 1 --num-gpu-blocks-override N ...
  python hunt/round6/offload_serve_probe.py --port 8363 --model M
"""
import argparse, json, re, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8363); ap.add_argument("--model", required=True)
ap.add_argument("--words", type=int, default=900)
a = ap.parse_args()
base = f"http://127.0.0.1:{a.port}"
text = " ".join(p.read_text() for p in sorted(Path(__file__).resolve().parents[2].joinpath("docs").glob("*.md"))).split()
prompts = [" ".join(text[i * 1100: i * 1100 + a.words]) for i in range(10)]

def post(prompt):
    body = json.dumps({"model": a.model, "prompt": prompt, "max_tokens": 24, "temperature": 0,
                       "logprobs": 5}).encode()
    r = urllib.request.urlopen(urllib.request.Request(base + "/v1/completions", body,
                               {"Content-Type": "application/json"}), timeout=600)
    c = json.loads(r.read())["choices"][0]
    return c["logprobs"]["tokens"], c["logprobs"]["token_logprobs"], c["logprobs"]["top_logprobs"]

def metrics():
    m = urllib.request.urlopen(base + "/metrics").read().decode()
    out = {}
    for name in ("prefix_cache_queries", "prefix_cache_hits", "external_prefix_cache_queries",
                 "external_prefix_cache_hits"):
        vals = re.findall(rf"^vllm:{name}_total{{[^}}]*}} ([0-9.e+]+)", m, re.M)
        out[name] = sum(float(v) for v in vals)
    return out

first = [post(p) for p in prompts]
before = metrics()
again = [post(p) for p in prompts[:4]]
after = metrics()
for i, (x, y) in enumerate(zip(first, again)):
    n = next((t for t, (u, v) in enumerate(zip(x[0], y[0])) if u != v), len(x[0]))
    d = max((abs(u - v) for u, v in zip(x[1][:n], y[1][:n])), default=0.0)
    msg = f"prompt {i}: same={n == len(x[0])} max_lp_diff_before_div={d:.4f}"
    if n < len(x[0]):
        top = sorted(x[2][n].values(), reverse=True)
        msg += (f" div@{n}: cold {x[0][n]!r} vs restored {y[0][n]!r}; cold top1-top2 gap "
                f"{top[0] - top[1]:.3f}; restored token in cold top5: {y[0][n] in x[2][n]}")
    print(msg)
print("during re-run:", {k: after[k] - before[k] for k in after})
