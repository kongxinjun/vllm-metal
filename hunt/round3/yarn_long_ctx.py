"""Long-context quality with a YaRN --hf-overrides: server vs mlx_lm.

Token stream: the repo's docs/*.md concatenated, truncated to --tokens.
Prints mean per-token logprob per 8k-token bucket for each source.

  python yarn_long_ctx.py server --port 8321 --model Qwen/Qwen3-0.6B --out srv.json
  python yarn_long_ctx.py mlx --model Qwen/Qwen3-0.6B --rope yarn --out yarn.json
  python yarn_long_ctx.py mlx --model Qwen/Qwen3-0.6B --rope plain --out plain.json
  python yarn_long_ctx.py report srv.json yarn.json plain.json
"""

import argparse
import glob
import json
import os
import urllib.request

YARN = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
DOCS = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "*.md")


def token_ids(model, n):
    from transformers import AutoTokenizer

    text = "\n\n".join(open(p).read() for p in sorted(glob.glob(DOCS)))
    ids = AutoTokenizer.from_pretrained(model)(text)["input_ids"]
    assert len(ids) >= n, f"only {len(ids)} tokens available"
    return ids[:n]


def server(args):
    ids = token_ids(args.model, args.tokens)
    body = {"model": args.model, "prompt": ids, "max_tokens": 1,
            "temperature": 0, "prompt_logprobs": 0}
    req = urllib.request.Request(
        f"http://localhost:{args.port}/v1/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    plp = json.load(urllib.request.urlopen(req, timeout=3600))["choices"][0]["prompt_logprobs"]
    vals = [next(v["logprob"] for k, v in d.items() if int(k) == ids[i])
            for i, d in enumerate(plp) if d is not None]
    json.dump(vals, open(args.out, "w"))


def mlx(args):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model

    from vllm_metal.utils import resolve_mlx_lm_model_path

    ids = token_ids(args.model, args.tokens)
    cfg = {"rope_scaling": YARN} if args.rope == "yarn" else None
    path = resolve_mlx_lm_model_path(args.model)
    model, _ = load_model(path, model_config=cfg) if cfg else load_model(path)
    cache = make_prompt_cache(model)
    vals = []
    step = 2048
    for s in range(0, len(ids) - 1, step):
        chunk = ids[s : s + step]
        logits = model(mx.array([chunk]), cache=cache)[0].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nxt = ids[s + 1 : s + step + 1]
        sel = mx.take_along_axis(lp[: len(nxt)], mx.array(nxt)[:, None], axis=-1)[:, 0]
        mx.eval(sel)
        vals.extend(sel.tolist())
    json.dump(vals, open(args.out, "w"))


def report(args):
    series = {p: json.load(open(p)) for p in args.files}
    n = min(len(v) for v in series.values())
    print("bucket        " + "  ".join(f"{os.path.basename(p):>14}" for p in series))
    for s in range(0, n, 8192):
        e = min(s + 8192, n)
        row = [sum(v[s:e]) / (e - s) for v in series.values()]
        print(f"[{s:>6},{e:>6})  " + "  ".join(f"{x:14.3f}" for x in row))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("server")
    s.add_argument("--port", type=int, required=True)
    m = sub.add_parser("mlx")
    m.add_argument("--rope", choices=["yarn", "plain"], required=True)
    for p in (s, m):
        p.add_argument("--model", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--tokens", type=int, default=48000)
    r = sub.add_parser("report")
    r.add_argument("files", nargs="+")
    args = ap.parse_args()
    {"server": server, "mlx": mlx, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
