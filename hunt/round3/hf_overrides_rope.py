"""Does --hf-overrides rope_scaling reach the MLX model?

  # 1) server side (run once without and once with the override):
  python hf_overrides_rope.py serve-logprobs --port 8321 --model Qwen/Qwen3-0.6B --out plain.json
  python hf_overrides_rope.py serve-logprobs --port 8321 --model Qwen/Qwen3-0.6B --out yarn.json
  # 2) mlx_lm reference with and without the same override:
  python hf_overrides_rope.py mlx-ref --model Qwen/Qwen3-0.6B --out ref.json
  # 3) compare
  python hf_overrides_rope.py compare plain.json yarn.json ref.json
"""

import argparse
import json
import urllib.request

YARN = {
    "rope_type": "yarn",
    "factor": 4.0,
    "original_max_position_embeddings": 32768,
}
PROMPT = (
    "The quick brown fox jumps over the lazy dog. " * 40
    + "In summary, the animal that jumped was the"
)


def prompt_ids(model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model)(PROMPT)["input_ids"]


def serve_logprobs(args):
    ids = prompt_ids(args.model)
    body = {
        "model": args.model,
        "prompt": ids,
        "max_tokens": 1,
        "temperature": 0,
        "prompt_logprobs": 0,
    }
    req = urllib.request.Request(
        f"http://localhost:{args.port}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    out = json.load(urllib.request.urlopen(req, timeout=600))
    plp = out["choices"][0]["prompt_logprobs"]
    # logprob of the actual next prompt token at each position
    vals = [
        next(v["logprob"] for k, v in d.items() if int(k) == ids[i])
        for i, d in enumerate(plp)
        if d is not None
    ]
    json.dump(vals, open(args.out, "w"))
    print(f"{args.out}: {len(vals)} prompt logprobs, mean {sum(vals) / len(vals):.4f}")


def mlx_ref(args):
    import mlx.core as mx
    from mlx_lm.utils import load_model

    from vllm_metal.utils import resolve_mlx_lm_model_path

    path = resolve_mlx_lm_model_path(args.model)
    ids = prompt_ids(args.model)
    res = {}
    for name, cfg in (("plain", None), ("yarn", {"rope_scaling": YARN})):
        model, _ = load_model(path, model_config=cfg) if cfg else load_model(path)
        logits = model(mx.array([ids]))[0].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        vals = [lp[i, ids[i + 1]].item() for i in range(len(ids) - 1)]
        print(name, type(model.model.layers[0].self_attn.rope).__name__,
              f"mean {sum(vals) / len(vals):.4f}")
        res[name] = vals
    json.dump(res, open(args.out, "w"))


def compare(args):
    plain, yarn = json.load(open(args.plain)), json.load(open(args.yarn))
    ref = json.load(open(args.ref))

    def mad(a, b):
        return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)

    print(f"server plain vs server --hf-overrides yarn : {mad(plain, yarn):.4f}")
    print(f"mlx_lm plain vs mlx_lm yarn                : {mad(ref['plain'], ref['yarn']):.4f}")
    print(f"server yarn  vs mlx_lm plain               : {mad(yarn, ref['plain']):.4f}")
    print(f"server yarn  vs mlx_lm yarn                : {mad(yarn, ref['yarn']):.4f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve-logprobs")
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    r = sub.add_parser("mlx-ref")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("plain")
    c.add_argument("yarn")
    c.add_argument("ref")
    args = ap.parse_args()
    {"serve-logprobs": serve_logprobs, "mlx-ref": mlx_ref, "compare": compare}[
        args.cmd.replace("_", "-")
    ](args)


if __name__ == "__main__":
    main()
