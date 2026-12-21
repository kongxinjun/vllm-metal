"""Needle retrieval past the native context with mlx_lm, plain RoPE vs YaRN.

  python yarn_needle.py --model Qwen/Qwen3-4B --tokens 45000 --depth 0.1 0.5 0.9
"""

import argparse
import glob
import os

YARN = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
DOCS = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "*.md")
NEEDLE = "\n\nIMPORTANT: The secret passphrase is 'violet-harbor-7391'.\n\n"
QUESTION = "\n\nWhat is the secret passphrase mentioned in the text above? Answer with the passphrase only."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=45000)
    ap.add_argument("--rope", nargs="+", default=["plain", "yarn"])
    ap.add_argument("--server-port", type=int, help="query a running vllm serve instead of mlx_lm")
    ap.add_argument("--depth", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm.generate import generate
    from mlx_lm.utils import load_model, load_tokenizer

    from vllm_metal.utils import resolve_mlx_lm_model_path

    path = resolve_mlx_lm_model_path(args.model)
    tok = load_tokenizer(path)
    text = "\n\n".join(open(p).read() for p in sorted(glob.glob(DOCS)))
    hay = tok.encode(text)
    while len(hay) < args.tokens:  # repeat the corpus for very long contexts
        hay = hay + hay
    hay = hay[: args.tokens]
    if args.server_port:
        import json
        import urllib.request

        for d in args.depth:
            cut = int(len(hay) * d)
            body = tok.decode(hay[:cut]) + NEEDLE + tok.decode(hay[cut:]) + QUESTION
            msgs = [{"role": "user", "content": body}]
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
            req = urllib.request.Request(
                f"http://localhost:{args.server_port}/v1/completions",
                data=json.dumps({"model": args.model, "prompt": prompt, "max_tokens": 16,
                                 "temperature": 0}).encode(),
                headers={"Content-Type": "application/json"})
            out = json.load(urllib.request.urlopen(req, timeout=3600))["choices"][0]["text"]
            print(f"server depth={d:.1f} prompt_tokens={len(prompt)} -> {out.strip()!r}", flush=True)
        return
    for rope in args.rope:
        model, _ = load_model(path, model_config={"rope_scaling": YARN} if rope == "yarn" else None)
        for d in args.depth:
            cut = int(len(hay) * d)
            body = tok.decode(hay[:cut]) + NEEDLE + tok.decode(hay[cut:]) + QUESTION
            msgs = [{"role": "user", "content": body}]
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
            out = generate(model, tok, prompt, max_tokens=16, prefill_step_size=4096)
            print(f"{rope:5s} depth={d:.1f} prompt_tokens={len(prompt)} -> {out.strip()!r}", flush=True)
        del model
        mx.clear_cache()


if __name__ == "__main__":
    main()
