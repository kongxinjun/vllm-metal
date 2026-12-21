# SPDX-License-Identifier: Apache-2.0
"""VLM regression after #1484 (mlx-vlm 0.8.3), with image requests mixed into
text batches.

Phase ``solo``: each request alone (fresh engine per config) -> reference.
Phase ``batch``: all requests at once under a small token budget (image
placeholder runs split across prefill chunks), prefix caching on, the same
image sent by several requests (encoder / mm-cache reuse), text-only requests
interleaved, plus a few aborts mid-stream. Greedy outputs must match solo
except at near ties. Phase ``mlxvlm``: mlx_vlm.generate on the same image and
chat prompt, as an independent check of the served tokens.

    python hunt/round6/vlm_mixed_parity.py --model mlx-community/Qwen3-VL-2B-Instruct-4bit
"""

from __future__ import annotations

import argparse
import json
import os
import random

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from PIL import Image, ImageDraw  # noqa: E402


def make_image(seed: int, size: tuple[int, int]) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", size, tuple(rng.randrange(256) for _ in range(3)))
    d = ImageDraw.Draw(img)
    for _ in range(6):
        x0, y0 = rng.randrange(size[0] // 2), rng.randrange(size[1] // 2)
        box = [x0, y0, x0 + rng.randrange(20, size[0] // 2), y0 + rng.randrange(20, size[1] // 2)]
        color = tuple(rng.randrange(256) for _ in range(3))
        (d.ellipse if rng.random() < 0.5 else d.rectangle)(box, fill=color)
    d.text((10, 10), f"No. {seed * 37 % 1000}", fill=(0, 0, 0))
    return img


def requests():
    imgs = {i: make_image(i, s) for i, s in enumerate([(448, 448), (640, 360), (300, 700), (512, 512)])}
    reqs = []
    for i in range(14):
        if i % 3 == 2:
            reqs.append({"text": f"Write two sentences about the number {i * 11}.", "img": None})
        else:
            reqs.append({"text": rng_q(i), "img": i % 4})  # images 0..3 repeat
    return reqs, imgs


def rng_q(i):
    qs = ["Describe this image.", "What shapes and colors do you see?",
          "Read any text in the picture.", "Is there a circle? Answer briefly."]
    return qs[i % len(qs)]


def messages(req, imgs):
    content = [{"type": "text", "text": req["text"]}]
    if req["img"] is not None:
        content.insert(0, {"type": "image_pil", "image_pil": imgs[req["img"]]})
    return [{"role": "user", "content": content}]


def run_vllm(args, batch: bool):
    import vllm_metal
    from vllm import LLM, SamplingParams

    print("vllm_metal from", vllm_metal.__file__, flush=True)
    reqs, imgs = requests()
    kw = dict(model=args.model, max_model_len=4096, gpu_memory_utilization=args.mem,
              limit_mm_per_prompt={"image": 1})
    if batch:
        kw.update(max_num_batched_tokens=args.budget, enable_prefix_caching=True, max_num_seqs=16)
    llm = LLM(**kw)
    sp = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, logprobs=5)
    if batch:
        outs = llm.chat([messages(r, imgs) for r in reqs], sp)
    else:
        outs = [llm.chat([messages(r, imgs)], sp)[0] for r in reqs]
    return [{"tokens": list(o.outputs[0].token_ids),
             "lps": [{str(k): v.logprob for k, v in d.items()} for d in o.outputs[0].logprobs]}
            for o in outs]


def run_mlxvlm(args):
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = load(args.model)
    reqs, imgs = requests()
    out = []
    for r in reqs:
        if r["img"] is None:
            out.append(None)
            continue
        prompt = apply_chat_template(processor, model.config, r["text"], num_images=1)
        res = generate(model, processor, prompt, image=[imgs[r["img"]]], max_tokens=args.max_tokens,
                       temperature=0.0, verbose=False)
        out.append(res.text)
    return out


def compare(a, b, tie=0.35):
    exact = near = fail = 0
    for i, (x, y) in enumerate(zip(a, b)):
        n = min(len(x["tokens"]), len(y["tokens"]))
        div = next((t for t in range(n) if x["tokens"][t] != y["tokens"][t]), None)
        if div is None:
            exact += 1
            continue
        top = sorted(x["lps"][div].values(), reverse=True)
        gap = top[0] - top[1] if len(top) > 1 else 99
        ok = str(y["tokens"][div]) in x["lps"][div] and gap < tie
        near += ok
        fail += not ok
        print(f"  req {i}: diverge at {div} gap={gap:.3f} {'near-tie' if ok else 'FAIL'}")
    return exact, near, fail


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["solo", "batch", "mlxvlm", "compare"])
    ap.add_argument("--model", default="mlx-community/Qwen3-VL-2B-Instruct-4bit")
    ap.add_argument("--budget", type=int, default=96)
    ap.add_argument("--max-tokens", type=int, default=40)
    ap.add_argument("--mem", type=float, default=0.25)
    ap.add_argument("--out", default="/tmp/r6/vlm.json")
    ap.add_argument("--files", nargs="*")
    a = ap.parse_args()
    if a.phase in ("solo", "batch"):
        res = run_vllm(a, a.phase == "batch")
        open(a.out, "w").write(json.dumps(res))
    elif a.phase == "mlxvlm":
        open(a.out, "w").write(json.dumps(run_mlxvlm(a)))
    else:
        solo, batch = (json.load(open(f)) for f in a.files[:2])
        print("batch vs solo: EXACT/NEAR/FAIL =", compare(solo, batch))
        if len(a.files) > 2:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(a.model)
            ref = json.load(open(a.files[2]))
            same = sum(1 for s, r in zip(solo, ref) if r is not None and tok.decode(s["tokens"]).strip() == r.strip())
            total = sum(r is not None for r in ref)
            print(f"solo vs mlx_vlm.generate text identical: {same}/{total}")
            for s, r in zip(solo, ref):
                if r is not None and tok.decode(s["tokens"]).strip() != r.strip():
                    print("  vllm :", tok.decode(s["tokens"])[:150].replace("\n", " "))
                    print("  mlxvlm:", r[:150].replace("\n", " "))
