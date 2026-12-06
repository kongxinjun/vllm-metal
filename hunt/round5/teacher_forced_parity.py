# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced prompt-logprob parity between an mlx_lm reference and vLLM.

Builds long prompts from docs/*.md (so they cross sliding windows), runs the
reference with one full forward in mlx_lm and the served model with
``prompt_logprobs`` through the in-process vLLM engine, then reports per-length
mean / p99 / max |logprob diff| and the top-1 agreement rate.

  # reference (HF/MLX weights)
  python hunt/round5/teacher_forced_parity.py ref --model unsloth/gemma-3-270m-it --out /tmp/r5/ref.json
  # vLLM (any checkpoint loading with the same tokenizer, e.g. a GGUF)
  python hunt/round5/teacher_forced_parity.py vllm --model /path/x.gguf --tokenizer unsloth/gemma-3-270m-it \
      --out /tmp/r5/v.json --llm-kwargs '{"max_num_batched_tokens": 256}'
  python hunt/round5/teacher_forced_parity.py compare /tmp/r5/ref.json /tmp/r5/v.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")


def build_prompts(tokenizer, lengths: list[int]) -> list[list[int]]:
    text = "\n".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md")))
    ids = tokenizer.encode(text)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    out = []
    for i, n in enumerate(lengths):
        start = (i * 997) % max(1, len(ids) - n - 1)
        out.append(bos + ids[start : start + n - len(bos)])
    return out


def attach_lora_reference(model, path: str) -> None:
    """Wrap mlx_lm linears with y = base(x) + s * x A^T B^T from a PEFT dir."""
    import mlx.core as mx
    import mlx.nn as nn
    from safetensors.numpy import load_file

    cfg = json.loads((Path(path) / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    tensors = load_file(str(Path(path) / "adapter_model.safetensors"))

    class LoRAWrap(nn.Module):
        def __init__(self, base, a, b):
            super().__init__()
            self.base, self.a, self.b = base, mx.array(a), mx.array(b)

        def __call__(self, x):
            y = self.base(x)
            d = (x.astype(mx.float32) @ self.a.T) @ self.b.T
            return (y.astype(mx.float32) + scale * d).astype(y.dtype)

    n = 0
    for key in tensors:
        if not key.endswith("lora_A.weight"):
            continue
        mod_path = key[len("base_model.model."):-len(".lora_A.weight")]
        parts = mod_path.split(".")
        parent = model
        for part in parts[:-1]:
            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
        base = getattr(parent, parts[-1])
        setattr(parent, parts[-1], LoRAWrap(base, tensors[key], tensors[key.replace("lora_A", "lora_B")]))
        n += 1
    print(f"attached {n} reference LoRA modules")


def run_ref(args) -> None:
    import mlx.core as mx
    from mlx_lm import load

    model, tok = load(args.model)
    if args.lora:
        attach_lora_reference(model, args.lora)
    prompts = build_prompts(tok, args.lengths)
    res = []
    for p in prompts:
        logits = model(mx.array(p)[None])[0].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = mx.array(p[1:])
        chosen = mx.take_along_axis(lp[:-1], tgt[:, None], axis=-1)[:, 0]
        top1 = mx.argmax(lp[:-1], axis=-1)
        res.append({"ids": p, "lp": chosen.tolist(), "top1": top1.tolist()})
    Path(args.out).write_text(json.dumps(res))


def run_ref_tf(args) -> None:
    """Independent fp32 oracle: transformers dequantizes a GGUF with gguf-py."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    kw = {"gguf_file": args.gguf_file} if args.gguf_file else {}
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, device_map="cpu", **kw).eval()
    prompts = build_prompts(tok, args.lengths)
    res = []
    with torch.no_grad():
        for p in prompts:
            logits = model(torch.tensor([p])).logits[0].float()
            lp = torch.log_softmax(logits, -1)
            tgt = torch.tensor(p[1:])
            chosen = lp[:-1].gather(-1, tgt[:, None])[:, 0]
            res.append({"ids": p, "lp": chosen.tolist(), "top1": lp[:-1].argmax(-1).tolist()})
    Path(args.out).write_text(json.dumps(res))


def run_vllm(args) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    prompts = build_prompts(tok, args.lengths)
    kw = dict(
        model=args.model,
        max_model_len=max(args.lengths) + 16,
        gpu_memory_utilization=args.gpu_mem,
        enable_prefix_caching=True,
    )
    if args.tokenizer:
        kw["tokenizer"] = args.tokenizer
    kw.update(json.loads(args.llm_kwargs))
    lora_req = None
    if args.lora:
        from vllm.lora.request import LoRARequest

        kw.setdefault("enable_lora", True)
        kw.setdefault("max_lora_rank", 8)
        lora_req = LoRARequest("hunt", 1, args.lora)
    llm = LLM(**kw)
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1)
    res = []
    for rep in range(args.repeat):
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, lora_request=lora_req)
        for p, o in zip(prompts, outs, strict=True):
            chosen, top1 = [], []
            for pos, d in enumerate(o.prompt_logprobs[1:], start=1):
                chosen.append(d[p[pos]].logprob)
                best = max(d.items(), key=lambda kv: kv[1].logprob)[0]
                top1.append(best)
            res.append({"ids": p, "lp": chosen, "top1": top1, "rep": rep})
    Path(args.out).write_text(json.dumps(res))


def compare(args) -> int:
    import numpy as np

    ref = json.loads(Path(args.ref).read_text())
    got = json.loads(Path(args.got).read_text())
    by_ids = {tuple(r["ids"]): r for r in ref}
    worst = 0.0
    for g in got:
        r = by_ids[tuple(g["ids"])]
        d = np.abs(np.array(r["lp"]) - np.array(g["lp"]))
        t1 = np.mean(np.array(r["top1"]) == np.array(g["top1"]))
        n = len(g["ids"])
        # windows of 256 positions to localise drift (e.g. past a sliding window)
        segs = [float(d[i : i + 256].mean()) for i in range(0, len(d), 256)]
        print(
            f"len={n:5d} rep={g.get('rep', 0)} mean={d.mean():.4f} p99={np.quantile(d, 0.99):.4f} "
            f"max={d.max():.3f}@{int(d.argmax())} top1={t1:.3f} seg256={[round(s, 3) for s in segs]}"
        )
        worst = max(worst, float(d.mean()))
    print(f"worst mean {worst:.4f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ref", "ref-tf", "vllm"):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True)
        s.add_argument("--tokenizer")
        s.add_argument("--out", required=True)
        s.add_argument("--lengths", type=lambda v: [int(x) for x in v.split(",")], default=[200, 700, 1500, 3000])
        s.add_argument("--gpu-mem", type=float, default=0.2)
        s.add_argument("--llm-kwargs", default="{}")
        s.add_argument("--repeat", type=int, default=1)
        s.add_argument("--gguf-file")
        s.add_argument("--lora", help="PEFT adapter dir (vllm: LoRARequest; ref: manual wrap)")
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("got")
    args = ap.parse_args()
    if args.cmd == "ref":
        run_ref(args)
    elif args.cmd == "ref-tf":
        run_ref_tf(args)
    elif args.cmd == "vllm":
        run_vllm(args)
    else:
        return compare(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
