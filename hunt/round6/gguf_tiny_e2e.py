# SPDX-License-Identifier: Apache-2.0
"""End-to-end serving of tiny random GGUF checkpoints vs their source models.

The loader unit tests prove ``GGUFModelLoader(...).load()`` reproduces the
source model for one 8-token forward. This drives the *engine* instead:
paged attention, GDN state slots, MoE gather at real batch shapes, chunked
prefill (small token budget), prefix caching (prompts share prefixes) and a
batch of mixed lengths. Every prompt's teacher-forced ``prompt_logprobs`` are
compared with the source model's full-forward log-softmax.

Fixtures come from ``tests/test_gguf_loader.py`` (llama.cpp-layout writers):

  qwen3moe-q4km   qwen3moe, Q4_K experts + Q6_K down (raw + affine paths)
  qwen3moe-q2k    qwen3moe, Q2_K experts + Q3_K down (raw-block gather)
  qwen35          Qwen3.5 GDN hybrid, F32, V-head ratio 2 (r2)
  qwen35-merged   same file with llama.cpp's merged GDN input rows (#1469)
  qwen35moe       Qwen3.5 MoE hybrid, F32
  gemma4          dense Gemma 4 (#1448): sliding + global heads, KV-shared layers

    python hunt/round6/gguf_tiny_e2e.py --fixtures qwen3moe-q4km,qwen35-merged,gemma4
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models import gemma4_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import tests.test_gguf_loader as T  # noqa: E402

QT = T.QT


def build(name: str, tmp: Path):
    """Return (gguf_path, config_dir, reference_model, vocab)."""
    tmp.mkdir(parents=True, exist_ok=True)
    if name.startswith("qwen3moe"):
        et, dt = (QT.Q4_K, QT.Q6_K) if name.endswith("q4km") else (QT.Q2_K, QT.Q3_K)
        g, d = T._build_qwen3moe_fixture(tmp, expert_type=et, down_type=dt)
        cfg = json.loads((tmp / "config.json").read_text())
        cfg["architectures"] = ["Qwen3MoeForCausalLM"]  # vLLM picks the runner from it
        (tmp / "config.json").write_text(json.dumps(cfg))
        ref = T._qwen3moe_reference(g, d)
        vocab = T._qwen3moe_config()["vocab_size"]
    elif name.startswith("qwen35"):
        moe = name == "qwen35moe"
        g, d, hf = T._build_qwen35_fixture(tmp, T._GDN_R2, tie=False, quant_type=QT.F32, moe=moe)
        if name.endswith("merged"):
            g = T._merge_gdn_input_rows(g)
        ref = T._qwen35_source_model(d, hf)
        vocab = 256
    elif name == "gemma4":
        args = T.gemma4_args.__wrapped__() if hasattr(T.gemma4_args, "__wrapped__") else None
        if args is None:
            args = gemma4_text.ModelArgs(
                hidden_size=64, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
                head_dim=64, global_head_dim=128, vocab_size=256, vocab_size_per_layer_input=256,
                hidden_size_per_layer_input=16, num_kv_shared_layers=2, sliding_window_pattern=2,
                sliding_window=4)
        config = {**asdict(args), "architectures": ["Gemma4ForCausalLM"]}
        (tmp / "config.json").write_text(json.dumps(config))
        ref = gemma4_text.Model(args)
        rng = np.random.default_rng(0)
        src, gw = [], {}
        for path, param in tree_flatten(ref.parameters()):
            value = rng.standard_normal(param.shape, dtype=np.float32) * 0.25
            if path.endswith("norm.weight"):
                value += 1
            src.append((path, mx.array(value)))
            gw[T._gemma_gguf_name(path)] = value
        ref.load_weights(src)
        g = tmp / "gemma4.gguf"
        T._write_gguf(
            g, "gemma4", {n: ("f", w.shape) for n, w in gw.items()}, values=gw,
            inject={"rope_freqs.weight": ("f", (args.global_head_dim // 2,)),
                    **{f"blk.2.{n}": ("f", gw[f"blk.0.{n}"].shape) for n in T._GEMMA4_KV_WEIGHTS}})
        g, d, vocab = str(g), str(tmp), 256
    else:
        raise ValueError(name)
    T._write_minimal_tokenizer(d, vocab)
    ref.eval()
    return g, d, ref, vocab


def prompts(vocab: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    base = [rng.randrange(3, vocab) for _ in range(300)]
    out = []
    for i in range(12):
        if i % 3 == 0:  # shares a prefix with the others (prefix-cache hits)
            out.append(base[: rng.choice([40, 96, 200, 300])] + [rng.randrange(3, vocab) for _ in range(rng.randint(1, 60))])
        else:
            out.append([rng.randrange(3, vocab) for _ in range(rng.choice([2, 7, 33, 64, 65, 150, 310]))])
    return out


def reference_logprobs(model, ids: list[int]) -> np.ndarray:
    logits = model(mx.array([ids])).astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    lp = np.array(lp[0])
    return np.array([lp[t - 1, ids[t]] for t in range(1, len(ids))])


def serve(gguf_path: str, cfg_dir: str, ps: list[list[int]], budget: int, dtype: str):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(model=gguf_path, tokenizer=cfg_dir, max_model_len=512, gpu_memory_utilization=0.08,
              max_num_batched_tokens=budget, enable_prefix_caching=True, dtype=dtype,
              max_num_seqs=16)
    sp = SamplingParams(max_tokens=4, temperature=0.0, prompt_logprobs=0)
    outs = []
    for _ in range(2):  # second pass: everything is a prefix-cache hit
        res = llm.generate([TokensPrompt(prompt_token_ids=p) for p in ps], sp)
        outs.append([[next(iter(d.values())).logprob if d else None for d in r.prompt_logprobs][1:]
                     for r in res])
    del llm
    return outs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default="qwen3moe-q4km,qwen3moe-q2k,qwen35,qwen35-merged,qwen35moe,gemma4")
    ap.add_argument("--budget", type=int, default=48)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--oracle", choices=["source", "loader"], default="source")
    args = ap.parse_args()
    import vllm_metal
    print("vllm_metal from", vllm_metal.__file__, flush=True)
    root = Path(tempfile.mkdtemp(prefix="gguf-e2e-", dir=os.environ.get("TMPDIR", "/tmp")))
    for name in args.fixtures.split(","):
        try:
            g, d, ref, vocab = build(name, root / name)
            if args.oracle == "loader":  # vllm-metal's own GGUF model, full mlx forward
                from vllm_metal.gguf.loader import GGUFModelLoader
                ref = GGUFModelLoader(g, config_dir=d, target_dtype=mx.float32).load()
            ps = prompts(vocab, args.seed)
            refs = [reference_logprobs(ref, p) for p in ps]
            passes = serve(g, d, ps, args.budget, args.dtype)
            for k, got in enumerate(passes):
                errs = [np.abs(np.array(x, dtype=np.float64) - r) for x, r in zip(got, refs)]
                flat = np.concatenate([e for e in errs if e.size])
                worst = max(range(len(errs)), key=lambda i: errs[i].max() if errs[i].size else 0)
                if args.verbose:
                    for i, e in enumerate(errs):
                        bad = np.nonzero(e > 1e-2)[0]
                        if bad.size:
                            print(f"   prompt {i} len {len(ps[i])}: err>1e-2 at positions {(bad + 1).tolist()[:12]} "
                                  f"max {e.max():.3f}")
                print(f"{name:14s} pass{k}: mean |served - source| {flat.mean():.2e} max {flat.max():.2e} "
                      f"(worst prompt len {len(ps[worst])}, first bad pos "
                      f"{int(np.argmax(errs[worst] > 1e-2)) if (errs[worst] > 1e-2).any() else '-'})",
                      flush=True)
        except Exception as exc:  # noqa: BLE001 - report and continue with the next fixture
            print(f"{name:14s} ERROR {type(exc).__name__}: {str(exc)[:900]}", flush=True)
    print("fixtures under", root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
