# SPDX-License-Identifier: Apache-2.0
"""AWQ serving (#1333) vs an independent numpy dequantization.

The reference is mlx_lm's dense Qwen2 in float32 whose linear weights are
rebuilt from the checkpoint's ``qweight`` / ``qzeros`` / ``scales`` with
numpy (AutoAWQ nibble order [0,2,4,6,1,3,5,7], W = (q - z) * s), not with
mlx_lm's or vllm-metal's AWQ transform. Served teacher-forced prompt
logprobs are compared at ``--dtype float16`` (the checkpoint's) and
``bfloat16`` (the #1333 case: bfloat16 runtime, float16 scales). The served
logits dtype is printed to confirm activations stay in the runtime dtype.

    python hunt/round6/awq_parity.py --model ~/.cache/hunt-models/Qwen2.5-0.5B-Instruct-AWQ
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ORDER = [0, 2, 4, 6, 1, 3, 5, 7]


def unpack(packed: np.ndarray) -> np.ndarray:
    p = packed.astype(np.uint32)
    out = np.zeros(p.shape[:-1] + (p.shape[-1] * 8,), np.uint8)
    for shift_idx, pos in enumerate(ORDER):
        out[..., pos::8] = (p >> (shift_idx * 4)) & 0xF
    return out


def reference_model(path: Path):
    from mlx_lm.utils import load_model

    cfg = json.loads((path / "config.json").read_text())
    group = cfg["quantization_config"]["group_size"]
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "awq_dense_cfg"
    tmp.mkdir(exist_ok=True)
    dense = {k: v for k, v in cfg.items() if k != "quantization_config"}
    (tmp / "config.json").write_text(json.dumps(dense))
    model, _ = load_model(tmp, lazy=True, strict=False)
    raw = {k: np.array(v.astype(mx.float32)) if v.dtype != mx.int32 else np.array(v)
           for k, v in mx.load(str(path / "model.safetensors")).items()}
    weights = []
    for name in {k.rsplit(".", 1)[0] for k in raw if k.endswith(".qweight")}:
        q = unpack(raw[name + ".qweight"]).astype(np.float64)          # [in, out]
        z = unpack(raw[name + ".qzeros"]).astype(np.float64)           # [in/g, out]
        s = raw[name + ".scales"].astype(np.float64)                    # [in/g, out]
        w = (q - np.repeat(z, group, axis=0)) * np.repeat(s, group, axis=0)
        weights.append((name + ".weight", mx.array(w.T.astype(np.float32))))
        if name + ".bias" in raw:
            weights.append((name + ".bias", mx.array(raw[name + ".bias"])))
    for k, v in raw.items():
        if not k.endswith((".qweight", ".qzeros", ".scales")) and not any(k == n for n, _ in weights):
            weights.append((k, mx.array(v)))
    model.load_weights(weights, strict=False)
    model.set_dtype(mx.float32)
    model.eval()
    return model


def prompts(tok, n):
    ids = tok.encode("\n".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md"))))
    rng = random.Random(0)
    return [ids[s:s + rng.choice([40, 300, 900])] for s in (rng.randrange(len(ids) - 1000) for _ in range(n))]


def served(model: str, ps, dtype: str):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(model=model, dtype=dtype, max_model_len=2048, gpu_memory_utilization=0.2,
              max_num_batched_tokens=256, enable_prefix_caching=True)
    runner = llm.llm_engine.model_executor.driver_worker.worker.model_runner
    try:
        h = runner.model(mx.array([[1, 2, 3]]))
        print(f"  served model output dtype at --dtype {dtype}: {getattr(h, 'logits', h).dtype}")
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        print("  dtype probe unavailable:", type(exc).__name__)
    res = llm.generate([TokensPrompt(prompt_token_ids=p) for p in ps],
                       SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0))
    out = [[next(iter(d.values())).logprob for d in r.prompt_logprobs[1:]] for r in res]
    del llm
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / ".cache/hunt-models/Qwen2.5-0.5B-Instruct-AWQ"))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--dtypes", default="float16,bfloat16")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    import vllm_metal

    print("vllm_metal from", vllm_metal.__file__)
    tok = AutoTokenizer.from_pretrained(a.model)
    ps = prompts(tok, a.n)
    ref_model = reference_model(Path(a.model))
    ref = []
    for p in ps:
        logits = ref_model(mx.array([p])).astype(mx.float32)
        lp = np.array((logits - mx.logsumexp(logits, axis=-1, keepdims=True))[0])
        ref.append([float(lp[t - 1, p[t]]) for t in range(1, len(p))])
    del ref_model
    for dtype in a.dtypes.split(","):
        got = served(a.model, ps, dtype)
        d = np.concatenate([np.abs(np.array(g) - np.array(r)) for g, r in zip(got, ref)])
        print(f"--dtype {dtype}: mean |served - numpy-dequant fp32| {d.mean():.4f} p99 "
              f"{np.percentile(d, 99):.3f} max {d.max():.3f}", flush=True)


if __name__ == "__main__":
    main()
