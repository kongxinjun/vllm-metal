"""Minimal reproducer: --hf-overrides is silently ignored on MLX text & VLM
while applied on PyTorch-MPS and MLX encoder pooling.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import QWEN35_4BIT, make_tiny_qwen3


def main() -> None:
    from vllm import LLM, SamplingParams

    tiny_dir = Path("/tmp/r9/repro_hf_overrides_tiny")
    make_tiny_qwen3(tiny_dir, vocab_size=151936)

    prompt = "The quick brown fox jumps over the lazy dog"
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=3)

    report = {}
    for backend in ("mlx", "mps"):
        os.environ["VLLM_METAL_BACKEND"] = backend
        llm0 = LLM(
            model=str(tiny_dir),
            max_model_len=128,
            kv_cache_memory_bytes=64 * 1024 * 1024,
            enforce_eager=True,
        )
        lp0 = {
            k: round(v.logprob, 5)
            for k, v in llm0.generate([prompt], sp)[0].outputs[0].logprobs[0].items()
        }
        del llm0

        llm1 = LLM(
            model=str(tiny_dir),
            max_model_len=128,
            kv_cache_memory_bytes=64 * 1024 * 1024,
            enforce_eager=True,
            hf_overrides={"rms_norm_eps": 0.5},
        )
        lp1 = {
            k: round(v.logprob, 5)
            for k, v in llm1.generate([prompt], sp)[0].outputs[0].logprobs[0].items()
        }
        del llm1
        report[f"{backend}_text_rms_norm_eps"] = {
            "changed": lp0 != lp1,
            "baseline": lp0,
            "overridden": lp1,
        }

    # Check MLX VLM too if cached
    os.environ["VLLM_METAL_BACKEND"] = "mlx"
    if Path(QWEN35_4BIT).exists():
        llm0 = LLM(
            model=QWEN35_4BIT,
            max_model_len=128,
            kv_cache_memory_bytes=128 * 1024 * 1024,
            enforce_eager=True,
        )
        lp0 = {
            k: round(v.logprob, 5)
            for k, v in llm0.generate(["Hello world"], sp)[0].outputs[0].logprobs[0].items()
        }
        del llm0
        llm1 = LLM(
            model=QWEN35_4BIT,
            max_model_len=128,
            kv_cache_memory_bytes=128 * 1024 * 1024,
            enforce_eager=True,
            hf_overrides={"text_config": {"rms_norm_eps": 0.5}},
        )
        lp1 = {
            k: round(v.logprob, 5)
            for k, v in llm1.generate(["Hello world"], sp)[0].outputs[0].logprobs[0].items()
        }
        del llm1
        report["mlx_vlm_rms_norm_eps"] = {
            "changed": lp0 != lp1,
            "baseline": lp0,
            "overridden": lp1,
        }

    print("REPRO_HF_OVERRIDES:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
