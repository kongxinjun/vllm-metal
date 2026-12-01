# SPDX-License-Identifier: Apache-2.0
"""Repro: a weight-tied looped model (Nanbeige 4.2) used as the draft model
(here the same checkpoint as the target, the self-check AGENTS.md suggests)
fails at startup with ``Looped model needs 44 KV cache layers (2 loops x 22
layers), got 22`` instead of a clear "unsupported" message.

  python hunt/round5/repro_looped_draft.py --model mlx-community/Nanbeige4.2-3B-OptiQ-4bit
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    from vllm import LLM, SamplingParams

    llm = LLM(
        args.model, max_model_len=2048, gpu_memory_utilization=0.4,
        speculative_config={"model": args.model, "method": "draft_model", "num_speculative_tokens": 3},
    )
    out = llm.generate(["The capital of France is"], SamplingParams(max_tokens=16, temperature=0))
    print("OK", out[0].outputs[0].text)


if __name__ == "__main__":
    main()
