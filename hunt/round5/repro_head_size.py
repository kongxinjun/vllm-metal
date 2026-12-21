# SPDX-License-Identifier: Apache-2.0
"""Repro: a decoder whose head_dim has no paged-attention kernel instance
(anything outside 64/80/96/112/128/192/256/512, e.g. 32 or 48) starts cleanly,
then the first request kills EngineCore with
``Unable to load function paged_attention_..._hs32_...``.

  python hunt/round5/repro_head_size.py --head-dim 32 --out /tmp/r5/tiny_hd32
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-dim", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    cfg = Qwen3Config(
        vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=args.head_dim,
        max_position_embeddings=4096, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    Qwen3ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(args.out)
    tok.save_pretrained(args.out)

    from vllm import LLM, SamplingParams

    llm = LLM(args.out, max_model_len=512, gpu_memory_utilization=0.1)
    print("STARTED (no startup rejection)")
    out = llm.generate(["hello world"], SamplingParams(max_tokens=4, temperature=0))
    print("OK", out[0].outputs[0].token_ids)


if __name__ == "__main__":
    main()
