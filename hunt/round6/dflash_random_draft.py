# SPDX-License-Identifier: Apache-2.0
"""DFlash serving correctness with a random draft (#1451 speculators format).

A DFlash draft only proposes; under greedy decoding the verifier must make the
output identical to target-only decoding whatever the draft says. A random
one-layer draft for Qwen3-0.6B (written in the native and in the Speculators
layout, bf16 like the target) exercises proposal, verification, rejection
and draft-KV bookkeeping with near-zero acceptance, which is the path a bad
or mismatched checkpoint takes in practice.

Workloads: concurrent greedy requests of mixed lengths, shared prefixes
(prefix caching), a tiny KV pool (preemption), prompts near the context limit
(target-only fallback when a block cannot fit), and a per-batch-size width
schedule.

    python hunt/round6/dflash_random_draft.py --layout speculators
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
from mlx.utils import tree_flatten  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from vllm_metal.v1.dflash import DFlashConfig, DFlashModel  # noqa: E402

TARGET = "Qwen/Qwen3-0.6B"
LPS: list = []


def write_draft(path: Path, layout: str) -> None:
    cfg = DFlashConfig(
        hidden_size=1024, intermediate_size=1024, num_hidden_layers=1,
        num_attention_heads=16, num_key_value_heads=8, head_dim=128, vocab_size=151936,
        num_target_layers=28, max_position_embeddings=40960, block_size=16,
        mask_token_id=151669, target_layer_ids=(1, 13, 26), rms_norm_eps=1e-6,
        rope_theta=1000000.0)
    model = DFlashModel(cfg)
    model.set_dtype(mx.bfloat16)
    path.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(path / "model.safetensors"), dict(tree_flatten(model.parameters())),
                        metadata={"format": "pt"})
    raw = asdict(cfg)
    if layout == "native":
        raw.update(architectures=["DFlashDraftModel"], model_type="qwen3", torch_dtype="bfloat16", dtype="bfloat16")
        raw["dflash_config"] = {n: raw.pop(n) for n in ("mask_token_id", "target_layer_ids")}
    else:  # Speculators names hidden-state tuple indices, one past decoder indices.
        sys.path.insert(0, str(ROOT / "tests"))
        from test_dflash import _speculators_raw

        raw = _speculators_raw(cfg)
        raw["transformer_layer_config"]["torch_dtype"] = "bfloat16"
        raw["transformer_layer_config"]["layer_types"] = ["full_attention"]
        raw["transformer_layer_config"]["use_sliding_window"] = False
        raw["torch_dtype"] = raw["dtype"] = "bfloat16"
    (path / "config.json").write_text(json.dumps(raw))


def prompts(tok, n: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    text = " ".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md")))
    ids = tok.encode(text)
    shared = ids[:300]
    out = []
    for i in range(n):
        start = rng.randrange(len(ids) - 2000)
        body = ids[start:start + rng.choice([5, 40, 200, 700, 1400])]
        out.append(shared + body if i % 3 == 0 else body)
    return out


def run(args, spec: dict | None, ps, max_len: int):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    kw = dict(model=TARGET, max_model_len=max_len, gpu_memory_utilization=0.2,
              enable_prefix_caching=True, max_num_seqs=8, async_scheduling=False,
              logprobs_mode="processed_logprobs")
    if args.blocks:
        kw["num_gpu_blocks_override"] = args.blocks
    if spec:
        kw["speculative_config"] = spec
    llm = LLM(**kw)
    from vllm.sampling_params import StructuredOutputsParams

    def params(i):
        base = dict(max_tokens=args.max_tokens, ignore_eos=True)
        kind = i % 6 if args.mixed else 0
        if kind == 1:   # token constraint: not drafted
            return SamplingParams(temperature=0.0, structured_outputs=StructuredOutputsParams(
                regex="[a-z ]{1,200}"), **base)
        if kind == 2:   # penalty: not drafted
            return SamplingParams(temperature=0.0, repetition_penalty=1.2, logprobs=5, **base)
        if kind == 3:   # sample logprobs: not drafted
            return SamplingParams(temperature=0.0, logprobs=2, **base)
        if kind == 4:   # seeded sampling: not drafted, but reproducible
            return SamplingParams(temperature=0.8, top_p=0.9, seed=1234 + i, logprobs=5, **base)
        return SamplingParams(temperature=0.0, **base)

    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in ps], [params(i) for i in range(len(ps))])
    stats = {}
    try:
        for m in llm.get_metrics():
            if "spec_decode" in m.name and hasattr(m, "value"):
                stats[m.name] = m.value
    except Exception:  # noqa: BLE001 - metrics are diagnostics only
        pass
    del llm
    LPS.append([[{k: v.logprob for k, v in d.items()} for d in (o.outputs[0].logprobs or [])] for o in outs])
    return [list(o.outputs[0].token_ids) for o in outs], stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", choices=["native", "speculators"], default="speculators")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--blocks", type=int, default=0)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--schedule", default="")
    ap.add_argument("--mixed", action="store_true", help="mix non-drafted request kinds into the batch")
    args = ap.parse_args()
    import vllm_metal
    from transformers import AutoTokenizer

    print("vllm_metal from", vllm_metal.__file__, flush=True)
    draft = Path(tempfile.mkdtemp(prefix="dflash-", dir=os.environ.get("TMPDIR", "/tmp")))
    write_draft(draft, args.layout)
    tok = AutoTokenizer.from_pretrained(TARGET)
    ps = prompts(tok, args.n, 0)
    # Near the context limit: the last prompts leave less than a block of room.
    ps += [ps[1][:1] * 0 + tok.encode("x " * (args.max_len - args.max_tokens - d))[: args.max_len - args.max_tokens - d]
           for d in (1, 5, 17)]
    spec = {"method": "dflash", "model": str(draft), "num_speculative_tokens": args.k}
    if args.schedule:
        spec["num_speculative_tokens_per_batch_size"] = json.loads(args.schedule)
    base, _ = run(args, None, ps, args.max_len)
    got, stats = run(args, spec, ps, args.max_len)
    bad = [i for i, (a, b) in enumerate(zip(base, got)) if a != b]
    ref = None
    for i in bad:
        n = next(t for t, (x, y) in enumerate(zip(base[i], got[i])) if x != y)
        if LPS[0][i]:
            a, b = LPS[0][i][n], LPS[1][i][n]
            print(f"prompt {i} kind {i % 6}: div@{n} processed logprobs base run {base[i][n]}:{a.get(base[i][n])} "
                  f"{got[i][n]}:{a.get(got[i][n])} | spec run {base[i][n]}:{b.get(base[i][n])} {got[i][n]}:{b.get(got[i][n])}")
            continue
        if ref is None:
            from mlx_lm import load
            ref, _ = load(TARGET)
        logits = ref(mx.array([ps[i] + base[i][:n]]))[0, -1].astype(mx.float32)
        lp = logits - mx.logsumexp(logits)
        a, b = float(lp[base[i][n]]), float(lp[got[i][n]])
        top2 = sorted(lp.tolist(), reverse=True)[:2]
        print(f"prompt {i} (len {len(ps[i])}): first mismatch at output {n}: {base[i][n]} vs {got[i][n]}; "
              f"mlx_lm logprob {a:.3f} vs {b:.3f} (gap {abs(a - b):.3f}; mlx_lm top1-top2 {top2[0] - top2[1]:.3f})")
    print(f"{args.layout}: {len(ps) - len(bad)}/{len(ps)} identical; spec metrics {stats}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
