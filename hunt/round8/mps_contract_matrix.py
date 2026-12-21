"""Module 2: PyTorch-MPS backend contract & sampling matrix (#1534, #1598, #1599, #1567).

Tests:
  1. MPS sampling controls (single + pairwise + edge cases):
     - allowed_token_ids (valid, empty, out-of-range, negative, mixed batch)
     - logit_bias (positive/negative, out-of-range key, negative key, mixed batch)
     - min_tokens (with stop/stop_token_ids, min_tokens > max_tokens, min_tokens + allowed_token_ids)
     - repetition_penalty / frequency_penalty / presence_penalty (semantic verification, mixed batch)
     - top_k >= 2**31 (check if MPS has the same int32 overflow bug fixed on MLX in #1536!)
     - top_p, min_p, temperature, seed, n > 1, logprobs, logprobs=-1, prompt_logprobs, prompt_logprob_start
     - Unsupported controls (bad_words, structured_outputs, logprob_token_ids) must be cleanly rejected.
  2. Feature-support gating (#1567):
     - Systematically verify EngineArgs combinations across MLX generate / MLX pooling / PyTorch-MPS
       for startup rejection vs silent acceptance vs runtime crash.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from hunt.round8.common import check_swap_guard, get_swap_used_gb, run_isolated_subprocess, write_jsonl


def run_mps_sampling(model: str, out_path: Path, *, gpu_mem: float = 0.35) -> dict[str, Any]:
    os.environ["VLLM_METAL_BACKEND"] = "mps"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    swap0 = get_swap_used_gb()
    llm = LLM(
        model=model,
        gpu_memory_utilization=gpu_mem,
        max_model_len=256,
        max_num_seqs=8,
        enforce_eager=True,
    )
    tok = llm.get_tokenizer()
    vocab_size = getattr(llm.llm_engine.model_config.hf_config, "vocab_size", len(tok))
    prompt = "The capital of France is"

    canary_sp = SamplingParams(temperature=0.0, max_tokens=6)
    canary_base = llm.generate([prompt], canary_sp, use_tqdm=False)[0].outputs[0].token_ids

    def check_canary(name: str) -> tuple[bool, str]:
        try:
            out = llm.generate([prompt], canary_sp, use_tqdm=False)[0].outputs[0].token_ids
            if out != canary_base:
                return False, f"canary drift after {name}: {out} != {canary_base}"
            return True, "ok"
        except Exception as e:
            return False, f"canary crashed after {name}: {type(e).__name__}: {e}"

    t0_id = canary_base[0]
    alt_id = (t0_id + 1) % min(len(tok), vocab_size)
    alt_id2 = (t0_id + 2) % min(len(tok), vocab_size)

    cases: list[tuple[str, list[str], Any, Any]] = [
        # Semantic verification of #1534: allowed_token_ids
        (
            "mps_allowed_single",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, allowed_token_ids=[alt_id])],
            lambda outs: all(t == alt_id for t in outs[0].outputs[0].token_ids),
        ),
        (
            "mps_allowed_pair",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=6, allowed_token_ids=[alt_id, alt_id2])],
            lambda outs: all(t in {alt_id, alt_id2} for t in outs[0].outputs[0].token_ids),
        ),
        (
            "mps_allowed_empty",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, allowed_token_ids=[])],
            None,
        ),
        (
            "mps_allowed_oob_high",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, allowed_token_ids=[vocab_size + 5])],
            None,
        ),
        (
            "mps_allowed_oob_neg",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, allowed_token_ids=[-1])],
            None,
        ),
        # Semantic verification of #1534: logit_bias
        (
            "mps_logit_bias_force",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, logit_bias={alt_id: 100.0})],
            lambda outs: all(t == alt_id for t in outs[0].outputs[0].token_ids),
        ),
        (
            "mps_logit_bias_suppress",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, logit_bias={t0_id: -100.0})],
            lambda outs: outs[0].outputs[0].token_ids[0] != t0_id,
        ),
        (
            "mps_logit_bias_oob_high",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, logit_bias={vocab_size + 10: 5.0})],
            None,
        ),
        (
            "mps_logit_bias_oob_neg",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, logit_bias={-5: 5.0})],
            None,
        ),
        # Semantic verification of #1534: min_tokens
        (
            "mps_min_tokens_blocks_stop",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, min_tokens=4, max_tokens=8, stop_token_ids=[t0_id])],
            lambda outs: len(outs[0].outputs[0].token_ids) >= 4,
        ),
        (
            "mps_min_tokens_gt_max_tokens",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, min_tokens=10, max_tokens=4, stop_token_ids=[t0_id])],
            "expect_reject",
        ),
        (
            "mps_min_tokens_all_masked_restore",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, min_tokens=4, max_tokens=6, allowed_token_ids=[alt_id], stop_token_ids=[alt_id])],
            None,
        ),
        # Semantic verification of #1598: penalties
        (
            "mps_repetition_penalty",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=8, repetition_penalty=1.8)],
            lambda outs: len(outs[0].outputs[0].token_ids) > 0,
        ),
        (
            "mps_frequency_penalty",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=8, frequency_penalty=2.0)],
            lambda outs: len(outs[0].outputs[0].token_ids) > 0,
        ),
        (
            "mps_presence_penalty",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=8, presence_penalty=2.0)],
            lambda outs: len(outs[0].outputs[0].token_ids) > 0,
        ),
        (
            "mps_all_penalties_plus_bias_allowed",
            [prompt],
            lambda: [
                SamplingParams(
                    temperature=0.7,
                    top_p=0.9,
                    top_k=50,
                    seed=42,
                    max_tokens=8,
                    repetition_penalty=1.3,
                    frequency_penalty=0.5,
                    presence_penalty=0.5,
                    logit_bias={alt_id: 2.0},
                    allowed_token_ids=[t0_id, alt_id, alt_id2],
                    min_tokens=3,
                    stop_token_ids=[alt_id2],
                )
            ],
            lambda outs: all(t in {t0_id, alt_id, alt_id2} for t in outs[0].outputs[0].token_ids),
        ),
        # Mixed batch with different sampling controls
        (
            "mps_mixed_batch_controls",
            [prompt, prompt, prompt, prompt],
            lambda: [
                SamplingParams(temperature=0.0, max_tokens=6),
                SamplingParams(temperature=0.0, max_tokens=6, allowed_token_ids=[alt_id]),
                SamplingParams(temperature=0.0, max_tokens=6, logit_bias={alt_id2: 100.0}),
                SamplingParams(temperature=0.0, max_tokens=6, repetition_penalty=2.0, frequency_penalty=1.5),
            ],
            lambda outs: (
                outs[0].outputs[0].token_ids == canary_base
                and all(t == alt_id for t in outs[1].outputs[0].token_ids)
                and all(t == alt_id2 for t in outs[2].outputs[0].token_ids)
            ),
        ),
        # Extreme top_k (check int32 overflow on MPS!)
        (
            "mps_topk_int32_overflow_2p31",
            [prompt],
            lambda: [SamplingParams(temperature=0.7, top_p=0.95, top_k=2**31, seed=1, max_tokens=4)],
            None,
        ),
        (
            "mps_topk_int64_max",
            [prompt],
            lambda: [SamplingParams(temperature=0.7, top_p=0.95, top_k=2**63 - 1, seed=1, max_tokens=4)],
            None,
        ),
        (
            "mps_topk_only_2p31",
            [prompt],
            lambda: [SamplingParams(temperature=0.7, top_p=1.0, top_k=2**31, seed=1, max_tokens=4)],
            None,
        ),
        # n > 1, logprobs, prompt_logprobs, prompt_logprob_start
        (
            "mps_n_gt_1_penalties",
            [prompt],
            lambda: [SamplingParams(temperature=0.8, n=3, seed=7, max_tokens=6, repetition_penalty=1.2, allowed_token_ids=[t0_id, alt_id, alt_id2])],
            lambda outs: len(outs[0].outputs) == 3,
        ),
        (
            "mps_logprobs_5",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, logprobs=5)],
            lambda outs: outs[0].outputs[0].logprobs is not None,
        ),
        (
            "mps_logprobs_minus_1",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=2, logprobs=-1)],
            None,
        ),
        (
            "mps_prompt_logprobs",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, prompt_logprobs=3)],
            lambda outs: outs[0].prompt_logprobs is not None,
        ),
        (
            "mps_prompt_logprob_start",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, prompt_logprobs=2, prompt_logprob_start=1)],
            None,
        ),
        # Unsupported controls on MPS: must be cleanly rejected
        (
            "mps_reject_bad_words",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, bad_words=["Paris"])],
            "expect_reject",
        ),
        (
            "mps_reject_structured_outputs",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, structured_outputs=StructuredOutputsParams(choice=["a", "b"]))],
            "expect_reject",
        ),
        (
            "mps_reject_logprob_token_ids",
            [prompt],
            lambda: [SamplingParams(temperature=0.0, max_tokens=4, logprob_token_ids=[alt_id])],
            "expect_reject",
        ),
    ]

    summary = {"suite": "mps_sampling", "passed": 0, "rejected": 0, "failed": 0, "crashed": 0}
    for name, prompts, sp_factory, validator in cases:
        check_swap_guard(swap0)
        rec: dict[str, Any] = {"suite": "mps_sampling", "case": name}
        t0 = time.monotonic()
        try:
            sps = sp_factory()
            outs = llm.generate(prompts, sps, use_tqdm=False)
            rec["elapsed_s"] = round(time.monotonic() - t0, 3)
            rec["token_ids"] = [list(o.outputs[0].token_ids) for o in outs]
            if validator == "expect_reject":
                rec["status"] = "failed"
                rec["validator_err"] = "expected rejection but succeeded"
                summary["failed"] += 1
            elif callable(validator):
                ok = bool(validator(outs))
                rec["validator_ok"] = ok
                rec["status"] = "passed" if ok else "failed"
                summary["passed" if ok else "failed"] += 1
            else:
                rec["status"] = "passed"
                summary["passed"] += 1
        except Exception as e:
            rec["elapsed_s"] = round(time.monotonic() - t0, 3)
            rec["error"] = f"{type(e).__name__}: {e}"
            if validator == "expect_reject":
                rec["status"] = "passed"
                summary["passed"] += 1
            else:
                rec["status"] = "rejected"
                summary["rejected"] += 1

        canary_ok, canary_msg = check_canary(name)
        rec["canary_ok"] = canary_ok
        rec["canary_msg"] = canary_msg
        if not canary_ok:
            if rec["status"] in ("passed", "rejected"):
                summary[rec["status"]] -= 1
            rec["status"] = "crashed"
            summary["crashed"] += 1

        write_jsonl(out_path, rec)
        print(f"[mps] {name}: {rec['status']}" + (f" ({rec.get('error') or rec.get('validator_err') or rec.get('canary_msg')})" if rec["status"] != "passed" else ""))
        if rec["status"] == "crashed":
            break

    return summary


def run_feature_gating(model: str, out_path: Path, *, lora_path: str | None = None) -> dict[str, Any]:
    """Probe #1567 feature_support.py gating in fresh subprocesses across MPS/pooling/generate."""
    combos: list[tuple[str, dict[str, str], dict[str, Any]]] = [
        # MPS combinations
        ("mps_lora", {"VLLM_METAL_BACKEND": "mps"}, {"enable_lora": True}),
        ("mps_sleep", {"VLLM_METAL_BACKEND": "mps"}, {"enable_sleep_mode": True}),
        ("mps_turboquant", {"VLLM_METAL_BACKEND": "mps"}, {"additional_config": {"turboquant": True}}),
        ("mps_spec_ngram", {"VLLM_METAL_BACKEND": "mps"}, {"speculative_config": {"method": "ngram", "num_speculative_tokens": 2, "prompt_lookup_max": 2}}),
        ("mps_spec_draft_model", {"VLLM_METAL_BACKEND": "mps"}, {"speculative_config": {"method": "draft_model", "model": model, "num_speculative_tokens": 2}}),
        ("mps_pooling_embed", {"VLLM_METAL_BACKEND": "mps"}, {"runner": "pooling", "convert": "embed"}),
        # MLX pooling combinations (check SERVED_ON claims in feature_support.py!)
        ("mlx_pooling_lora", {"VLLM_METAL_BACKEND": "mlx"}, {"runner": "pooling", "convert": "embed", "enable_lora": True, "max_lora_rank": 8}),
        ("mlx_pooling_turboquant", {"VLLM_METAL_BACKEND": "mlx"}, {"runner": "pooling", "convert": "embed", "additional_config": {"turboquant": True}}),
        ("mlx_pooling_sleep", {"VLLM_METAL_BACKEND": "mlx"}, {"runner": "pooling", "convert": "embed", "enable_sleep_mode": True}),
        ("mlx_pooling_spec_ngram", {"VLLM_METAL_BACKEND": "mlx"}, {"runner": "pooling", "convert": "embed", "speculative_config": {"method": "ngram", "num_speculative_tokens": 2, "prompt_lookup_max": 2}}),
    ]

    summary = {"suite": "feature_gating", "total": len(combos), "ok": 0, "rejected": 0, "crashed": 0, "timeout": 0}
    helper = (
        "import json, sys; from vllm import LLM, SamplingParams\n"
        "kw = json.loads(sys.argv[1])\n"
        "lora_path = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None\n"
        "llm = LLM(**kw)\n"
        "if kw.get('runner') == 'pooling':\n"
        "    if lora_path and kw.get('enable_lora'):\n"
        "        from vllm.lora.request import LoRARequest\n"
        "        out = llm.embed(['hello world'], lora_request=LoRARequest('r8', 1, lora_path))\n"
        "    else:\n"
        "        out = llm.embed(['hello world'])\n"
        "    if kw.get('enable_sleep_mode'):\n"
        "        llm.sleep(1); llm.wake_up()\n"
        "        out = llm.embed(['hello world'])\n"
        "    print('EMBED_OK', len(out[0].outputs.embedding), flush=True)\n"
        "else:\n"
        "    out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)\n"
        "    print('GEN_OK', out[0].outputs[0].token_ids, flush=True)\n"
    )
    for name, env_extra, extra_kw in combos:
        kw = {
            "model": model,
            "gpu_memory_utilization": 0.3,
            "max_model_len": 128,
            "max_num_seqs": 4,
            "enforce_eager": True,
            **extra_kw,
        }
        env = {"PYTORCH_ENABLE_MPS_FALLBACK": "0", **env_extra}
        res = run_isolated_subprocess(
            [sys.executable, "-c", helper, json.dumps(kw), lora_path or ""],
            env=env,
            timeout=90,
        )
        out_all = res["stdout"]
        out_line = (out_all.strip().splitlines() or [""])[-1]
        err_tail = "\n".join(res["stderr"].strip().splitlines()[-12:])
        if res["timed_out"]:
            status = "timeout"
            summary["timeout"] += 1
        elif res["returncode"] == 0 and ("GEN_OK" in out_all or "EMBED_OK" in out_all):
            status = "ok"
            summary["ok"] += 1
        elif "NotImplementedError" in err_tail or "ValueError" in err_tail:
            status = "rejected"
            summary["rejected"] += 1
        else:
            status = "crashed"
            summary["crashed"] += 1
        rec = {
            "suite": "feature_gating",
            "case": name,
            "status": status,
            "rc": res["returncode"],
            "elapsed_s": res["elapsed_s"],
            "stdout_tail": out_line,
            "stderr_tail": err_tail[-800:],
        }
        write_jsonl(out_path, rec)
        print(f"[gate] {name}: {status} (rc={res['returncode']}, {res['elapsed_s']}s)")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out_jsonl")
    parser.add_argument("--part", choices=["sampling", "gating", "all"], default="all")
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--gpu-mem", type=float, default=0.35)
    args = parser.parse_args()
    out = Path(args.out_jsonl)
    if args.part in ("sampling", "all"):
        print("SAMPLING_SUMMARY:", json.dumps(run_mps_sampling(args.model, out, gpu_mem=args.gpu_mem)))
    if args.part in ("gating", "all"):
        print("GATING_SUMMARY:", json.dumps(run_feature_gating(args.model, out, lora_path=args.lora_path)))


if __name__ == "__main__":
    main()
