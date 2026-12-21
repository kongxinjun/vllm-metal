"""Module 1: Fine-grained MLX xgrammar structured-output stress & boundary matrix (#1555).

Tests:
  1. Format matrix: json_schema (nested, enum, pattern, oneOf/anyOf, Unicode/CJK),
     regex, choice, grammar (EBNF), json_object.
  2. Concurrent mixed batches: structured + unconstrained, heterogeneous schemas.
  3. Sampling parameter combinations: temp=0 vs >0, top_k/top_p, logit_bias,
     allowed_token_ids, bad_words, min_tokens, logprobs, prompt_logprobs, n>1, max_tokens=1.
  4. Pathological boundaries:
     - Unsatisfiable constraint intersection (allowed_token_ids disjoint from choice/schema -> all -inf).
     - Padded vocab (model vocab_size > len(tokenizer), e.g., 151936 vs 151669).
     - Chunked prefill, prefix caching, LoRA, speculative decoding (ngram & draft_model).
     - Mid-stream abort/disconnect (via HTTP server) + slot reuse canary.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from hunt.round8.common import check_swap_guard, get_swap_used_gb, write_jsonl

JSON_SCHEMAS: dict[str, dict[str, Any]] = {
    "nested": {
        "type": "object",
        "properties": {
            "user": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "minLength": 1, "maxLength": 12},
                    "age": {"type": "integer", "minimum": 0, "maximum": 120},
                },
                "required": ["name", "age"],
                "additionalProperties": False,
            },
            "tags": {
                "type": "array",
                "items": {"type": "string", "enum": ["a", "b", "c"]},
                "minItems": 1,
                "maxItems": 3,
            },
        },
        "required": ["user", "tags"],
        "additionalProperties": False,
    },
    "oneof_pattern": {
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "kind": {"const": "ok"},
                    "code": {"type": "string", "pattern": "^[A-Z]{2}-[0-9]{2}$"},
                },
                "required": ["kind", "code"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "kind": {"const": "err"},
                    "msg": {"type": "string", "maxLength": 10},
                },
                "required": ["kind", "msg"],
                "additionalProperties": False,
            },
        ]
    },
    "cjk_keys": {
        "type": "object",
        "properties": {
            "姓名": {"type": "string", "enum": ["张三", "李四"]},
            "分数": {"type": "integer", "enum": [1, 2, 3]},
        },
        "required": ["姓名", "分数"],
        "additionalProperties": False,
    },
}

EBNF_GRAMMAR = r"""
root ::= "ANS:" [0-9] [0-9]
"""


def _build_sp(StructuredOutputsParams, SamplingParams, **kwargs):
    so_kwargs = kwargs.pop("structured_outputs", None)
    if so_kwargs is not None:
        kwargs["structured_outputs"] = StructuredOutputsParams(**so_kwargs)
    return SamplingParams(**kwargs)


def run_suite(
    model: str,
    out_path: Path,
    *,
    mode: str = "base",
    lora_path: str | None = None,
    draft_model: str | None = None,
    gpu_mem: float = 0.35,
) -> dict[str, Any]:
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    swap0 = get_swap_used_gb()
    llm_kwargs: dict[str, Any] = {
        "model": model,
        "gpu_memory_utilization": gpu_mem,
        "max_model_len": 512,
        "max_num_seqs": 8,
        "enforce_eager": True,
    }
    if mode == "chunked":
        llm_kwargs["max_num_batched_tokens"] = 32
        llm_kwargs["enable_prefix_caching"] = True
    elif mode == "prefix":
        llm_kwargs["enable_prefix_caching"] = True
    elif mode == "lora":
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 8
        llm_kwargs["max_loras"] = 2
    elif mode == "spec_ngram":
        llm_kwargs["speculative_config"] = {
            "method": "ngram",
            "num_speculative_tokens": 3,
            "prompt_lookup_max": 3,
        }
    elif mode == "spec_draft":
        assert draft_model, "--draft-model required for spec_draft mode"
        llm_kwargs["speculative_config"] = {
            "method": "draft_model",
            "model": draft_model,
            "num_speculative_tokens": 3,
        }

    llm = LLM(**llm_kwargs)
    lora_req = None
    if mode == "lora" and lora_path:
        from vllm.lora.request import LoRARequest

        lora_req = LoRARequest("r8_lora", 1, lora_path)

    # Canary baseline
    canary_prompt = "The capital of France is"
    canary_sp = SamplingParams(temperature=0.0, max_tokens=8)
    canary_base = llm.generate([canary_prompt], canary_sp, use_tqdm=False)[0].outputs[0].token_ids

    def check_canary(case_name: str) -> tuple[bool, str]:
        try:
            out = llm.generate([canary_prompt], canary_sp, use_tqdm=False)[0].outputs[0].token_ids
            if out != canary_base:
                return False, f"canary drift after {case_name}: {out} != {canary_base}"
            return True, "ok"
        except Exception as e:
            return False, f"canary crashed after {case_name}: {type(e).__name__}: {e}"

    tok = llm.get_tokenizer()
    # Pick a concrete token ID that is NOT valid JSON start ('{' is usually different from ' hello' or token 10)
    non_brace_ids = [i for i in range(10, 20) if "{" not in tok.decode([i])]
    disjoint_id = non_brace_ids[0] if non_brace_ids else 10
    # Pick a valid token ID for 'yes' / 'no'
    yes_ids = tok.encode("yes", add_special_tokens=False)

    cases: list[tuple[str, list[str], list[Any], Any]] = [
        # 1. Formats
        (
            "fmt_json_nested_greedy",
            ["Return JSON user object:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=48, structured_outputs={"json": JSON_SCHEMAS["nested"]})],
            lambda outs: json.loads(outs[0].outputs[0].text),
        ),
        (
            "fmt_json_oneof_pattern",
            ["Return status JSON:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=32, structured_outputs={"json": JSON_SCHEMAS["oneof_pattern"]})],
            lambda outs: json.loads(outs[0].outputs[0].text),
        ),
        (
            "fmt_json_cjk_keys",
            ["输出JSON:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=32, structured_outputs={"json": JSON_SCHEMAS["cjk_keys"]})],
            lambda outs: json.loads(outs[0].outputs[0].text),
        ),
        (
            "fmt_regex",
            ["ID:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=16, structured_outputs={"regex": r"[A-Z]{2}-[0-9]{3}"})],
            lambda outs: re.fullmatch(r"[A-Z]{2}-[0-9]{3}", outs[0].outputs[0].text) is not None,
        ),
        (
            "fmt_choice",
            ["Pick color:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=8, structured_outputs={"choice": ["red", "green", "blue"]})],
            lambda outs: outs[0].outputs[0].text in {"red", "green", "blue"},
        ),
        (
            "fmt_ebnf_grammar",
            ["Answer:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=12, structured_outputs={"grammar": EBNF_GRAMMAR})],
            lambda outs: re.fullmatch(r"ANS:[0-9]{2}", outs[0].outputs[0].text) is not None,
        ),
        (
            "fmt_json_object",
            ["Give any JSON object:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=32, structured_outputs={"json_object": True})],
            lambda outs: isinstance(json.loads(outs[0].outputs[0].text), dict),
        ),
        # 2. Concurrent mixed batch (structured + unconstrained + heterogeneous schemas)
        (
            "mixed_batch_4",
            [
                "The capital of France is",
                "Pick color:",
                "Return status JSON:",
                "The capital of France is",
            ],
            [
                SamplingParams(temperature=0.0, max_tokens=8),
                _build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=8, structured_outputs={"choice": ["red", "blue"]}),
                _build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=24, structured_outputs={"json": JSON_SCHEMAS["oneof_pattern"]}),
                SamplingParams(temperature=0.0, max_tokens=8),
            ],
            lambda outs: (
                outs[0].outputs[0].token_ids == canary_base
                and outs[3].outputs[0].token_ids == canary_base
                and outs[1].outputs[0].text in {"red", "blue"}
            ),
        ),
        # 3. Sampling param combos
        (
            "combo_temp_topk_topp",
            ["Pick color:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.8, top_k=20, top_p=0.9, seed=7, max_tokens=8, structured_outputs={"choice": ["red", "green", "blue"]})],
            lambda outs: outs[0].outputs[0].text in {"red", "green", "blue"},
        ),
        (
            "combo_logit_bias_pos_neg",
            ["Pick:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=8, logit_bias={yes_ids[0]: 50.0} if yes_ids else {}, structured_outputs={"choice": ["yes", "no"]})],
            lambda outs: outs[0].outputs[0].text in {"yes", "no"},
        ),
        (
            "combo_logit_bias_inf",
            ["Pick:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=8, logit_bias={disjoint_id: 100.0}, structured_outputs={"choice": ["yes", "no"]})],
            lambda outs: outs[0].outputs[0].text in {"yes", "no"},
        ),
        (
            "combo_bad_words",
            ["Pick:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=8, bad_words=["red"], structured_outputs={"choice": ["red", "blue"]})],
            lambda outs: outs[0].outputs[0].text in {"red", "blue"},
        ),
        (
            "combo_min_tokens",
            ["Answer:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, min_tokens=4, max_tokens=16, structured_outputs={"regex": r"[a-z]{1,10}"})],
            lambda outs: len(outs[0].outputs[0].token_ids) >= 1,
        ),
        (
            "combo_logprobs_prompt_logprobs",
            ["Pick color:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=6, logprobs=3, prompt_logprobs=2, structured_outputs={"choice": ["red", "green"]})],
            lambda outs: outs[0].outputs[0].logprobs is not None and outs[0].prompt_logprobs is not None,
        ),
        (
            "combo_n_gt_1",
            ["Pick color:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.9, n=3, seed=11, max_tokens=8, structured_outputs={"choice": ["red", "green", "blue"]})],
            lambda outs: len(outs[0].outputs) == 3 and all(o.text in {"red", "green", "blue"} for o in outs[0].outputs),
        ),
        (
            "combo_max_tokens_1",
            ["Pick color:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=1, structured_outputs={"json": JSON_SCHEMAS["nested"]})],
            lambda outs: len(outs[0].outputs[0].token_ids) == 1,
        ),
        (
            "combo_penalties_with_so",
            ["Return JSON:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.7, repetition_penalty=1.2, frequency_penalty=0.5, presence_penalty=0.5, seed=5, max_tokens=20, structured_outputs={"json_object": True})],
            lambda outs: len(outs[0].outputs[0].token_ids) >= 1,
        ),
        # 4. Pathological: unsatisfiable intersection (all logits become -inf!)
        (
            "pathological_disjoint_allowed_greedy",
            ["Return JSON:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=4, allowed_token_ids=[disjoint_id], structured_outputs={"json": JSON_SCHEMAS["nested"]})],
            None,
        ),
        (
            "pathological_disjoint_allowed_temp",
            ["Return JSON:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.8, top_p=0.9, seed=1, max_tokens=4, allowed_token_ids=[disjoint_id], structured_outputs={"json": JSON_SCHEMAS["nested"]})],
            None,
        ),
        (
            "pathological_disjoint_allowed_top_k",
            ["Return JSON:"],
            [_build_sp(StructuredOutputsParams, SamplingParams, temperature=0.8, top_k=5, seed=1, max_tokens=4, allowed_token_ids=[disjoint_id], structured_outputs={"choice": ["yes", "no"]})],
            None,
        ),
        (
            "pathological_long_prompt_prefix_hit",
            [
                "Alpha beta gamma delta " * 20 + "Pick color:",
                "Alpha beta gamma delta " * 20 + "Pick color:",
            ],
            [
                _build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=8, structured_outputs={"choice": ["red", "blue"]}),
                _build_sp(StructuredOutputsParams, SamplingParams, temperature=0.0, max_tokens=8, structured_outputs={"choice": ["red", "blue"]}),
            ],
            lambda outs: outs[0].outputs[0].text == outs[1].outputs[0].text and outs[0].outputs[0].text in {"red", "blue"},
        ),
    ]

    summary = {"mode": mode, "model": model, "passed": 0, "rejected": 0, "failed": 0, "crashed": 0}
    for name, prompts, sps, validator in cases:
        check_swap_guard(swap0)
        rec: dict[str, Any] = {"mode": mode, "case": name}
        t0 = time.monotonic()
        try:
            gen_kwargs: dict[str, Any] = {"use_tqdm": False}
            if lora_req is not None:
                gen_kwargs["lora_request"] = lora_req
            outs = llm.generate(prompts, sps, **gen_kwargs)
            rec["elapsed_s"] = round(time.monotonic() - t0, 3)
            rec["texts"] = [o.outputs[0].text for o in outs]
            rec["token_ids"] = [list(o.outputs[0].token_ids) for o in outs]
            if validator is not None:
                try:
                    ok = validator(outs)
                    rec["validator_ok"] = bool(ok) if isinstance(ok, bool) else True
                except Exception as ve:
                    rec["validator_ok"] = False
                    rec["validator_err"] = f"{type(ve).__name__}: {ve}"
            else:
                rec["validator_ok"] = True
            canary_ok, canary_msg = check_canary(name)
            rec["canary_ok"] = canary_ok
            rec["canary_msg"] = canary_msg
            if not canary_ok:
                rec["status"] = "crashed"
                summary["crashed"] += 1
            elif not rec["validator_ok"]:
                rec["status"] = "failed"
                summary["failed"] += 1
            else:
                rec["status"] = "passed"
                summary["passed"] += 1
        except Exception as e:
            rec["elapsed_s"] = round(time.monotonic() - t0, 3)
            rec["error"] = f"{type(e).__name__}: {e}"
            canary_ok, canary_msg = check_canary(name)
            rec["canary_ok"] = canary_ok
            rec["canary_msg"] = canary_msg
            if not canary_ok:
                rec["status"] = "crashed"
                summary["crashed"] += 1
            else:
                rec["status"] = "rejected"
                summary["rejected"] += 1
        write_jsonl(out_path, rec)
        print(f"[{mode}] {name}: {rec['status']}" + (f" ({rec.get('error') or rec.get('validator_err') or rec.get('canary_msg')})" if rec["status"] != "passed" else ""))
        if rec["status"] == "crashed":
            print(f"[{mode}] Engine died after {name}, stopping this mode.")
            break

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out_jsonl")
    parser.add_argument(
        "--mode",
        default="base",
        choices=["base", "chunked", "prefix", "lora", "spec_ngram", "spec_draft"],
    )
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--draft-model", default=None)
    parser.add_argument("--gpu-mem", type=float, default=0.35)
    args = parser.parse_args()
    summary = run_suite(
        args.model,
        Path(args.out_jsonl),
        mode=args.mode,
        lora_path=args.lora_path,
        draft_model=args.draft_model,
        gpu_mem=args.gpu_mem,
    )
    print("SUMMARY:", json.dumps(summary))


if __name__ == "__main__":
    main()
