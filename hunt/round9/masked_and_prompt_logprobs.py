"""Face 1: --masked-token-ids (#1591) & prompt_logprob_start (#1641) adversarial matrix."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    VENV_PYTHON,
    check_swap_guard,
    get_swap_used_gb,
    make_tiny_qwen3,
    run_isolated_subprocess,
    write_jsonl,
)

RESULTS_PATH = Path("/tmp/r9/face1_results.jsonl")
TINY_MODEL = Path("/tmp/r9/tiny_qwen3_padded")


def _run_py(code: str, *, env: dict[str, str] | None = None, timeout: int = 180) -> dict[str, Any]:
    return run_isolated_subprocess([VENV_PYTHON, "-c", code], env=env, timeout=timeout)


def _record(name: str, res: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    rec = {
        "face": 1,
        "case": name,
        "returncode": res["returncode"],
        "timed_out": res["timed_out"],
        "elapsed_s": res["elapsed_s"],
        "stdout_tail": res["stdout"][-1500:],
        "stderr_tail": res["stderr"][-1500:],
    }
    if extra:
        rec.update(extra)
    write_jsonl(RESULTS_PATH, rec)
    status = "OK" if res["returncode"] == 0 and not res["timed_out"] else f"FAIL(rc={res['returncode']},to={res['timed_out']})"
    print(f"[Face1] {name}: {status} ({res['elapsed_s']}s)")
    if status != "OK":
        print("  STDOUT:", res["stdout"][-400:].replace("\n", " | "))
        print("  STDERR:", res["stderr"][-400:].replace("\n", " | "))


def run_masked_token_ids_unit_and_edge() -> None:
    """Test --masked-token-ids edge values: negative, OOB, duplicate, padded, all-masked, EOS."""
    # 1a. Negative ID / OOB ID / duplicate / padded vocab / empty list on MLX
    edge_cases = [
        ("masked_empty", []),
        ("masked_duplicate", [10, 10, 20, 20]),
        ("masked_negative", [-1]),
        ("masked_oob_vocab", [200000]),
        ("masked_exact_vocab", [151936]),
        ("masked_padded_range", [151665, 151935]),
        ("masked_bit31", [31, 63]),
        ("masked_int32_overflow", [2**31 + 5]),
    ]
    for name, ids in edge_cases:
        code = f"""
import os, json
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM, SamplingParams
try:
    llm = LLM(
        model="{TINY_MODEL}",
        max_model_len=256,
        kv_cache_memory_bytes=64 * 1024 * 1024,
        enforce_eager=True,
        masked_token_ids={ids!r},
    )
    outs = llm.generate(["Hello world"], SamplingParams(temperature=0.0, max_tokens=8, logprobs=2))
    toks = outs[0].outputs[0].token_ids
    print("RESULT:", json.dumps({{"status": "ok", "tokens": list(toks)}}))
except Exception as e:
    print("RESULT:", json.dumps({{"status": "error", "type": type(e).__name__, "msg": str(e)[:400]}}))
"""
        _record(name, _run_py(code), {"masked_ids": ids})


def run_masked_token_ids_interactions() -> None:
    """Test --masked-token-ids with xgrammar, sampling params, prompt_logprobs, spec decode, MPS, pooling."""
    # First discover natural top-1 greedy tokens for prompt so we can mask the exact argmax!
    probe_code = f"""
import os, json
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM, SamplingParams
llm = LLM(model="{TINY_MODEL}", max_model_len=256, kv_cache_memory_bytes=64 * 1024 * 1024, enforce_eager=True)
outs = llm.generate(["The quick brown fox jumps over"], SamplingParams(temperature=0.0, max_tokens=12, logprobs=3, prompt_logprobs=2))
toks = list(outs[0].outputs[0].token_ids)
print("GREEDY_TOKS:" + json.dumps(toks))
"""
    r = _run_py(probe_code)
    _record("masked_baseline_probe", r)
    greedy_toks = [10, 20, 30]
    for line in r["stdout"].splitlines():
        if line.startswith("GREEDY_TOKS:"):
            greedy_toks = json.loads(line.split("GREEDY_TOKS:", 1)[1])
            break
    top_mask = sorted(set(greedy_toks[:3]))

    # 1b. MLX interactions: sampling combos + xgrammar + prompt_logprobs + allowed_token_ids collision
    inter_code = f"""
import os, json, math
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

masked = {top_mask!r}
llm = LLM(
    model="{TINY_MODEL}",
    max_model_len=256,
    kv_cache_memory_bytes=64 * 1024 * 1024,
    enforce_eager=True,
    masked_token_ids=masked,
)
prompt = "The quick brown fox jumps over"
tests = [
    ("greedy_skips_masked", SamplingParams(temperature=0.0, max_tokens=12, logprobs=3)),
    ("prompt_logprobs_unmasked", SamplingParams(temperature=0.0, max_tokens=6, logprobs=2, prompt_logprobs=2)),
    ("logit_bias_boost_masked", SamplingParams(temperature=0.0, max_tokens=8, logit_bias={{masked[0]: 100.0}})),
    ("allowed_only_masked_all_neginf", SamplingParams(temperature=0.0, max_tokens=4, allowed_token_ids=masked)),
    ("allowed_mixed", SamplingParams(temperature=0.0, max_tokens=8, allowed_token_ids=masked + [100, 101, 102])),
    ("penalties_min_tokens", SamplingParams(temperature=0.8, seed=42, max_tokens=10, min_tokens=5, repetition_penalty=1.2, frequency_penalty=0.5, presence_penalty=0.5)),
    ("bad_words_combo", SamplingParams(temperature=0.0, max_tokens=8, bad_words=["the", "and"])),
    ("xgrammar_json", SamplingParams(temperature=0.0, max_tokens=16, structured_outputs=StructuredOutputsParams(json={{"type": "object", "properties": {{"a": {{"type": "integer"}}}}, "required": ["a"]}}))),
    ("xgrammar_choice", SamplingParams(temperature=0.0, max_tokens=8, structured_outputs=StructuredOutputsParams(choice=["yes", "no"]))),
]
results = {{}}
for tname, sp in tests:
    try:
        outs = llm.generate([prompt], sp)
        toks = list(outs[0].outputs[0].token_ids)
        leaked = [t for t in toks if t in masked]
        plp_ok = True
        if sp.prompt_logprobs is not None:
            plps = outs[0].prompt_logprobs
            for entry in (plps or [])[1:]:
                if entry:
                    for tid, lp in entry.items():
                        if not math.isfinite(lp.logprob):
                            plp_ok = False
        results[tname] = {{"status": "ok", "tokens": toks, "leaked_masked": leaked, "plp_finite": plp_ok}}
    except Exception as e:
        results[tname] = {{"status": "error", "type": type(e).__name__, "msg": str(e)[:300]}}
print("INTER_RESULTS:" + json.dumps(results))
"""
    _record("masked_mlx_interactions", _run_py(inter_code), {"masked": top_mask})

    # 1c. Spec decode (ngram & draft_model) with --masked-token-ids (greedy AND probabilistic!)
    for method, spec_cfg in [
        ("ngram", {"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 3}),
        ("draft_model", {"model": str(TINY_MODEL), "num_speculative_tokens": 3}),
    ]:
        spec_code = f"""
import os, json
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM, SamplingParams

masked = {top_mask!r}
llm = LLM(
    model="{TINY_MODEL}",
    max_model_len=256,
    kv_cache_memory_bytes=64 * 1024 * 1024,
    enforce_eager=True,
    masked_token_ids=masked,
    speculative_config={spec_cfg!r},
)
res = {{}}
# Prompt repeats itself so ngram will propose tokens that include masked IDs if we repeat prompt
for label, sp in [
    ("greedy", SamplingParams(temperature=0.0, max_tokens=16)),
    ("prob_temp08", SamplingParams(temperature=0.8, top_p=0.95, seed=7, max_tokens=16)),
    ("logit_bias_masked", SamplingParams(temperature=0.0, max_tokens=12, logit_bias={{masked[0]: 100.0}})),
]:
    try:
        outs = llm.generate(["The quick brown fox jumps over The quick brown fox jumps over"], sp)
        toks = list(outs[0].outputs[0].token_ids)
        leaked = [t for t in toks if t in masked]
        res[label] = {{"status": "ok", "tokens": toks, "leaked": leaked}}
    except Exception as e:
        res[label] = {{"status": "error", "type": type(e).__name__, "msg": str(e)[:300]}}
print("SPEC_MASKED:" + json.dumps(res))
"""
        _record(f"masked_spec_{method}", _run_py(spec_code), {"masked": top_mask})

    # 1d. Cross-runner: PyTorch-MPS & Pooling with --masked-token-ids
    mps_code = f"""
import os, json
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_METAL_BACKEND"] = "mps"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
from vllm import LLM, SamplingParams

masked = {top_mask!r}
try:
    llm = LLM(model="{TINY_MODEL}", max_model_len=256, kv_cache_memory_bytes=64 * 1024 * 1024, enforce_eager=True, masked_token_ids=masked)
    outs = llm.generate(["The quick brown fox jumps over"], SamplingParams(temperature=0.0, max_tokens=12))
    toks = list(outs[0].outputs[0].token_ids)
    leaked = [t for t in toks if t in masked]
    # Also test negative / OOB masked_token_ids behavior on MPS
    print("MPS_MASKED:" + json.dumps({{"status": "ok", "tokens": toks, "leaked": leaked}}))
except Exception as e:
    print("MPS_MASKED:" + json.dumps({{"status": "error", "type": type(e).__name__, "msg": str(e)[:400]}}))
"""
    _record("masked_mps_runner", _run_py(mps_code))

    pool_code = """
import os, json
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM
try:
    llm = LLM(model="BAAI/bge-small-en-v1.5", runner="pooling", masked_token_ids=[1, 2])
    print("POOL_MASKED:" + json.dumps({"status": "accepted"}))
except Exception as e:
    print("POOL_MASKED:" + json.dumps({"status": "rejected", "type": type(e).__name__, "msg": str(e)[:400]}))
"""
    _record("masked_pooling_runner", _run_py(pool_code))


def run_prompt_logprob_start_matrix() -> None:
    """Test prompt_logprob_start (#1641) across edge values, prefix cache, chunked prefill, mixed batch, MPS."""
    # Edge values + prefix cache + chunked prefill on MLX and MPS
    for backend in ("mlx", "mps"):
        code = f"""
import os, json, math
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_METAL_BACKEND"] = "{backend}"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("{TINY_MODEL}", local_files_only=True)
prompt_ids = tok.encode("The quick brown fox jumps over the lazy dog. " * 4, add_special_tokens=False)[:40]
prompt_len = len(prompt_ids)
prompt_inp = {{"prompt_token_ids": prompt_ids}}

# 1. Reference without prefix caching, start=0, large budget
llm_ref = LLM(
    model="{TINY_MODEL}",
    max_model_len=256,
    max_num_batched_tokens=256,
    kv_cache_memory_bytes=64 * 1024 * 1024,
    enable_prefix_caching=False,
    enforce_eager=True,
)
ref_out = llm_ref.generate([prompt_inp], SamplingParams(temperature=0.0, max_tokens=2, prompt_logprobs=2))[0]
ref_plps = ref_out.prompt_logprobs
del llm_ref

# 2. Chunked prefill + prefix caching enabled, max_num_batched_tokens=16
llm = LLM(
    model="{TINY_MODEL}",
    max_model_len=256,
    max_num_batched_tokens=16,
    kv_cache_memory_bytes=64 * 1024 * 1024,
    enable_prefix_caching=True,
    enforce_eager=True,
)
# Warm up prefix cache with the full prompt
_ = llm.generate([prompt_inp], SamplingParams(temperature=0.0, max_tokens=1))

starts = [0, 1, 15, 16, 17, 31, 32, 38, 39, 40, 45, -1, 10**9]
report = {{}}
for s in starts:
    try:
        sp = SamplingParams(temperature=0.0, max_tokens=2, prompt_logprobs=2, prompt_logprob_start=s)
        out = llm.generate([prompt_inp], sp)[0]
        plps = out.prompt_logprobs
        mismatches = []
        if plps is None:
            report[str(s)] = {{"status": "ok", "plps_is_none": True, "len": 0}}
            continue
        if len(plps) != prompt_len:
            mismatches.append(f"len={{len(plps)}}!=prompt_len={{prompt_len}}")
        else:
            for idx in range(prompt_len):
                if idx <= s:
                    if plps[idx] is not None:
                        mismatches.append(f"pos {{idx}} expected None got non-None")
                else:
                    if plps[idx] is None:
                        mismatches.append(f"pos {{idx}} expected dict got None")
                    else:
                        ref_d = ref_plps[idx]
                        got_d = plps[idx]
                        tid = prompt_ids[idx]
                        if tid not in got_d or tid not in ref_d:
                            mismatches.append(f"pos {{idx}} missing target {{tid}}")
                        else:
                            diff = abs(got_d[tid].logprob - ref_d[tid].logprob)
                            if diff > 1e-2 or got_d[tid].rank != ref_d[tid].rank:
                                mismatches.append(f"pos {{idx}} diff={{diff:.4f}} rank={{got_d[tid].rank}} vs {{ref_d[tid].rank}}")
        report[str(s)] = {{"status": "ok", "len": len(plps), "mismatches": mismatches[:5], "mismatch_count": len(mismatches)}}
    except Exception as e:
        report[str(s)] = {{"status": "error", "type": type(e).__name__, "msg": str(e)[:300]}}

# 3. Mixed batch with different prompt_logprob_start values + one without prompt_logprobs
try:
    mixed_prompts = [prompt_inp, prompt_inp, prompt_inp, prompt_inp]
    mixed_sps = [
        SamplingParams(temperature=0.0, max_tokens=4, prompt_logprobs=2, prompt_logprob_start=0),
        SamplingParams(temperature=0.0, max_tokens=4, prompt_logprobs=2, prompt_logprob_start=16),
        SamplingParams(temperature=0.0, max_tokens=4, prompt_logprobs=0, prompt_logprob_start=35),
        SamplingParams(temperature=0.0, max_tokens=4),
    ]
    m_outs = llm.generate(mixed_prompts, mixed_sps)
    report["mixed_batch"] = {{
        "status": "ok",
        "lens": [len(o.prompt_logprobs) if o.prompt_logprobs is not None else None for o in m_outs],
        "non_none_counts": [sum(1 for x in o.prompt_logprobs if x is not None) if o.prompt_logprobs is not None else None for o in m_outs],
    }}
except Exception as e:
    report["mixed_batch"] = {{"status": "error", "type": type(e).__name__, "msg": str(e)[:300]}}

print("PLP_START_REPORT:" + json.dumps(report))
"""
        _record(f"prompt_logprob_start_{backend}", _run_py(code, timeout=240))


def main() -> None:
    baseline_swap = get_swap_used_gb()
    make_tiny_qwen3(TINY_MODEL, vocab_size=151936)
    run_masked_token_ids_unit_and_edge()
    check_swap_guard(baseline_swap)
    run_masked_token_ids_interactions()
    check_swap_guard(baseline_swap)
    run_prompt_logprob_start_matrix()
    check_swap_guard(baseline_swap)
    print(f"Face 1 complete. Results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
