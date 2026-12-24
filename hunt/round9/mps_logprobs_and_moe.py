"""Face 2: PyTorch-MPS MRv2 logprobs (#1355) & unquantized MoE grouped_mm (#1660/#1665/#1667) matrix."""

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
    make_tiny_qwen3_moe,
    run_isolated_subprocess,
    write_jsonl,
)

RESULTS_PATH = Path("/tmp/r9/face2_results.jsonl")
TINY_DENSE = Path("/tmp/r9/tiny_qwen3_padded")
TINY_MOE_BF16 = Path("/tmp/r9/tiny_qwen3_moe_bf16")
TINY_MOE_FP16 = Path("/tmp/r9/tiny_qwen3_moe_fp16")
TINY_MOE_FP32 = Path("/tmp/r9/tiny_qwen3_moe_fp32")


def _run_py(code: str, *, env: dict[str, str] | None = None, timeout: int = 240) -> dict[str, Any]:
    e = {
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_METAL_BACKEND": "mps",
        "PYTORCH_ENABLE_MPS_FALLBACK": "0",
    }
    if env:
        e.update(env)
    return run_isolated_subprocess([VENV_PYTHON, "-c", code], env=e, timeout=timeout)


def _record(name: str, res: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    rec = {
        "face": 2,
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
    print(f"[Face2] {name}: {status} ({res['elapsed_s']}s)")
    if status != "OK":
        print("  STDOUT:", res["stdout"][-400:].replace("\n", " | "))
        print("  STDERR:", res["stderr"][-400:].replace("\n", " | "))


def run_mps_mrv2_logprobs_unit_and_e2e() -> None:
    """Test MPS MRv2 logprobs (#1355): compute_token_logprobs, ranks, and full engine matrix."""
    # 2a. Direct unit parity vs FP64 reference for compute_token_logprobs & ranks
    unit_code = """
import json, torch
from vllm_metal.pytorch_backend import sampling

results = {}
for dtype_name, dt in [("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32)]:
    for rows, vocab in [(0, 1024), (1, 1024), (17, 151936), (64, 151936)]:
        key = f"{dtype_name}_{rows}x{vocab}"
        try:
            torch.manual_seed(42)
            logits = torch.randn((rows, vocab), device="mps", dtype=dt)
            if rows > 0:
                tok_ids = torch.randint(0, vocab, (rows, 6), device="mps", dtype=torch.int32)
            else:
                tok_ids = torch.empty((0, 6), device="mps", dtype=torch.int32)
            got = sampling.compute_token_logprobs(logits, tok_ids)
            ref = logits.cpu().double().log_softmax(-1).gather(-1, tok_ids.cpu().long()).float()
            max_err = (got.cpu() - ref).abs().max().item() if rows > 0 else 0.0

            # ranks check
            r_out = torch.empty((rows,), device="mps", dtype=torch.int64)
            if rows > 0:
                sampling.ranks(r_out, logits, logits.stride(0), tok_ids[:, 0], vocab, 8192)
                sel = logits.cpu().gather(-1, tok_ids[:, 0].cpu().long()[:, None])
                r_ref = (logits.cpu() >= sel).sum(-1)
                rank_ok = bool(torch.equal(r_out.cpu(), r_ref))
            else:
                sampling.ranks(r_out, logits, logits.stride(0), tok_ids[:, 0], vocab, 8192)
                rank_ok = True
            results[key] = {"status": "ok", "max_err": max_err, "rank_ok": rank_ok}
        except Exception as e:
            results[key] = {"status": "error", "type": type(e).__name__, "msg": str(e)[:300]}

# Test non-contiguous / sliced logits and ties / -inf logits
try:
    logits_base = torch.randn((8, 256), device="mps", dtype=torch.bfloat16)
    logits_slice = logits_base[:, :200]  # non-contiguous!
    tok_ids = torch.randint(0, 200, (8, 3), device="mps", dtype=torch.int32)
    got = sampling.compute_token_logprobs(logits_slice, tok_ids)
    r_out = torch.empty((8,), device="mps", dtype=torch.int64)
    sampling.ranks(r_out, logits_slice, logits_slice.stride(0), tok_ids[:, 0], 200, 8192)
    results["non_contiguous"] = {"status": "ok", "finite": bool(torch.isfinite(got).all())}
except Exception as e:
    results["non_contiguous"] = {"status": "error", "type": type(e).__name__, "msg": str(e)[:300]}

print("MPS_LOGPROB_UNIT:" + json.dumps(results))
"""
    _record("mps_logprobs_unit", _run_py(unit_code))

    # 2b. Full MPS engine logprobs matrix: logprobs 0/1/5/20, prompt_logprobs 0/1/5,
    # n>1, temp=0 & >0, top_k/top_p/min_p, penalties, logit_bias, allowed_token_ids,
    # mixed batch, chunked prefill, prefix cache, raw_logits / processed_logprobs
    e2e_code = f"""
import json, math
from vllm import LLM, SamplingParams

llm = LLM(
    model="{TINY_DENSE}",
    max_model_len=256,
    max_num_batched_tokens=32,
    kv_cache_memory_bytes=64 * 1024 * 1024,
    enable_prefix_caching=True,
    enforce_eager=True,
    max_logprobs=20,
)
prompt = "The quick brown fox jumps over the lazy dog. " * 3
cases = [
    ("lp0", SamplingParams(temperature=0.0, max_tokens=6, logprobs=0)),
    ("lp1", SamplingParams(temperature=0.0, max_tokens=6, logprobs=1)),
    ("lp5", SamplingParams(temperature=0.0, max_tokens=6, logprobs=5)),
    ("lp20", SamplingParams(temperature=0.0, max_tokens=6, logprobs=20)),
    ("plp0", SamplingParams(temperature=0.0, max_tokens=4, prompt_logprobs=0)),
    ("plp5", SamplingParams(temperature=0.0, max_tokens=4, prompt_logprobs=5)),
    ("n3_lp5", SamplingParams(temperature=0.8, seed=42, n=3, max_tokens=6, logprobs=5, prompt_logprobs=2)),
    ("filters_penalties", SamplingParams(temperature=0.7, top_k=20, top_p=0.9, min_p=0.05, repetition_penalty=1.15, frequency_penalty=0.3, presence_penalty=0.3, seed=7, max_tokens=8, logprobs=5)),
    ("logit_bias_allowed", SamplingParams(temperature=0.0, max_tokens=6, logprobs=5, logit_bias={{100: 5.0}}, allowed_token_ids=[100, 101, 102, 103, 104, 105])),
]
results = {{}}
for cname, sp in cases:
    try:
        outs = llm.generate([prompt], sp)
        o0 = outs[0].outputs[0]
        lps_ok = True
        if sp.logprobs is not None:
            for step_lp in o0.logprobs:
                for tid, lp in step_lp.items():
                    if not (math.isfinite(lp.logprob) or lp.logprob == float("-inf")):
                        lps_ok = False
        results[cname] = {{"status": "ok", "n_out": len(outs[0].outputs), "toks": len(o0.token_ids), "lps_ok": lps_ok}}
    except Exception as e:
        results[cname] = {{"status": "error", "type": type(e).__name__, "msg": str(e)[:300]}}

# Mixed batch with different prompt_logprobs k values and one disabled
try:
    m_outs = llm.generate(
        [prompt, prompt, prompt, "Hello"],
        [
            SamplingParams(temperature=0.0, max_tokens=4, logprobs=5, prompt_logprobs=5),
            SamplingParams(temperature=0.0, max_tokens=4, logprobs=1, prompt_logprobs=0),
            SamplingParams(temperature=0.0, max_tokens=4, logprobs=0),
            SamplingParams(temperature=0.0, max_tokens=4),
        ],
    )
    results["mixed_batch"] = {{"status": "ok", "n": len(m_outs)}}
except Exception as e:
    results["mixed_batch"] = {{"status": "error", "type": type(e).__name__, "msg": str(e)[:300]}}

print("MPS_LOGPROB_E2E:" + json.dumps(results))
"""
    _record("mps_logprobs_e2e", _run_py(e2e_code))


def run_mps_moe_grouped_mm_matrix() -> None:
    """Test MPS unquantized MoE grouped_mm (#1660/#1665/#1667): extreme routing, dtypes, apply_router_weight_on_input."""
    # 2c. Direct MPSExperts.apply kernel stress test vs FP64 reference!
    kernel_code = """
import json, torch
import torch.nn.functional as F
from vllm_metal.pytorch_backend.moe import MPSExperts, topk_softmax

def ref_moe(hidden, w1, w2, topk_weights, topk_ids, b1=None, b2=None, apply_router_weight_on_input=False):
    T, H = hidden.shape
    E, two_I, _ = w1.shape
    I = two_I // 2
    out = torch.zeros((T, H), dtype=torch.float64)
    h64 = hidden.cpu().double()
    w1_64 = w1.cpu().double()
    w2_64 = w2.cpu().double()
    tw64 = topk_weights.cpu().double()
    ids = topk_ids.cpu().long()
    for t in range(T):
        for k in range(ids.shape[1]):
            e = ids[t, k].item()
            x = h64[t]
            if apply_router_weight_on_input:
                x = x * tw64[t, k]
            y1 = x @ w1_64[e].T
            if b1 is not None:
                y1 = y1 + b1.cpu().double()[e]
            gate, up = y1[:I], y1[I:]
            y2 = (F.silu(gate) * up) @ w2_64[e].T
            if b2 is not None:
                y2 = y2 + b2.cpu().double()[e]
            if not apply_router_weight_on_input:
                y2 = y2 * tw64[t, k]
            out[t] += y2
    return out

experts = MPSExperts.__new__(MPSExperts)
class _DummyMoEConfig:
    pass
results = {}

test_configs = [
    ("bf16_normal_b1", torch.bfloat16, 1, 8, 2, 128, 64, "normal", False, False),
    ("bf16_all_exp0", torch.bfloat16, 16, 8, 2, 128, 64, "all_zero", False, False),
    ("bf16_all_last_exp", torch.bfloat16, 16, 8, 2, 128, 64, "all_last", False, False),
    ("bf16_middle_empty", torch.bfloat16, 16, 8, 2, 128, 64, "ends_only", False, False),
    ("bf16_with_bias", torch.bfloat16, 8, 8, 2, 128, 64, "normal", True, False),
    ("bf16_router_on_input", torch.bfloat16, 8, 8, 1, 128, 64, "normal", False, True),
    ("fp16_normal", torch.float16, 8, 8, 2, 128, 64, "normal", False, False),
    ("fp32_normal", torch.float32, 8, 8, 2, 128, 64, "normal", False, False),
    ("bf16_t0_empty", torch.bfloat16, 0, 8, 2, 128, 64, "normal", False, False),
]

for name, dt, T, E, topk, H, I, mode, with_bias, on_input in test_configs:
    try:
        torch.manual_seed(42)
        hidden = torch.randn((T, H), device="mps", dtype=dt) * 0.2
        w1 = torch.randn((E, 2 * I, H), device="mps", dtype=dt) * 0.1
        w2 = torch.randn((E, H, I), device="mps", dtype=dt) * 0.1
        b1 = torch.randn((E, 2 * I), device="mps", dtype=dt) * 0.05 if with_bias else None
        b2 = torch.randn((E, H), device="mps", dtype=dt) * 0.05 if with_bias else None
        cfg = _DummyMoEConfig()
        cfg.w1_bias = b1
        cfg.w2_bias = b2
        experts.moe_config = cfg

        if T == 0:
            topk_ids = torch.empty((0, topk), device="mps", dtype=torch.int32)
            topk_weights = torch.empty((0, topk), device="mps", dtype=torch.float32)
        elif mode == "all_zero":
            topk_ids = torch.zeros((T, topk), device="mps", dtype=torch.int32)
            topk_weights = torch.full((T, topk), 1.0 / topk, device="mps", dtype=torch.float32)
        elif mode == "all_last":
            topk_ids = torch.full((T, topk), E - 1, device="mps", dtype=torch.int32)
            topk_weights = torch.full((T, topk), 1.0 / topk, device="mps", dtype=torch.float32)
        elif mode == "ends_only":
            topk_ids = torch.stack([torch.zeros(T, dtype=torch.int32), torch.full((T,), E - 1, dtype=torch.int32)], dim=1).to("mps")
            topk_weights = torch.full((T, topk), 0.5, device="mps", dtype=torch.float32)
        else:
            gating = torch.randn((T, E), device="mps", dtype=dt)
            topk_weights = torch.empty((T, topk), device="mps", dtype=torch.float32)
            topk_ids = torch.empty((T, topk), device="mps", dtype=torch.int32)
            topk_softmax(topk_weights, topk_ids, None, gating, renormalize=True)

        out = torch.empty((T, H), device="mps", dtype=dt)
        experts.apply(
            out, hidden, w1, w2, topk_weights, topk_ids,
            None, E, None, None, None, None, None, None,
            apply_router_weight_on_input=on_input,
        )
        torch.mps.synchronize()
        ref = ref_moe(hidden, w1, w2, topk_weights, topk_ids, b1=b1, b2=b2, apply_router_weight_on_input=on_input)
        max_err = (out.cpu().double() - ref).abs().max().item() if T > 0 else 0.0
        rel_err = max_err / max(ref.abs().max().item(), 1e-6) if T > 0 else 0.0
        results[name] = {"status": "ok", "max_err": round(max_err, 6), "rel_err": round(rel_err, 6)}
    except Exception as e:
        results[name] = {"status": "error", "type": type(e).__name__, "msg": str(e)[:300]}

print("MPS_MOE_KERNEL:" + json.dumps(results))
"""
    _record("mps_moe_kernel_parity", _run_py(kernel_code))

    # 2d. Full engine E2E on tiny Qwen3MoE (bf16, fp16, fp32) on MPS!
    for label, mdir, dtype in [
        ("bf16", TINY_MOE_BF16, "bfloat16"),
        ("fp16", TINY_MOE_FP16, "float16"),
        ("fp32", TINY_MOE_FP32, "float32"),
    ]:
        e2e_moe = f"""
import json
from vllm import LLM, SamplingParams
try:
    llm = LLM(
        model="{mdir}",
        dtype="{dtype}",
        max_model_len=128,
        max_num_batched_tokens=32,
        kv_cache_memory_bytes=64 * 1024 * 1024,
        enforce_eager=True,
    )
    outs = llm.generate(["Hello world, this is a test of MoE.", "Another prompt"], SamplingParams(temperature=0.0, max_tokens=8))
    print("MPS_MOE_E2E:" + json.dumps({{"status": "ok", "tokens": [list(o.outputs[0].token_ids) for o in outs]}}))
except Exception as e:
    print("MPS_MOE_E2E:" + json.dumps({{"status": "error", "type": type(e).__name__, "msg": str(e)[:400]}}))
"""
        _record(f"mps_moe_e2e_{label}", _run_py(e2e_moe))


def main() -> None:
    baseline_swap = get_swap_used_gb()
    make_tiny_qwen3(TINY_DENSE, vocab_size=151936)
    make_tiny_qwen3_moe(TINY_MOE_BF16, hidden_size=256, head_dim=64, dtype="bfloat16")
    make_tiny_qwen3_moe(TINY_MOE_FP16, hidden_size=256, head_dim=64, dtype="float16")
    make_tiny_qwen3_moe(TINY_MOE_FP32, hidden_size=256, head_dim=64, dtype="float32")
    run_mps_mrv2_logprobs_unit_and_e2e()
    check_swap_guard(baseline_swap)
    run_mps_moe_grouped_mm_matrix()
    check_swap_guard(baseline_swap)
    print(f"Face 2 complete. Results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
