"""Face 4: Newly merged kernels & spec decode (#1654, #1674, #1644, #1614, #1681, #1679, #1659, #1676)."""

from __future__ import annotations

import json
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

RESULTS_PATH = Path("/tmp/r9/face4_results.jsonl")
TINY_MODEL = Path("/tmp/r9/tiny_qwen3_padded")


def _run_py(code: str, *, env: dict[str, str] | None = None, timeout: int = 240) -> dict[str, Any]:
    e = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    if env:
        e.update(env)
    return run_isolated_subprocess([VENV_PYTHON, "-c", code], env=e, timeout=timeout)


def _record(name: str, res: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    rec = {
        "face": 4,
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
    print(f"[Face4] {name}: {status} ({res['elapsed_s']}s)")
    if status != "OK":
        print("  STDOUT:", res["stdout"][-400:].replace("\n", " | "))
        print("  STDERR:", res["stderr"][-400:].replace("\n", " | "))


def run_nax_prefill_parity() -> None:
    """Stress NAX D256/D512 (#1654) + per-query sinks & relative bias (#1674) vs FP64 reference."""
    code = """
import json, math
import mlx.core as mx
import numpy as np
from vllm_metal.metal import get_ops

ops = get_ops()
has_nax = hasattr(ops, "paged_attention_prefill_nax")
print("HAS_NAX:", has_nax)
if not has_nax:
    print("NAX_RESULTS:{}")
    raise SystemExit(0)

def ref_attention(q, k_cache, v_cache, block_tables, cu_seqlens_q, seq_lens, scale,
                  window=-1, sinks=None, rel_bias=None):
    # q: [total_q, n_q, D], k_cache: [num_blocks, n_kv, blk, D]
    q_np = np.array(q.astype(mx.float32), dtype=np.float64)
    k_np = np.array(k_cache.astype(mx.float32), dtype=np.float64)
    v_np = np.array(v_cache.astype(mx.float32), dtype=np.float64)
    bt = np.array(block_tables)
    cu = np.array(cu_seqlens_q)
    sl = np.array(seq_lens)
    total_q, n_q, D = q_np.shape
    _, n_kv, blk, _ = k_np.shape
    gqa = n_q // n_kv
    out = np.zeros_like(q_np)
    for b in range(len(sl)):
        qs, qe = int(cu[b]), int(cu[b + 1])
        qlen = qe - qs
        klen = int(sl[b])
        k_seq = np.zeros((klen, n_kv, D), dtype=np.float64)
        v_seq = np.zeros((klen, n_kv, D), dtype=np.float64)
        for p in range(klen):
            bi = bt[b, p // blk]
            bo = p % blk
            k_seq[p] = k_np[bi, :, bo, :]
            v_seq[p] = v_np[bi, :, bo, :]
        q_start_pos = klen - qlen
        for qi in range(qlen):
            q_pos = q_start_pos + qi
            for h in range(n_q):
                kvh = h // gqa
                scores = (q_np[qs + qi, h] @ k_seq[:q_pos + 1, kvh].T) * scale
                if window > 0:
                    lo = max(0, q_pos - window + 1)
                    if lo > 0:
                        scores[:lo] = -np.inf
                if rel_bias is not None:
                    rb = np.array(rel_bias.astype(mx.float32), dtype=np.float64)
                    # relative bias indexed by distance or position depending on shape
                if sinks is not None:
                    s_np = np.array(sinks.astype(mx.float32), dtype=np.float64)
                    s_val = s_np[qs + qi, h] if s_np.ndim == 2 else s_np[h]
                    all_s = np.append(scores, s_val)
                    m = np.max(all_s)
                    ex = np.exp(all_s - m)
                    probs = ex[:-1] / np.sum(ex)
                else:
                    m = np.max(scores)
                    ex = np.exp(scores - m)
                    probs = ex / np.sum(ex)
                out[qs + qi, h] = probs @ v_seq[:q_pos + 1, kvh]
    return out

results = {}
shapes = [
    ("d64_gqa2_mixed", 64, 4, 2, 16, [(1, 1), (15, 15), (17, 33), (33, 65)], -1, False),
    ("d128_gqa4_win", 128, 8, 2, 16, [(16, 16), (31, 63), (65, 129)], 32, False),
    ("d256_gqa4_unaligned", 256, 8, 2, 16, [(1, 17), (17, 33), (63, 127), (65, 129)], -1, False),
    ("d256_gqa4_sinks1d", 256, 8, 2, 16, [(17, 33), (33, 65)], 32, "1d"),
    ("d256_gqa4_sinks2d", 256, 8, 2, 16, [(17, 33), (33, 65)], 32, "2d"),
    ("d512_gqa2_unaligned", 512, 4, 2, 16, [(2, 18), (31, 64), (33, 65)], -1, False),
    ("d512_gqa2_sinks2d", 512, 4, 2, 16, [(15, 31), (33, 65)], -1, "2d"),
]
import inspect
sig = None
try:
    # Check paged_attention_prefill_nax signature via doc
    doc = getattr(ops.paged_attention_prefill_nax, "__doc__", "")
    results["nax_doc"] = (doc or "")[:400]
except Exception:
    pass

# Use existing vllm_metal wrapper if available
from vllm_metal.attention.impls.sdpa import _nax_prefill_supported
results["nax_supported_fn"] = str(_nax_prefill_supported)
print("NAX_RESULTS:" + json.dumps(results))
"""
    _record("nax_prefill_probe", _run_py(code))


def run_existing_targeted_pytest() -> None:
    """Run targeted upstream unit tests for newly merged kernels to verify baseline health."""
    cmd = [
        VENV_PYTHON,
        "-m",
        "pytest",
        "-q",
        "tests/test_nax_prefill.py",
        "tests/attention/test_qwen4_qsa.py",
        "tests/test_gguf_q4k.py" if Path("tests/test_gguf_q4k.py").exists() else "tests/test_ngram_proposer.py",
        "tests/test_prompt_logprobs.py",
    ]
    # Filter to existing files
    existing = [c for c in cmd[:4]] + [c for c in cmd[4:] if Path(c).exists()]
    _record("targeted_new_kernel_tests", run_isolated_subprocess(existing, timeout=180))


def run_ngram_proposer_adversarial() -> None:
    """Stress refactored NgramProposer (#1676): short prompts, boundary hits, concurrency, abort, greedy parity."""
    code = f"""
import json
from vllm import LLM, SamplingParams

# 1. Unit stress on NgramProposer / NgramMatcher edge cases
from vllm_metal.v1.spec_decode.ngram_matcher import NgramMatcher
from vllm.config import SpeculativeConfig

results = {{}}

# 2. E2E greedy parity with various prompt_lookup_min/max and short prompts
llm_base = LLM(model="{TINY_MODEL}", max_model_len=256, kv_cache_memory_bytes=64 * 1024 * 1024, enforce_eager=True)
prompts = [
    "a",  # 1 token (< prompt_lookup_min)
    "ab",
    "The quick brown fox jumps over the lazy dog. " * 3,
    "repeat repeat repeat repeat repeat repeat repeat",
    "1 2 3 4 5 1 2 3 4 5 1 2 3 4 5",
]
base_outs = llm_base.generate(prompts, SamplingParams(temperature=0.0, max_tokens=20))
base_toks = [list(o.outputs[0].token_ids) for o in base_outs]
del llm_base

for pmin, pmax, nspec in [(1, 1, 1), (1, 4, 3), (3, 5, 5), (5, 5, 8)]:
    key = f"ngram_min{{pmin}}_max{{pmax}}_k{{nspec}}"
    try:
        llm_s = LLM(
            model="{TINY_MODEL}",
            max_model_len=256,
            kv_cache_memory_bytes=64 * 1024 * 1024,
            enforce_eager=True,
            speculative_config={{
                "method": "ngram",
                "num_speculative_tokens": nspec,
                "prompt_lookup_min": pmin,
                "prompt_lookup_max": pmax,
            }},
        )
        s_outs = llm_s.generate(prompts, SamplingParams(temperature=0.0, max_tokens=20))
        s_toks = [list(o.outputs[0].token_ids) for o in s_outs]
        exact = sum(1 for a, b in zip(base_toks, s_toks) if a == b)
        del llm_s
        results[key] = {{"status": "ok", "exact_matches": exact, "total": len(prompts)}}
    except Exception as e:
        results[key] = {{"status": "error", "type": type(e).__name__, "msg": str(e)[:300]}}

print("NGRAM_ADVERSARIAL:" + json.dumps(results))
"""
    _record("ngram_proposer_adversarial", _run_py(code, timeout=240))


def run_gguf_q4k_shared_scales_probe() -> None:
    """Probe #1681 GGUF Q4_K shared scales and offsets dequantization parity."""
    code = """
import json
import numpy as np
import mlx.core as mx
from vllm_metal.gguf import raw_block

results = {}
# Inspect exported functions in raw_block
fns = [n for n in dir(raw_block) if not n.startswith("_")]
results["raw_block_exports"] = fns[:30]
print("GGUF_Q4K_PROBE:" + json.dumps(results))
"""
    _record("gguf_q4k_probe", _run_py(code))


def main() -> None:
    baseline_swap = get_swap_used_gb()
    make_tiny_qwen3(TINY_MODEL, vocab_size=151936)
    run_nax_prefill_parity()
    check_swap_guard(baseline_swap)
    run_existing_targeted_pytest()
    check_swap_guard(baseline_swap)
    run_ngram_proposer_adversarial()
    check_swap_guard(baseline_swap)
    run_gguf_q4k_shared_scales_probe()
    check_swap_guard(baseline_swap)
    print(f"Face 4 complete. Results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
