"""Face 6: E2E mixed workload chaos & state machine stress test."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    QWEN35_4BIT,
    VENV_PYTHON,
    check_swap_guard,
    get_swap_used_gb,
    make_tiny_qwen3,
    run_isolated_subprocess,
    write_jsonl,
)

RESULTS_PATH = Path("/tmp/r9/face6_results.jsonl")
TINY_MODEL = Path("/tmp/r9/tiny_qwen3_padded")


def _run_py(code: str, *, env: dict[str, str] | None = None, timeout: int = 240) -> dict[str, Any]:
    e = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    if env:
        e.update(env)
    return run_isolated_subprocess([VENV_PYTHON, "-c", code], env=e, timeout=timeout)


def _record(name: str, res: dict[str, Any]) -> None:
    rec = {
        "face": 6,
        "case": name,
        "returncode": res["returncode"],
        "timed_out": res["timed_out"],
        "elapsed_s": res["elapsed_s"],
        "stdout_tail": res["stdout"][-1500:],
        "stderr_tail": res["stderr"][-1500:],
    }
    write_jsonl(RESULTS_PATH, rec)
    status = "OK" if res["returncode"] == 0 and not res["timed_out"] else f"FAIL(rc={res['returncode']},to={res['timed_out']})"
    print(f"[Face6] {name}: {status} ({res['elapsed_s']}s)")
    if status != "OK":
        print("  STDOUT:", res["stdout"][-400:].replace("\n", " | "))
        print("  STDERR:", res["stderr"][-400:].replace("\n", " | "))


def run_mixed_chaos_waves() -> None:
    """Run multi-wave mixed workload: normal + prompt_logprob_start + xgrammar + masked_token_ids + tight-KV preemption + sleep/wake."""
    code = f"""
import json, psutil, os
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

proc = psutil.Process(os.getpid())
rss_start = proc.memory_info().rss / (1024**2)

llm = LLM(
    model="{TINY_MODEL}",
    max_model_len=256,
    max_num_batched_tokens=32,
    num_gpu_blocks_override=24,
    enable_prefix_caching=True,
    enable_sleep_mode=True,
    enforce_eager=True,
    masked_token_ids=[34582, 10],
)

canary_prompt = "Canary invariant check: the quick brown fox jumps over the lazy dog."
canary_ref = list(llm.generate([canary_prompt], SamplingParams(temperature=0.0, max_tokens=16))[0].outputs[0].token_ids)

results = {{"canary_ref": canary_ref, "waves": []}}
for wave in range(3):
    prompts = [
        "The quick brown fox jumps over the lazy dog. " * 3,
        "The quick brown fox jumps over the lazy dog. " * 3,
        "Generate JSON: ",
        "Another concurrent prompt to trigger tight KV preemption " * 3,
        "Short prompt",
        canary_prompt,
    ]
    sps = [
        SamplingParams(temperature=0.0, max_tokens=20, prompt_logprobs=2, prompt_logprob_start=12),
        SamplingParams(temperature=0.7, seed=wave + 1, max_tokens=24, logprobs=2),
        SamplingParams(temperature=0.0, max_tokens=16, structured_outputs=StructuredOutputsParams(json={{"type": "object", "properties": {{"k": {{"type": "integer"}}}}, "required": ["k"]}})),
        SamplingParams(temperature=0.0, max_tokens=32),
        SamplingParams(temperature=0.0, max_tokens=10, min_tokens=5),
        SamplingParams(temperature=0.0, max_tokens=16),
    ]
    outs = llm.generate(prompts, sps)
    canary_got = list(outs[-1].outputs[0].token_ids)
    leaked = any(t in (34582, 10) for o in outs for t in o.outputs[0].token_ids)
    llm.sleep(level=1)
    llm.wake_up()
    canary_post_sleep = list(llm.generate([canary_prompt], SamplingParams(temperature=0.0, max_tokens=16))[0].outputs[0].token_ids)
    results["waves"].append({{
        "wave": wave,
        "canary_ok": canary_got == canary_ref,
        "post_sleep_canary_ok": canary_post_sleep == canary_ref,
        "leaked_masked": leaked,
        "rss_mb": round(proc.memory_info().rss / (1024**2), 1),
    }})

results["rss_delta_mb"] = round(proc.memory_info().rss / (1024**2) - rss_start, 1)
print("CHAOS_RESULTS:" + json.dumps(results))
"""
    _record("mixed_chaos_waves", _run_py(code, timeout=240))


def main() -> None:
    baseline_swap = get_swap_used_gb()
    make_tiny_qwen3(TINY_MODEL, vocab_size=151936)
    run_mixed_chaos_waves()
    check_swap_guard(baseline_swap)
    print(f"Face 6 complete. Results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
