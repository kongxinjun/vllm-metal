"""Module 3: Speculative decoding async overlap & deferred readback lifecycle stress (#1553, #1631).

Tests:
  1. Greedy equivalence oracle: spec decode (draft_model same-checkpoint & ngram) vs no-spec
     across mixed-length concurrent batches, prefix caching, chunked prefill.
  2. Sampling + feature combinations with spec decode:
     - structured output (xgrammar)
     - logprobs / prompt_logprobs
     - temperature > 0 + top_k / top_p / penalties / min_tokens / stop
     - sleep / wake_up
  3. Preemption & recovery under tight KV cache budget (num_gpu_blocks_override).
  4. HTTP server mid-decode random client abort / disconnect stress + canary check.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from hunt.round8.common import check_swap_guard, get_swap_used_gb, write_jsonl


def run_inprocess_oracle_and_stress(
    model: str,
    out_path: Path,
    *,
    method: str = "draft_model",
    draft_model: str | None = None,
    gpu_mem: float = 0.35,
) -> dict[str, Any]:
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    swap0 = get_swap_used_gb()
    prompts = [
        "The capital of France is",
        "Explain how a B-tree works and why databases use it.",
        "Write a Python function to reverse a linked list.",
        "One two three four five six seven eight nine ten " * 8 + "next:",
        "Alpha beta gamma delta epsilon " * 6 + "summary:",
        "What is the square root of 144?",
    ]

    # Step 1: Baseline without spec decode (greedy)
    base_llm = LLM(
        model=model,
        gpu_memory_utilization=gpu_mem,
        max_model_len=512,
        max_num_seqs=8,
        enforce_eager=True,
    )
    greedy_sp = SamplingParams(temperature=0.0, max_tokens=24)
    base_outs = [
        list(o.outputs[0].token_ids)
        for o in base_llm.generate(prompts, greedy_sp, use_tqdm=False)
    ]
    del base_llm

    # Step 2: Spec decode engine
    spec_cfg: dict[str, Any]
    if method == "draft_model":
        spec_cfg = {
            "method": "draft_model",
            "model": draft_model or model,
            "num_speculative_tokens": 4,
        }
    else:
        spec_cfg = {
            "method": "ngram",
            "num_speculative_tokens": 3,
            "prompt_lookup_max": 3,
        }

    spec_llm = LLM(
        model=model,
        gpu_memory_utilization=gpu_mem,
        max_model_len=512,
        max_num_seqs=8,
        max_num_batched_tokens=64,
        enable_prefix_caching=True,
        enable_sleep_mode=True,
        enforce_eager=True,
        speculative_config=spec_cfg,
    )

    summary = {"suite": f"spec_{method}", "passed": 0, "failed": 0, "rejected": 0, "crashed": 0}

    def record(name: str, status: str, extra: dict[str, Any] | None = None) -> None:
        rec = {"suite": f"spec_{method}", "case": name, "status": status, **(extra or {})}
        write_jsonl(out_path, rec)
        summary[status] = summary.get(status, 0) + 1
        print(f"[spec:{method}] {name}: {status}" + (f" {extra}" if status != "passed" and extra else ""))

    def canary_ok() -> tuple[bool, str]:
        try:
            out = list(
                spec_llm.generate([prompts[0]], greedy_sp, use_tqdm=False)[0]
                .outputs[0]
                .token_ids
            )
            if out != canary_ref:
                return False, f"canary mismatch: {out[:8]} != {canary_ref[:8]}"
            return True, "ok"
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"

    # Capture B=1 canary reference on spec_llm itself before stress
    canary_ref = list(
        spec_llm.generate([prompts[0]], greedy_sp, use_tqdm=False)[0].outputs[0].token_ids
    )

    # Case 1: Mixed-length batch greedy equivalence + chunked prefill + prefix cache
    try:
        spec_outs = [
            list(o.outputs[0].token_ids)
            for o in spec_llm.generate(prompts, greedy_sp, use_tqdm=False)
        ]
        mismatches = [
            i for i, (a, b) in enumerate(zip(spec_outs, base_outs, strict=True)) if a != b
        ]
        # Repeat same prompts to exercise prefix cache hits with spec decode
        spec_outs_cached = [
            list(o.outputs[0].token_ids)
            for o in spec_llm.generate(prompts, greedy_sp, use_tqdm=False)
        ]
        mismatches_cached = [
            i
            for i, (a, b) in enumerate(zip(spec_outs_cached, base_outs, strict=True))
            if a != b
        ]
        if not mismatches and not mismatches_cached:
            record("greedy_equiv_cold_and_cached", "passed")
        else:
            record(
                "greedy_equiv_cold_and_cached",
                "failed",
                {"mismatches": mismatches, "mismatches_cached": mismatches_cached},
            )
    except Exception as e:
        record("greedy_equiv_cold_and_cached", "crashed", {"error": f"{type(e).__name__}: {e}"})
        return summary

    # Case 2: Sampling combos (temp>0, penalties, min_tokens, stop, logprobs, prompt_logprobs, structured_outputs)
    combo_cases: list[tuple[str, list[str], list[SamplingParams]]] = [
        (
            "temp_topkp_penalties",
            prompts[:4],
            [
                SamplingParams(
                    temperature=0.8,
                    top_k=40,
                    top_p=0.9,
                    repetition_penalty=1.2,
                    frequency_penalty=0.3,
                    presence_penalty=0.3,
                    min_tokens=4,
                    seed=i + 1,
                    max_tokens=16,
                )
                for i in range(4)
            ],
        ),
        (
            "logprobs_and_prompt_logprobs",
            prompts[:3],
            [SamplingParams(temperature=0.0, max_tokens=12, logprobs=3, prompt_logprobs=2)] * 3,
        ),
        (
            "structured_output_mixed",
            ["Pick color:", prompts[0], "ID:", prompts[1]],
            [
                SamplingParams(
                    temperature=0.0,
                    max_tokens=10,
                    structured_outputs=StructuredOutputsParams(choice=["red", "green", "blue"]),
                ),
                SamplingParams(temperature=0.0, max_tokens=12),
                SamplingParams(
                    temperature=0.0,
                    max_tokens=10,
                    structured_outputs=StructuredOutputsParams(regex=r"[A-Z]{2}-[0-9]{2}"),
                ),
                SamplingParams(temperature=0.0, max_tokens=12),
            ],
        ),
        (
            "max_tokens_1_mixed",
            prompts[:4],
            [
                SamplingParams(temperature=0.0, max_tokens=1),
                SamplingParams(temperature=0.0, max_tokens=2),
                SamplingParams(temperature=0.0, max_tokens=16),
                SamplingParams(temperature=0.0, max_tokens=3),
            ],
        ),
    ]
    for cname, cprompts, csps in combo_cases:
        check_swap_guard(swap0)
        try:
            outs = spec_llm.generate(cprompts, csps, use_tqdm=False)
            ok, msg = canary_ok()
            if not ok:
                record(cname, "crashed", {"canary": msg})
                return summary
            record(cname, "passed", {"lens": [len(o.outputs[0].token_ids) for o in outs]})
        except Exception as e:
            ok, msg = canary_ok()
            record(
                cname,
                "rejected" if ok else "crashed",
                {"error": f"{type(e).__name__}: {e}", "canary": msg},
            )
            if not ok:
                return summary

    # Case 3: Sleep / wake_up with spec decode
    try:
        spec_llm.sleep(level=1)
        spec_llm.wake_up()
        ok, msg = canary_ok()
        record("sleep_wake_level1", "passed" if ok else "failed", {"canary": msg})
    except Exception as e:
        ok, msg = canary_ok()
        record(
            "sleep_wake_level1",
            "rejected" if ok else "crashed",
            {"error": f"{type(e).__name__}: {e}", "canary": msg},
        )

    del spec_llm

    # Case 4: Preemption stress with tight KV cache budget
    try:
        preempt_llm = LLM(
            model=model,
            gpu_memory_utilization=gpu_mem,
            max_model_len=256,
            max_num_seqs=6,
            num_gpu_blocks_override=16,
            enforce_eager=True,
            speculative_config=spec_cfg,
        )
        long_prompts = [f"Req {i}: " + "word " * 55 for i in range(6)]
        p_outs = preempt_llm.generate(
            long_prompts,
            SamplingParams(temperature=0.0, max_tokens=20),
            use_tqdm=False,
        )
        ok_len = all(len(o.outputs[0].token_ids) > 0 for o in p_outs)
        record("preemption_tight_kv", "passed" if ok_len else "failed")
        del preempt_llm
    except Exception as e:
        record("preemption_tight_kv", "crashed", {"error": f"{type(e).__name__}: {e}"})

    return summary


async def _abort_wave(port: int, model: str, rounds: int = 5, concurrency: int = 8) -> dict[str, Any]:
    import httpx

    url = f"http://127.0.0.1:{port}/v1/completions"
    health_url = f"http://127.0.0.1:{port}/health"
    rng = random.Random(2026)

    async with httpx.AsyncClient(timeout=30.0) as client:
        # Baseline canary
        r0 = await client.post(
            url,
            json={"model": model, "prompt": "The capital of France is", "max_tokens": 12, "temperature": 0.0},
        )
        assert r0.status_code == 200, f"baseline failed: {r0.status_code} {r0.text}"
        base_text = r0.json()["choices"][0]["text"]

        aborted = 0
        completed = 0
        errors: list[str] = []

        async def one_req(i: int, do_abort: bool) -> None:
            nonlocal aborted, completed
            prompt = f"Task {i}: " + ("alpha beta gamma " * (4 + (i % 8)))
            payload = {
                "model": model,
                "prompt": prompt,
                "max_tokens": 48,
                "temperature": 0.0 if i % 2 == 0 else 0.7,
                "stream": True,
            }
            try:
                async with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code != 200:
                        errors.append(f"status={resp.status_code}")
                        return
                    chunks = 0
                    abort_at = rng.randint(1, 5)
                    async for _ in resp.aiter_lines():
                        chunks += 1
                        if do_abort and chunks >= abort_at:
                            aborted += 1
                            return
                    completed += 1
            except Exception as e:
                errors.append(f"{type(e).__name__}: {e}")

        for rd in range(rounds):
            tasks = [
                asyncio.create_task(one_req(rd * concurrency + i, do_abort=(i % 2 == 0)))
                for i in range(concurrency)
            ]
            await asyncio.gather(*tasks)
            # Check health & canary after every wave
            h = await client.get(health_url)
            if h.status_code != 200:
                return {"status": "crashed", "round": rd, "health": h.status_code, "errors": errors[:5]}
            rc = await client.post(
                url,
                json={"model": model, "prompt": "The capital of France is", "max_tokens": 12, "temperature": 0.0},
            )
            if rc.status_code != 200:
                return {"status": "crashed", "round": rd, "canary_status": rc.status_code, "errors": errors[:5]}
            if rc.json()["choices"][0]["text"] != base_text:
                return {
                    "status": "failed",
                    "round": rd,
                    "canary_drift": [rc.json()["choices"][0]["text"], base_text],
                }

    return {"status": "passed", "aborted": aborted, "completed": completed, "errors": errors[:5]}


def run_http_abort_stress(
    model: str,
    out_path: Path,
    *,
    method: str = "draft_model",
    draft_model: str | None = None,
    port: int = 8385,
) -> dict[str, Any]:
    import urllib.request

    spec_cfg = (
        {"method": "draft_model", "model": draft_model or model, "num_speculative_tokens": 4}
        if method == "draft_model"
        else {"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 3}
    )
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-model-len",
        "512",
        "--max-num-seqs",
        "8",
        "--gpu-memory-utilization",
        "0.35",
        "--enforce-eager",
        "--speculative-config",
        json.dumps(spec_cfg),
    ]
    log_file = Path(f"/tmp/r8/logs/spec_http_{method}_{port}.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        # Wait for /health
        deadline = time.monotonic() + 90
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(1)
        if not ready:
            res = {"suite": f"spec_http_{method}", "case": "startup", "status": "crashed", "rc": proc.poll()}
        else:
            wave_res = asyncio.run(_abort_wave(port, model))
            res = {"suite": f"spec_http_{method}", "case": "mid_decode_abort_waves", **wave_res}
        write_jsonl(out_path, res)
        print(f"[spec_http:{method}] {res}")
        return res
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out_jsonl")
    parser.add_argument("--method", choices=["draft_model", "ngram"], default="draft_model")
    parser.add_argument("--draft-model", default=None)
    parser.add_argument("--http-only", action="store_true")
    parser.add_argument("--inprocess-only", action="store_true")
    parser.add_argument("--port", type=int, default=8385)
    args = parser.parse_args()
    out = Path(args.out_jsonl)
    if not args.http_only:
        run_inprocess_oracle_and_stress(
            args.model, out, method=args.method, draft_model=args.draft_model
        )
    if not args.inprocess_only:
        run_http_abort_stress(
            args.model, out, method=args.method, draft_model=args.draft_model, port=args.port
        )


if __name__ == "__main__":
    main()
