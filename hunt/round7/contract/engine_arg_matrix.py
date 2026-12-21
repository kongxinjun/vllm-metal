"""Engine-argument contract matrix for vllm-metal.

Each case starts a fresh in-process LLM with one engine argument changed, then
checks: startup (works / clean reject / unclean reject), a normal request, a
follow-up normal request (liveness), and per-case semantic probes.

  driver: engine_arg_matrix.py run <model> <out.jsonl> [--only name,...] [--timeout s]
  worker: engine_arg_matrix.py case <model> <case-json>
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import traceback

CLEAN_EXC = {"ValueError", "NotImplementedError", "VLLMValidationError", "TypeError?"}

P1 = "The capital of France is"
P2 = "def fibonacci(n):"
LONG = " ".join(["word"] * 120)


def cases_for(model_kind: str) -> list[dict]:
    """(name, engine kwargs, probe) — probe names a semantic check below."""
    c = []
    add = lambda name, kw, probe=None: c.append({"name": name, "kw": kw, "probe": probe})
    add("baseline", {})
    for d in ["float16", "float32", "bfloat16"]:
        add(f"dtype={d}", {"dtype": d}, "numerics")
    for d in ["fp8", "fp8_e4m3", "fp8_e5m2", "bfloat16", "float16", "int8_per_token_head", "turboquant_k8v4", "nvfp4"]:
        add(f"kv_cache_dtype={d}", {"kv_cache_dtype": d}, "numerics")
    add("seed=1234", {"seed": 1234}, "engine_seed")
    add("max_model_len=64", {"max_model_len": 64}, "max_model_len")
    for b in [8, 16, 32, 64, 128, 256]:
        add(f"block_size={b}", {"block_size": b})
    add("enable_prefix_caching=False", {"enable_prefix_caching": False})
    add("prefix_caching_hash_algo=xxhash", {"prefix_caching_hash_algo": "xxhash"})
    add("prefix_cache_retention_interval=16", {"prefix_cache_retention_interval": 16})
    add("disable_sliding_window", {"disable_sliding_window": True})
    add("cpu_offload_gb=1", {"cpu_offload_gb": 1.0})
    add("gpu_memory_utilization=0.05", {"gpu_memory_utilization": 0.05})
    add("kv_cache_memory_bytes=64MiB", {"kv_cache_memory_bytes": 64 << 20})
    add("enable_extensible_kv_cache", {"enable_extensible_kv_cache": True})
    add("max_num_batched_tokens=32", {"max_num_batched_tokens": 32, "max_model_len": 512}, "chunked")
    add("max_num_scheduled_tokens=32", {"max_num_scheduled_tokens": 32})
    add("long_prefill_token_threshold=16", {"long_prefill_token_threshold": 16}, "chunked")
    add("long_prefill_token_threshold_adaptive", {"long_prefill_token_threshold_adaptive": True})
    add("max_num_seqs=1", {"max_num_seqs": 1}, "batch")
    add("max_num_active_seqs=1", {"max_num_active_seqs": 1}, "batch")
    add("max_num_queued_reqs=1", {"max_num_queued_reqs": 1}, "batch")
    add("max_logprobs=0", {"max_logprobs": 0}, "max_logprobs")
    add("max_logprobs=-1", {"max_logprobs": -1}, "full_logprobs")
    for m in ["raw_logits", "processed_logits", "processed_logprobs"]:
        add(f"logprobs_mode={m}", {"logprobs_mode": m}, "logprobs_mode")
    add("use_fp64_gumbel", {"use_fp64_gumbel": True})
    for q in ["fp8", "bitsandbytes", "awq"]:
        add(f"quantization={q}", {"quantization": q})
    add("enforce_eager", {"enforce_eager": True})
    add("num_gpu_blocks_override=8", {"num_gpu_blocks_override": 8, "max_model_len": 128}, "batch")
    add("enable_chunked_prefill=False", {"enable_chunked_prefill": False})
    add("scheduling_policy=priority", {"scheduling_policy": "priority"}, "priority")
    add("generation_config=vllm", {"generation_config": "vllm"})
    add("override_generation_config", {"override_generation_config": {"temperature": 0.0, "max_new_tokens": 5}}, "override_gen")
    add("reasoning_parser=qwen3", {"reasoning_parser": "qwen3"})
    for be in ["xgrammar", "guidance", "outlines", "lm-format-enforcer"]:
        add(f"structured_outputs.backend={be}", {"structured_outputs_config": {"backend": be}}, "structured")
    add("spec=ngram", {"speculative_config": {"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 3}}, "spec")
    add("spec=suffix", {"speculative_config": {"method": "suffix", "num_speculative_tokens": 3}}, "spec")
    add("spec=draft_same", {"speculative_config": {"model": "__MODEL__", "num_speculative_tokens": 2}}, "spec")
    add("logits_processors=custom", {"logits_processors": ["vllm.test_utils.DummyLogitsProcessor"]})
    add("async_scheduling=True", {"async_scheduling": True})
    add("async_scheduling=False", {"async_scheduling": False})
    add("async_scheduling_depth=1", {"async_scheduling_depth": 1})
    add("async_scheduling_depth=3", {"async_scheduling_depth": 3})
    add("stream_interval=4", {"stream_interval": 4})
    add("kv_sharing_fast_prefill", {"kv_sharing_fast_prefill": True})
    for pm in ["interactivity", "throughput"]:
        add(f"performance_mode={pm}", {"performance_mode": pm})
    add("optimization_level=0", {"optimization_level": 0})
    add("kv_offloading_size=0.25", {"kv_offloading_size": 0.25}, "offload")
    add("kv_offloading_backend=lmcache", {"kv_offloading_size": 0.25, "kv_offloading_backend": "lmcache"})
    add("masked_token_ids", {"masked_token_ids": [11, 13]}, "masked")
    add("enable_sleep_mode", {"enable_sleep_mode": True}, "sleep")
    add("skip_tokenizer_init", {"skip_tokenizer_init": True}, "token_ids_only")
    add("enable_prompt_embeds", {"enable_prompt_embeds": True})
    add("tokens_only", {"tokens_only": True})
    add("swa_bounded_replay=False", {"swa_bounded_replay": False})
    add("disable_hybrid_kv_cache_manager", {"disable_hybrid_kv_cache_manager": True})
    add("cache_aware_admission_window=4", {"cache_aware_admission_window": 4})
    add("prefill_schedule_interval=4", {"prefill_schedule_interval": 4})
    add("watermark=0.5", {"watermark": 0.5})
    add("tensor_parallel_size=2", {"tensor_parallel_size": 2})
    add("pipeline_parallel_size=2", {"pipeline_parallel_size": 2})
    add("data_parallel_size=2", {"data_parallel_size": 2})
    add("decode_context_parallel_size=2", {"decode_context_parallel_size": 2})
    add("distributed_executor_backend=mp", {"distributed_executor_backend": "mp"})
    add("enable_expert_parallel", {"enable_expert_parallel": True})
    add("enable_eplb", {"enable_eplb": True})
    add("enable_dbo", {"enable_dbo": True})
    add("model_impl=transformers", {"model_impl": "transformers"})
    add("attention_backend=FLASH_ATTN", {"attention_backend": "FLASH_ATTN"})
    add("enable_return_routed_experts", {"enable_return_routed_experts": True})
    add("return_sampling_mask", {"return_sampling_mask": True})
    add("enable_trace_replay", {"enable_trace_replay": True})
    add("watermark_config", {"watermark_config": {"algorithm": "gumbel"}})
    add("enable_lora", {"enable_lora": True, "max_lora_rank": 8})
    add("enable_lora+fully_sharded", {"enable_lora": True, "fully_sharded_loras": True})
    add("enable_lora_embedding_modules", {"enable_lora": True, "enable_lora_embedding_modules": True})
    add("runner=pooling", {"runner": "pooling"}, "pooling")
    add("convert=embed", {"convert": "embed"}, "pooling")
    add("convert=classify", {"convert": "classify"}, "classify")
    add("hf_overrides.max_position_embeddings", {"hf_overrides": {"max_position_embeddings": 256}})
    add("shutdown_timeout=5", {"shutdown_timeout": 5})
    add("enable_fault_tolerance", {"enable_fault_tolerance": True})
    add("ir_op_priority", {"kernel_config": {"enable_flashinfer_autotune": False}})
    add("compilation_config.mode=3", {"compilation_config": {"mode": 3}})
    add("max_num_inflight_kv_loads=1", {"max_num_inflight_kv_loads": 1})
    add("max_cpu_loras", {"enable_lora": True, "max_cpu_loras": 2})
    add("lora_dtype=float16", {"enable_lora": True, "lora_dtype": "float16"})
    add("enable_mm_embeds", {"enable_mm_embeds": True})
    add("language_model_only", {"language_model_only": True})
    if model_kind == "hybrid":
        for d in ["float16", "float32", "bfloat16"]:
            add(f"mamba_cache_dtype={d}", {"mamba_cache_dtype": d}, "numerics")
            add(f"mamba_ssm_cache_dtype={d}", {"mamba_ssm_cache_dtype": d}, "numerics")
        add("mamba_block_size=64", {"mamba_block_size": 64, "enable_prefix_caching": True})
        add("enable_mamba_shared_prefix_checkpoint", {"enable_mamba_shared_prefix_checkpoint": True})
        add("use_replayssm", {"use_replayssm": True})
        add("enable_mamba_cache_stochastic_rounding", {"enable_mamba_cache_stochastic_rounding": True, "mamba_ssm_cache_dtype": "float16"}, "numerics")
        add("mamba_ssu_algorithm=simple", {"mamba_ssu_algorithm": "simple"})
        add("gdn_prefill_backend=triton", {"gdn_prefill_backend": "triton"})
        add("prefix_match_unit=64", {"prefix_match_unit": 64})
    return c


# ----------------------------------------------------------------- worker side

def _exc_info(e: BaseException) -> dict:
    root = e
    while root.__cause__ is not None:
        root = root.__cause__
    return {"type": type(e).__name__, "root_type": type(root).__name__, "msg": str(e)[:400], "root_msg": str(root)[:400]}


def worker(model: str, case: dict) -> dict:
    from vllm import LLM, SamplingParams

    kw = json.loads(json.dumps(case["kw"]).replace("__MODEL__", model))
    kw.setdefault("max_model_len", 1024)
    kw.setdefault("gpu_memory_utilization", 0.1)
    res: dict = {"name": case["name"], "kw": case["kw"]}
    t = time.time()
    try:
        llm = LLM(model=model, **kw)
    except BaseException as e:  # noqa: BLE001 - classify any startup failure
        res.update(stage="startup", outcome="startup_error", error=_exc_info(e), tb=traceback.format_exc()[-1500:])
        return res
    res["startup_s"] = round(time.time() - t, 1)
    probe = case.get("probe")
    greedy = SamplingParams(max_tokens=12, temperature=0)
    if probe in ("pooling", "classify"):
        try:
            if probe == "pooling":
                o = llm.embed([P1, P2])
                res["probe"] = {"dims": [len(x.outputs.embedding) for x in o]}
            else:
                o = llm.classify([P1])
                res["probe"] = {"n": len(o[0].outputs.probs)}
            o2 = llm.embed([P1]) if probe == "pooling" else llm.classify([P2])
            res.update(outcome="works")
        except BaseException as e:  # noqa: BLE001
            res.update(stage="request", outcome="request_error", error=_exc_info(e), tb=traceback.format_exc()[-1500:])
        return res
    prompts = [P1, P2] if probe != "token_ids_only" else [{"prompt_token_ids": [785, 6722, 315, 9625, 374]}]
    if probe == "token_ids_only":
        greedy = SamplingParams(max_tokens=12, temperature=0, detokenize=False)
    try:
        out = llm.generate(prompts, greedy, use_tqdm=False)
        res["greedy"] = [list(o.outputs[0].token_ids) for o in out]
    except BaseException as e:  # noqa: BLE001
        res.update(stage="request", outcome="request_error", error=_exc_info(e), tb=traceback.format_exc()[-1500:])
        try:
            llm.generate([P1], greedy, use_tqdm=False)
            res["alive_after"] = True
        except BaseException as e2:  # noqa: BLE001
            res["alive_after"] = False
            res["after_error"] = _exc_info(e2)
        return res
    p = {}
    try:
        if probe == "numerics":
            o = llm.generate([P1 + " " + P2], SamplingParams(max_tokens=1, prompt_logprobs=1, temperature=0), use_tqdm=False)[0]
            p["prompt_lp_sum"] = round(sum(next(iter(d.values())).logprob for d in o.prompt_logprobs[1:]), 5)
        elif probe == "engine_seed":
            o = llm.generate([P1], SamplingParams(max_tokens=16, temperature=1.0), use_tqdm=False)[0]
            p["sampled"] = list(o.outputs[0].token_ids)
        elif probe == "max_model_len":
            try:
                llm.generate([LONG], greedy, use_tqdm=False)
                p["long_prompt"] = "accepted"
            except BaseException as e:  # noqa: BLE001
                p["long_prompt"] = _exc_info(e)["type"]
        elif probe == "chunked":
            o = llm.generate([LONG] * 2, SamplingParams(max_tokens=8, temperature=0), use_tqdm=False)
            p["long_greedy"] = [list(x.outputs[0].token_ids) for x in o]
        elif probe == "batch":
            o = llm.generate([P1, P2, LONG[:200], "Hello"] * 2, SamplingParams(max_tokens=24, temperature=0), use_tqdm=False)
            p["n_out"] = [len(x.outputs[0].token_ids) for x in o]
        elif probe == "max_logprobs":
            try:
                llm.generate([P1], SamplingParams(max_tokens=2, logprobs=1), use_tqdm=False)
                p["logprobs1"] = "accepted"
            except BaseException as e:  # noqa: BLE001
                p["logprobs1"] = _exc_info(e)["type"]
        elif probe == "full_logprobs":
            o = llm.generate([P1], SamplingParams(max_tokens=2, logprobs=-1, temperature=0), use_tqdm=False)[0]
            p["n_lp"] = len(o.outputs[0].logprobs[0])
        elif probe == "logprobs_mode":
            o = llm.generate([P1], SamplingParams(max_tokens=3, logprobs=3, temperature=0.7, top_k=5, seed=1), use_tqdm=False)[0]
            p["lp"] = [sorted(round(v.logprob, 3) for v in d.values()) for d in o.outputs[0].logprobs]
        elif probe == "priority":
            o = llm.generate([P1, P2], [greedy, greedy], priority=[1, 0], use_tqdm=False)
            p["ok"] = len(o)
        elif probe == "override_gen":
            o = llm.generate([P1], use_tqdm=False)[0]
            p["default_len"] = len(o.outputs[0].token_ids)
        elif probe == "structured":
            from vllm.sampling_params import StructuredOutputsParams
            sp = SamplingParams(max_tokens=40, temperature=1.0, seed=3,
                                structured_outputs=StructuredOutputsParams(json={"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}))
            o = llm.generate([P1], sp, use_tqdm=False)[0]
            txt = o.outputs[0].text
            try:
                v = json.loads(txt); p["valid_json"] = isinstance(v, dict) and set(v) == {"a"} and isinstance(v["a"], int)
            except Exception:
                p["valid_json"] = False
            p["text"] = txt[:80]; p["finish"] = o.outputs[0].finish_reason
        elif probe == "spec":
            o = llm.generate([P1 + " " + P1 + " " + P1, P2], SamplingParams(max_tokens=24, temperature=0), use_tqdm=False)
            p["spec_greedy"] = [list(x.outputs[0].token_ids) for x in o]
        elif probe == "masked":
            o = llm.generate([P1], SamplingParams(max_tokens=32, temperature=1.0, seed=5), use_tqdm=False)[0]
            p["masked_present"] = any(t in (11, 13) for t in o.outputs[0].token_ids)
        elif probe == "sleep":
            llm.sleep(level=1); llm.wake_up()
            o = llm.generate(prompts, greedy, use_tqdm=False)
            p["after_wake_same"] = [list(x.outputs[0].token_ids) for x in o] == res["greedy"]
        elif probe == "offload":
            llm.generate([LONG] * 3, greedy, use_tqdm=False)
            p["ok"] = True
    except BaseException as e:  # noqa: BLE001
        p["probe_error"] = _exc_info(e)
    res["probe"] = p
    try:
        out2 = llm.generate([P1, P2], SamplingParams(max_tokens=12, temperature=0), use_tqdm=False)
        res["alive_after"] = True
        res["greedy2"] = [list(o.outputs[0].token_ids) for o in out2]
    except BaseException as e:  # noqa: BLE001
        res["alive_after"] = False
        res["after_error"] = _exc_info(e)
    res["outcome"] = "works" if res["alive_after"] and "probe_error" not in p else ("probe_error" if res["alive_after"] else "dead_after")
    return res


# ----------------------------------------------------------------- driver side

def driver(model: str, out_path: str, only: set[str] | None, timeout: int, kind: str) -> None:
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["name"] for l in open(out_path)}
    for case in cases_for(kind):
        if only and case["name"] not in only:
            continue
        if case["name"] in done:
            continue
        t = time.time()
        proc = subprocess.Popen([sys.executable, __file__, "case", model, json.dumps(case)], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, cwd="/tmp/r7", start_new_session=True)
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            line = [l for l in stdout.splitlines() if l.startswith("RESULT ")]
            if line:
                r = json.loads(line[-1][7:])
            else:
                r = {"name": case["name"], "kw": case["kw"], "outcome": "worker_died", "rc": proc.returncode, "stderr": stderr[-2000:]}
        except subprocess.TimeoutExpired:
            # The worker and its EngineCore/worker processes share one session.
            os.killpg(proc.pid, signal.SIGKILL)
            _, stderr = proc.communicate()
            r = {"name": case["name"], "kw": case["kw"], "outcome": "timeout", "stderr": stderr[-2000:]}
        r["wall_s"] = round(time.time() - t, 1)
        with open(out_path, "a") as f:
            f.write(json.dumps(r) + "\n")
        err = r.get("error", {})
        print(f"{r['wall_s']:6.1f}s {r['outcome']:15s} {case['name']:45s} {err.get('type','')}: {err.get('msg','')[:110]}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "case":
        r = worker(sys.argv[2], json.loads(sys.argv[3]))
        print("RESULT " + json.dumps(r, default=str), flush=True)
        os._exit(0)
    else:
        args = sys.argv[2:]
        only = None
        timeout = 240
        kind = "dense"
        if "--only" in args:
            only = set(args[args.index("--only") + 1].split(","))
        if "--timeout" in args:
            timeout = int(args[args.index("--timeout") + 1])
        if "--kind" in args:
            kind = args[args.index("--kind") + 1]
        driver(args[0], args[1], only, timeout, kind)
