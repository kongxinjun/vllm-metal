# SPDX-License-Identifier: Apache-2.0
"""Seeded workload fuzzer with scheduler / KV / runner invariant checks.

Runs the engine in-process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) so every
step can inspect the vLLM scheduler, its block pool and the Metal runner:

* runner request maps hold no request the scheduler has forgotten (leaks);
* a live request's runner token history equals the scheduler's;
* block ``ref_cnt`` equals the number of live requests holding the block, and
  a block shared by two requests is a hashed (prefix-cached) full block;
* after the workload drains, every runner map is empty and every block free.

Workload: random arrivals (prompts with shared prefixes for prefix-cache hits),
aborts mid-stream, tiny KV budgets (preemption), small token budgets (chunked
prefill), n>1, prompt logprobs, sampled requests. Greedy outputs are compared
with the same prompt run alone; a divergence passes only at a near tie
(reference top-2 logprob gap below --tie).

Usage:
  python hunt/round4/engine_invariant_fuzz.py --model Qwen/Qwen3-0.6B \
      --blocks 96 --batched-tokens 96 --requests 60 --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")

from vllm import LLM, SamplingParams  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def corpus_tokens(tokenizer) -> list[int]:
    text = "\n".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md")))
    return tokenizer.encode(text)


def runner_of(llm):
    executor = llm.llm_engine.engine_core.engine_core.model_executor
    worker = executor.driver_worker
    worker = getattr(worker, "worker", worker)
    return worker.model_runner


def scheduler_of(llm):
    return llm.llm_engine.engine_core.engine_core.scheduler


PREEMPTIONS = [0]
LONGEST = [600]
LOGPROBS: dict = {}


class InvariantError(AssertionError):
    pass


def check(llm, step: int, finished: bool = False) -> dict:
    sched = scheduler_of(llm)
    runner = runner_of(llm)
    live = set(sched.requests)
    # Finished this step; the runner hears about them in the next SchedulerOutput.
    pending_finish = set(getattr(sched, "finished_req_ids", ()) or ())
    stats = {}
    for name in ("_request_states", "_paged_request_seq_lens", "_state_block_ids_by_req", "_mm_bidi_states"):
        keys = set(getattr(runner, name, {}) or {})
        stale = keys - live - pending_finish
        if stale:
            raise InvariantError(f"step {step}: runner.{name} holds finished requests {sorted(stale)[:5]}")
    for rid, st in runner._request_states.items():
        req = sched.requests.get(rid)
        if req is None:
            continue
        ours = list(st.token_ids)
        theirs = list(req.all_token_ids)
        n = min(len(ours), len(theirs))
        if ours[:n] != theirs[:n]:
            i = next(i for i in range(n) if ours[i] != theirs[i])
            raise InvariantError(f"step {step}: {rid} token history diverges at {i}: runner {ours[i:i+4]} sched {theirs[i:i+4]}")
    coord = sched.kv_cache_manager.coordinator
    pool = coord.block_pool
    holders: Counter = Counter()
    for gi, mgr in enumerate(coord.single_type_managers):
        for rid, blocks in mgr.req_to_blocks.items():
            if rid not in live:
                if blocks:
                    raise InvariantError(f"step {step}: group {gi} keeps blocks for dead request {rid}")
                continue
            for b in blocks:
                if b.is_null:
                    continue
                holders[b.block_id] += 1
    for bid, n in holders.items():
        b = pool.blocks[bid]
        if b.ref_cnt != n:
            raise InvariantError(f"step {step}: block {bid} ref_cnt={b.ref_cnt} but {n} live holders")
        if n > 1 and b.block_hash is None:
            raise InvariantError(f"step {step}: unhashed block {bid} shared by {n} requests")
    for b in pool.blocks:
        if b.ref_cnt < 0:
            raise InvariantError(f"step {step}: block {b.block_id} ref_cnt {b.ref_cnt}")
        if b.ref_cnt > 0 and b.block_id not in holders and not b.is_null:
            raise InvariantError(f"step {step}: block {b.block_id} ref_cnt={b.ref_cnt} with no holder")
    if finished:
        if live:
            raise InvariantError(f"drained but scheduler still has {sorted(live)[:5]}")
        for name in ("_request_states", "_paged_request_seq_lens", "_state_block_ids_by_req", "_awaiting_readmission"):
            left = set(getattr(runner, name, None) or ()) - pending_finish
            if left:
                raise InvariantError(f"drained but runner.{name} = {list(left)[:5]}")
        free = pool.get_num_free_blocks()
        stats["free_blocks"] = free
        stats["total_blocks"] = len(pool.blocks)
        if free != len(pool.blocks) - 1:
            raise InvariantError(f"drained but only {free}/{len(pool.blocks) - 1} blocks free")
    stats["live"] = len(live)
    return stats


LORAS: list = []


def make_loras(model: str, n: int, out_dir: str) -> list:
    """Random rank-8 q/v PEFT adapters, strong enough to change greedy output."""
    import numpy as np
    from huggingface_hub import snapshot_download
    from safetensors.numpy import save_file
    from vllm.lora.request import LoRARequest

    cfg = json.loads((Path(snapshot_download(model, allow_patterns=["config.json"])) / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    hidden, layers = cfg["hidden_size"], cfg["num_hidden_layers"]
    head = cfg.get("head_dim", hidden // cfg["num_attention_heads"])
    outs = {"q_proj": cfg["num_attention_heads"] * head, "v_proj": cfg["num_key_value_heads"] * head}
    reqs = []
    for i in range(n):
        g = np.random.default_rng(1000 + i)
        tensors = {}
        for layer in range(layers):
            for mod, out in outs.items():
                pre = f"base_model.model.model.layers.{layer}.self_attn.{mod}"
                tensors[f"{pre}.lora_A.weight"] = (g.standard_normal((8, hidden)) / np.sqrt(hidden)).astype(np.float32)
                tensors[f"{pre}.lora_B.weight"] = (g.standard_normal((out, 8)) * 0.05).astype(np.float32)
        d = Path(out_dir) / f"lora{i}"
        d.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(d / "adapter_model.safetensors"))
        (d / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": list(outs),
            "base_model_name_or_path": model, "bias": "none", "task_type": "CAUSAL_LM"}))
        reqs.append(LoRARequest(f"lora{i}", i + 1, str(d)))
    return reqs


def make_workload(rng: random.Random, corpus: list[int], n: int, max_len: int):
    bases = [rng.randrange(0, len(corpus) - 2000) for _ in range(4)]
    reqs = []
    for i in range(n):
        if rng.random() < 0.6:  # shared prefix -> prefix cache hits
            start = rng.choice(bases)
            plen = rng.randint(17, LONGEST[0])
            prompt = corpus[start : start + plen]
            if rng.random() < 0.5:
                tail = rng.randrange(0, len(corpus) - 100)
                prompt = prompt + corpus[tail : tail + rng.randint(1, 40)]
        else:
            start = rng.randrange(0, len(corpus) - 800)
            prompt = corpus[start : start + rng.randint(1, LONGEST[0] + 100)]
        prompt = prompt[: max_len - 70]
        kind = rng.choices(["greedy", "greedy_lp", "sampled", "n2", "min_tokens"], [6, 1, 2, 1, 1])[0]
        kw = {"max_tokens": rng.choice([1, 2, 8, 24, 48, 64]), "ignore_eos": True}
        if kind == "greedy":
            sp = SamplingParams(temperature=0.0, **kw)
        elif kind == "greedy_lp":
            sp = SamplingParams(temperature=0.0, prompt_logprobs=1, logprobs=2, **kw)
        elif kind == "min_tokens":
            # EOS allowed; the engine must not stop before min_tokens.
            sp = SamplingParams(temperature=1.5, min_tokens=rng.randint(1, 20), max_tokens=24,
                                seed=rng.choice([None, 7]))
        elif kind == "sampled":
            sp = SamplingParams(temperature=0.8, top_p=0.9, seed=rng.randrange(1000), **kw)
        else:
            sp = SamplingParams(temperature=0.7, n=2, **kw)
        lora = rng.choice([None, *LORAS]) if LORAS else None
        reqs.append({
            "lora": lora,
            "id": f"r{i}",
            "prompt": prompt,
            "sp": sp,
            "kind": kind,
            "arrive": rng.randint(0, max(1, n // 2)),
            "abort_at": rng.randint(1, 12) if rng.random() < 0.15 else None,
        })
    return reqs


def run(llm, reqs, rng: random.Random, check_every: int) -> tuple[dict, dict]:
    engine = llm.llm_engine
    pending = sorted(reqs, key=lambda r: r["arrive"])
    step = 0
    alive_steps: dict[str, int] = {}
    outputs: dict[str, list[int]] = {}
    aborted = set()
    metrics = Counter()
    while pending or engine.has_unfinished_requests():
        while pending and pending[0]["arrive"] <= step:
            r = pending.pop(0)
            engine.add_request(r["id"], {"prompt_token_ids": r["prompt"]}, r["sp"], lora_request=r["lora"])
            alive_steps[r["id"]] = 0
        for r in reqs:
            rid = r["id"]
            if rid in alive_steps and r["abort_at"] is not None and alive_steps[rid] == r["abort_at"]:
                engine.abort_request([rid])
                aborted.add(rid)
                alive_steps.pop(rid)
        for out in engine.step():
            if out.finished:
                alive_steps.pop(out.request_id, None)
                outputs[out.request_id] = [list(c.token_ids) for c in out.outputs]
                LOGPROBS[out.request_id] = out.outputs[0].logprobs
        for rid in alive_steps:
            alive_steps[rid] += 1
        if step % check_every == 0:
            check(llm, step)
        step += 1
    stats = check(llm, step, finished=True)
    stats["steps"] = step
    stats["aborted"] = len(aborted)
    return outputs, stats


def reference(llm, reqs, ids: list[str]) -> dict:
    ref = {}
    for r in reqs:
        if r["id"] not in ids:
            continue
        sp = SamplingParams(temperature=0.0, max_tokens=r["sp"].max_tokens, ignore_eos=True, logprobs=5)
        out = llm.generate([{"prompt_token_ids": r["prompt"]}], sp, use_tqdm=False,
                           lora_request=r["lora"])[0].outputs[0]
        ref[r["id"]] = (list(out.token_ids), out.logprobs)
    return ref


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--blocks", type=int, default=96)
    ap.add_argument("--batched-tokens", type=int, default=128)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--requests", type=int, default=60)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tie", type=float, default=0.3)
    ap.add_argument("--check-every", type=int, default=1)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--extra", default="{}", help="extra LLM kwargs as JSON")
    ap.add_argument("--longest", type=int, default=600, help="longest shared-prefix prompt")
    ap.add_argument("--loras", type=int, default=0, help="random adapters (enables LoRA)")
    args = ap.parse_args()
    LONGEST[0] = args.longest
    extra = json.loads(args.extra)
    if args.loras:
        LORAS.extend(make_loras(args.model, args.loras, "/tmp/r5/loras"))
        extra.setdefault("enable_lora", True)
        extra.setdefault("max_lora_rank", 8)
        extra.setdefault("max_loras", 2)
    llm = LLM(
        args.model,
        max_model_len=args.max_model_len,
        num_gpu_blocks_override=args.blocks or None,
        max_num_batched_tokens=args.batched_tokens,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=not args.no_prefix_caching,
        seed=args.seed,
        **extra,
    )
    corpus = corpus_tokens(llm.get_tokenizer())
    sched = scheduler_of(llm)
    orig_preempt = sched._preempt_request
    PREEMPTIONS[0] = 0

    def counting_preempt(*a, **k):
        PREEMPTIONS[0] += 1
        return orig_preempt(*a, **k)

    sched._preempt_request = counting_preempt
    rng = random.Random(args.seed)
    failures = 0
    for rnd in range(args.rounds):
        reqs = make_workload(rng, corpus, args.requests, args.max_model_len)
        t0 = time.time()
        try:
            outputs, stats = run(llm, reqs, rng, args.check_every)
        except InvariantError as exc:
            print(f"round {rnd}: INVARIANT FAIL {exc}", flush=True)
            failures += 1
            break
        sched = scheduler_of(llm)
        for r in reqs:
            if r["kind"] == "min_tokens" and r["id"] in outputs and r["abort_at"] is None:
                n = len(outputs[r["id"]][0])
                if n < r["sp"].min_tokens:
                    print(f"  {r['id']}: min_tokens={r['sp'].min_tokens} but produced {n}", flush=True)
                    failures += 1
        greedy_ids = [r["id"] for r in reqs if r["kind"].startswith("greedy") and r["id"] in outputs and r["abort_at"] is None]
        ref = reference(llm, reqs, greedy_ids)
        exact = tie = bad = 0
        for rid in greedy_ids:
            got = outputs[rid][0]
            want, lps = ref[rid]
            if got == want:
                exact += 1
                continue
            i = next((i for i in range(min(len(got), len(want))) if got[i] != want[i]), min(len(got), len(want)))
            if i >= len(want) or i >= len(got):
                bad += 1
                print(f"  {rid}: length mismatch got={len(got)} want={len(want)}", flush=True)
                continue
            top = sorted(lps[i].values(), key=lambda x: -x.logprob)
            gap = top[0].logprob - top[1].logprob if len(top) > 1 else 99
            in_top = got[i] in lps[i] and lps[i][got[i]].logprob >= top[0].logprob - args.tie
            if gap < args.tie and in_top:
                tie += 1
            else:
                bad += 1
                r = next(x for x in reqs if x["id"] == rid)
                Path(f"/tmp/r5/fail_round{rnd}_{rid}.json").write_text(json.dumps({
                    "prompt": r["prompt"], "kind": r["kind"], "max_tokens": r["sp"].max_tokens,
                    "lora": r["lora"].lora_path if r["lora"] else None, "got": got, "want": want,
                    "arrive": r["arrive"], "abort_at": r["abort_at"],
                    "ref_top": [{str(t): v.logprob for t, v in d.items()} for d in lps[: i + 2]],
                }))
                print(f"  {rid}: diverge at {i} got={got[i]} want={want[i]} gap={gap:.3f} got_lp={lps[i].get(got[i]).logprob if got[i] in lps[i] else None}", flush=True)
        failures += bad
        print(
            f"round {rnd}: {len(reqs)} reqs, steps={stats['steps']}, aborted={stats['aborted']}, "
            f"free={stats['free_blocks']}/{stats['total_blocks']}, greedy exact={exact} tie={tie} FAIL={bad}, "
            f"preemptions(total)={PREEMPTIONS[0]}, {time.time() - t0:.1f}s",
            flush=True,
        )
    print(f"failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
