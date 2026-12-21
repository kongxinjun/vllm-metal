"""SamplingParams contract matrix on one in-process engine.

Single-field sweep plus allpairs combinations. Every request must either work
and satisfy the semantic checks of the fields it sets, or be rejected cleanly
(ValueError / VLLMValidationError). After each request a canary greedy request
must still return the baseline tokens.

  sampling_matrix.py <model> <out.jsonl> [--pairs N] [--extra-engine-json '{...}']
"""
from __future__ import annotations

import itertools
import json
import random
import sys
import time
import traceback

from allpairspy import AllPairs

P = "The quick brown fox jumps over the lazy dog. Once upon a time"
CANARY = "def fibonacci(n):"


def values() -> dict[str, list]:
    from vllm.sampling_params import RepetitionDetectionParams, StructuredOutputsParams
    so = {
        "json": StructuredOutputsParams(json={"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}),
        "regex": StructuredOutputsParams(regex=r"[0-9]{3}-[a-z]{2}"),
        "choice": StructuredOutputsParams(choice=["alpha", "beta", "gamma"]),
        "grammar": StructuredOutputsParams(grammar='root ::= "yes" | "no"'),
    }
    return {
        "n": [1, 2, 3],
        "temperature": [0.0, 1e-5, 0.7, 1.5],
        "top_p": [1.0, 0.05, 0.9],
        "top_k": [0, 1, 5],
        "min_p": [0.0, 0.2, 0.95],
        "presence_penalty": [0.0, -2.0, 2.0],
        "frequency_penalty": [0.0, 1.5],
        "repetition_penalty": [1.0, 0.5, 1.8],
        "seed": [None, 42],
        "max_tokens": [1, 7, 40],
        "min_tokens": [0, 5, 30],
        "ignore_eos": [False, True],
        "stop_token_ids": [None, "ARGMAX2"],
        "stop": [None, "STOPSTR"],
        "include_stop_str_in_output": [False, True],
        "logprobs": [None, 0, 1, 5, 20, -1],
        "prompt_logprobs": [None, 0, 3],
        "flat_logprobs": [False, True],
        "detokenize": [True, False],
        "skip_special_tokens": [True, False],
        "logit_bias": [None, "FORCE", "BAN"],
        "allowed_token_ids": [None, "ALLOWED"],
        "bad_words": [None, "BADWORD"],
        "logprob_token_ids": [None, "LPIDS"],
        "structured_outputs": [None, so["json"], so["regex"], so["choice"], so["grammar"]],
        "skip_reading_prefix_cache": [None, True],
        "repetition_detection": [None, RepetitionDetectionParams(max_pattern_size=4, min_count=3)],
        "thinking_token_budget": [None, 8],
        "prompt_logprob_start": [None, 2],
        "trace_decode_token_ids": [None, [100, 200, 300]],
        "output_kind_final": [None],
    }


class Ctx:
    def __init__(self, llm, tok):
        from vllm import SamplingParams
        self.llm, self.tok = llm, tok
        o = llm.generate([P], SamplingParams(max_tokens=12, temperature=0), use_tqdm=False)[0]
        self.base = list(o.outputs[0].token_ids)
        c = llm.generate([CANARY], SamplingParams(max_tokens=12, temperature=0), use_tqdm=False)[0]
        self.canary = list(c.outputs[0].token_ids)
        vocab = len(tok)
        rng = random.Random(0)
        self.allowed = sorted(rng.sample(range(1000, 20000), 6))
        self.force = 12345
        self.lpids = [self.base[0], 777, 4242]
        self.badword = tok.decode([self.base[1]]).strip() or "the"


def resolve(ctx: Ctx, field: str, v):
    if v == "ARGMAX2":
        return [ctx.base[2]]
    if v == "STOPSTR":
        s = ctx.tok.decode(ctx.base[:4])
        return [s[-3:]] if len(s) >= 3 else None
    if v == "FORCE":
        return {ctx.force: 100.0}
    if v == "BAN":
        return {ctx.base[0]: -100.0}
    if v == "ALLOWED":
        return ctx.allowed
    if v == "BADWORD":
        return [ctx.badword]
    if v == "LPIDS":
        return ctx.lpids
    return v


def check(ctx: Ctx, kw: dict, raw: dict, out) -> list[str]:
    """Semantic invariants for the fields this request sets."""
    bad = []
    outs = out.outputs
    if len(outs) != kw.get("n", 1):
        bad.append(f"n={kw.get('n')} got {len(outs)}")
    for c in outs:
        ids = list(c.token_ids)
        fin = c.finish_reason
        mt = kw.get("max_tokens", 16)
        if len(ids) > mt:
            bad.append(f"len {len(ids)} > max_tokens {mt}")
        mn = kw.get("min_tokens", 0)
        if mn and len(ids) < min(mn, mt) and fin == "stop" and not kw.get("structured_outputs"):
            bad.append(f"min_tokens {mn} but stopped at {len(ids)} ({c.stop_reason!r})")
        if kw.get("ignore_eos") and fin == "stop" and c.stop_reason is None and not kw.get("structured_outputs") and not kw.get("repetition_detection"):
            bad.append("ignore_eos but finished on EOS")
        if kw.get("allowed_token_ids"):
            extra = [t for t in ids if t not in set(kw["allowed_token_ids"])]
            if extra and not kw.get("structured_outputs"):
                bad.append(f"tokens outside allowed_token_ids: {extra[:3]}")
        lb = kw.get("logit_bias")
        if lb and not kw.get("structured_outputs") and not kw.get("allowed_token_ids") and not kw.get("bad_words"):
            (tid, b), = lb.items()
            greedyish = kw.get("temperature", 1.0) <= 1e-5 or kw.get("top_k") == 1
            if b > 0 and ids and ids[0] != tid and greedyish:
                bad.append(f"logit_bias +100 on {tid} not taken (got {ids[0]})")
            if b < 0 and tid in ids and kw.get("repetition_penalty", 1.0) >= 1.0:
                bad.append(f"logit_bias -100 token {tid} sampled")
        if kw.get("stop_token_ids") and fin == "stop" and isinstance(c.stop_reason, int):
            if c.stop_reason not in kw["stop_token_ids"] and c.stop_reason != ctx.tok.eos_token_id:
                bad.append(f"stop_reason {c.stop_reason} not in stop_token_ids")
        if kw.get("stop_token_ids") and any(t in kw["stop_token_ids"] for t in ids[:-1]):
            bad.append("generation continued past a stop_token_id")
        if kw.get("stop") and kw.get("detokenize", True):
            for s in kw["stop"]:
                body = c.text if kw.get("include_stop_str_in_output") else c.text + "\x00"
                if s in c.text[:-len(s)] if kw.get("include_stop_str_in_output") else s in c.text:
                    bad.append(f"stop string {s!r} present mid-output")
        if kw.get("bad_words") and kw.get("detokenize", True) and not kw.get("structured_outputs"):
            bw_ids = ctx.tok.encode(" " + kw["bad_words"][0], add_special_tokens=False)
            if len(bw_ids) == 1 and bw_ids[0] in ids:
                bad.append("bad_words single-token word sampled")
        lp = kw.get("logprobs")
        if lp is not None and c.logprobs is not None:
            if kw.get("flat_logprobs"):
                pass
            else:
                for i, d in enumerate(c.logprobs):
                    want = (len(kw["logprob_token_ids"]) if kw.get("logprob_token_ids") else lp)
                    if kw.get("logprob_token_ids"):
                        if not set(kw["logprob_token_ids"]) <= set(d):
                            bad.append(f"logprob_token_ids missing at {i}: {sorted(d)[:5]}")
                            break
                    elif lp >= 0 and not (lp <= len(d) <= lp + 1):
                        bad.append(f"logprobs={lp} returned {len(d)} entries at {i}")
                        break
                    if ids[i] not in d:
                        bad.append(f"sampled token missing from logprobs at {i}")
                        break
        elif lp is not None and c.logprobs is None:
            bad.append("logprobs requested but None returned")
        if kw.get("structured_outputs") and fin == "stop":
            so = kw["structured_outputs"]
            t = c.text
            import re
            if so.json and not _valid_json(t):
                bad.append(f"json schema violated: {t[:60]!r}")
            if so.regex and not re.fullmatch(so.regex, t):
                bad.append(f"regex violated: {t[:60]!r}")
            if so.choice and t not in so.choice:
                bad.append(f"choice violated: {t[:60]!r}")
            if so.grammar and t not in ("yes", "no"):
                bad.append(f"grammar violated: {t[:60]!r}")
        if kw.get("trace_decode_token_ids") and ids[:3] != kw["trace_decode_token_ids"][: len(ids[:3])]:
            bad.append(f"trace_decode_token_ids ignored: {ids[:3]}")
    pl = kw.get("prompt_logprobs")
    if pl is not None:
        if out.prompt_logprobs is None:
            bad.append("prompt_logprobs None")
        else:
            start = kw.get("prompt_logprob_start") or 0
            for i, d in enumerate(out.prompt_logprobs[1:], start=1):
                if i <= start and kw.get("prompt_logprob_start"):
                    if d is not None:
                        bad.append(f"prompt_logprob_start={start} but position {i} scored")
                        break
                    continue
                if d is None or out.prompt_token_ids[i] not in d or not (pl <= len(d) <= pl + 1):
                    bad.append(f"prompt_logprobs bad at {i}: {None if d is None else len(d)}")
                    break
    return bad


def _valid_json(t: str) -> bool:
    try:
        v = json.loads(t)
        return isinstance(v, dict) and set(v) == {"a"} and isinstance(v["a"], int)
    except Exception:
        return False


def run_one(ctx: Ctx, raw: dict) -> dict:
    from vllm import SamplingParams
    kw = {}
    for k, v in raw.items():
        if v is None or k == "output_kind_final":
            continue
        rv = resolve(ctx, k, v)
        if rv is not None:
            kw[k] = rv
    kw.setdefault("max_tokens", 16)
    rec = {"raw": {k: (str(v) if not isinstance(v, (int, float, str, bool, type(None), list, dict)) else v) for k, v in raw.items() if v is not None}}
    t = time.time()
    try:
        sp = SamplingParams(**kw)
    except Exception as e:  # noqa: BLE001
        rec.update(outcome="rejected_construct", err=f"{type(e).__name__}: {str(e)[:200]}")
        return rec
    try:
        o = ctx.llm.generate([P], sp, use_tqdm=False)[0]
        rec["violations"] = check(ctx, kw, raw, o)
        rec["outcome"] = "violation" if rec["violations"] else "works"
        if kw.get("seed") is not None and kw.get("temperature", 1.0) > 0:
            o2 = ctx.llm.generate([P], sp, use_tqdm=False)[0]
            if [list(c.token_ids) for c in o2.outputs] != [list(c.token_ids) for c in o.outputs]:
                rec["violations"].append("seed not reproducible (same request alone twice)")
                rec["outcome"] = "violation"
    except Exception as e:  # noqa: BLE001
        name = type(e).__name__
        clean = name in ("ValueError", "VLLMValidationError", "NotImplementedError") or "Validation" in name
        rec.update(outcome="rejected" if clean else "request_error", err=f"{name}: {str(e)[:300]}")
        if not clean:
            rec["tb"] = traceback.format_exc()[-1200:]
    rec["s"] = round(time.time() - t, 2)
    from vllm import SamplingParams as SP
    try:
        c = ctx.llm.generate([CANARY], SP(max_tokens=12, temperature=0), use_tqdm=False)[0]
        alive = list(c.outputs[0].token_ids)
        rec["canary_ok"] = alive == ctx.canary
        if not rec["canary_ok"]:
            rec["canary_got"] = alive
    except Exception as e:  # noqa: BLE001
        rec["canary_ok"] = False
        rec["canary_err"] = f"{type(e).__name__}: {str(e)[:200]}"
    return rec


def main() -> None:
    from vllm import LLM
    model, out = sys.argv[1], sys.argv[2]
    pairs = int(sys.argv[sys.argv.index("--pairs") + 1]) if "--pairs" in sys.argv else 400
    extra = json.loads(sys.argv[sys.argv.index("--extra-engine-json") + 1]) if "--extra-engine-json" in sys.argv else {}
    eng = dict(model=model, max_model_len=1024, gpu_memory_utilization=0.1, max_logprobs=20, **extra)
    llm = LLM(**eng)
    ctx = Ctx(llm, llm.get_tokenizer())
    V = values()
    f = open(out, "w")
    summary = {}
    dead = False

    def emit(rec, phase):
        nonlocal dead
        rec["phase"] = phase
        f.write(json.dumps(rec, default=str) + "\n"); f.flush()
        summary[rec["outcome"]] = summary.get(rec["outcome"], 0) + 1
        if not rec.get("canary_ok", True):
            print("CANARY FAILED", rec, flush=True)
            dead = True
        if rec["outcome"] in ("violation", "request_error"):
            print(rec["outcome"], rec["raw"], rec.get("violations") or rec.get("err"), flush=True)

    rejected_single = set()
    for k, vs in V.items():
        for v in vs:
            if v is None:
                continue
            rec = run_one(ctx, {k: v})
            if rec["outcome"].startswith("rejected"):
                rejected_single.add((k, repr(v)))
            emit(rec, "single")
            if dead:
                break
        if dead:
            break
    if not dead:
        keys = [k for k in V if k != "output_kind_final"]
        V = {k: [v for v in V[k] if (k, repr(v)) not in rejected_single] for k in V}
        print("pairs drop rejected singles:", sorted(rejected_single), flush=True)
        rng = random.Random(1)
        for i, combo in enumerate(AllPairs([V[k] for k in keys])):
            if i >= pairs:
                break
            emit(run_one(ctx, dict(zip(keys, combo))), "pairs")
            if dead:
                break
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
