# SPDX-License-Identifier: Apache-2.0
"""Hour-scale soak against ``vllm serve``, bucketed by request shape.

Round-4 saw EngineCore ``phys_footprint`` grow in steps (+49 MB over 60
cycles). Steps that come from caches warming up on new shapes stop once every
shape was seen; a leak keeps growing. So every cycle uses ONE shape bucket,
buckets rotate, and after a full warm-up rotation each bucket's later visits
must not grow. The footprint is also split by ``footprint`` category
(IOAccelerator = Metal buffers, MALLOC_* = Python / C heaps) so a step can be
attributed.

  VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3-0.6B --port 8361 \
      --max-model-len 4096 --enable-sleep-mode --gpu-memory-utilization 0.08
  python hunt/round6/resource_soak.py --port 8361 --minutes 70 --sleep-every 0 \
      --out /tmp/r6/soak_nosleep.jsonl
  python hunt/round6/resource_soak.py --analyze /tmp/r6/soak_nosleep.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import subprocess
import time
from collections import defaultdict

import aiohttp

MODEL = "Qwen/Qwen3-0.6B"

# name -> (prompt words range, max_tokens range, abort probability, extra body)
BUCKETS = {
    "short": ((5, 40), (4, 32), 0.3, {}),
    "medium": ((200, 600), (16, 128), 0.5, {}),
    "long": ((900, 1500), (8, 64), 0.5, {}),
    "logprobs": ((50, 400), (8, 64), 0.3, {"logprobs": 5}),
    "prompt_lp": ((50, 300), (4, 16), 0.0, {"prompt_logprobs": 2}),
    "n2_seed": ((20, 300), (16, 96), 0.3, {"n": 2, "seed": 7, "temperature": 0.9}),
    "abort_storm": ((100, 1200), (200, 400), 0.95, {}),
}


def engine_pid(port: int) -> int:
    serve = subprocess.run(
        ["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"], capture_output=True, text=True
    ).stdout.split()
    root = int(serve[0])
    out = subprocess.run(["pgrep", "-P", str(root)], capture_output=True, text=True).stdout.split()
    for pid in out:
        cmd = subprocess.run(["ps", "-o", "command=", "-p", pid], capture_output=True, text=True).stdout
        if "EngineCore" in cmd:
            return int(pid)
    raise RuntimeError(f"no EngineCore child of {root}")


_UNITS = {"B": 1 / 2**20, "KB": 1 / 1024, "MB": 1, "GB": 1024}


def _mb(text: str) -> float:
    m = re.match(r"([\d.]+)\s*(\w+)", text.strip())
    return float(m.group(1)) * _UNITS.get(m.group(2), 1) if m else 0.0


def sample(pid: int) -> dict:
    fp = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    m = re.search(r"Footprint:\s+([\d.]+\s+\w+)", fp)
    cats = {}
    for line in fp.splitlines():
        parts = re.match(r"\s*([\d.]+ \w+)\s+([\d.]+ \w+)\s+([\d.]+ \w+)\s+(\d+)\s+(.+)$", line)
        if parts and parts.group(5).strip() != "TOTAL":
            dirty = _mb(parts.group(1))
            if dirty >= 1:
                cats[parts.group(5).strip()] = round(dirty, 1)
    fds = len(subprocess.run(["lsof", "-p", str(pid)], capture_output=True, text=True).stdout.splitlines()) - 1
    threads = len(subprocess.run(["ps", "-M", "-p", str(pid)], capture_output=True, text=True).stdout.splitlines()) - 1
    return {"footprint_mb": round(_mb(m.group(1)), 1) if m else -1, "fds": fds,
            "threads": threads, "cats": cats}


async def one(session, url, body, cut_after):
    got = 0
    try:
        async with session.post(url, json=body) as r:
            if r.status != 200:
                return f"http{r.status}"
            async for _ in r.content:
                got += 1
                if cut_after is not None and got >= cut_after:
                    return "cut"
    except Exception as exc:  # noqa: BLE001 - record the client-side type
        return f"err:{type(exc).__name__}"
    return "done"


def build(bucket: str, words: list[str], rng: random.Random):
    (wlo, whi), (tlo, thi), p_abort, extra = BUCKETS[bucket]
    body = {"model": MODEL, "prompt": " ".join(rng.choices(words, k=rng.randint(wlo, whi))),
            "max_tokens": rng.randint(tlo, thi), "temperature": 0.0, **extra}
    if "prompt_logprobs" not in extra:
        body["stream"] = True
    cut = rng.choice([1, 2, 5, 20]) if body.get("stream") and rng.random() < p_abort else None
    return body, cut


async def main_async(args):
    base = f"http://127.0.0.1:{args.port}"
    pid = engine_pid(args.port)
    words = open(__file__).read().split() * 3
    rng = random.Random(args.seed)
    names = list(BUCKETS)
    deadline = time.time() + args.minutes * 60
    c = 0
    with open(args.out, "a") as fh:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as s:
            while time.time() < deadline:
                bucket = names[c % len(names)]
                # prompt_logprobs materialises [tokens, vocab] float32 per request
                # (~2.6 GB for 16 requests); keep that bucket small.
                burst = 4 if bucket == "prompt_lp" else args.burst
                reqs = [build(bucket, words, rng) for _ in range(burst)]
                url = base + "/v1/completions"
                res = await asyncio.gather(*(one(s, url, b, cut) for b, cut in reqs))
                slept = bool(args.sleep_every and c % args.sleep_every == 0)
                if slept:
                    async with s.post(base + "/sleep?level=1") as r:
                        assert r.status == 200, await r.text()
                    async with s.post(base + "/wake_up") as r:
                        assert r.status == 200, await r.text()
                await asyncio.sleep(1.0)
                snap = sample(pid) | {"cycle": c, "bucket": bucket, "slept": slept,
                                      "t": round(time.time(), 1),
                                      "res": {k: res.count(k) for k in set(res)}}
                fh.write(json.dumps(snap) + "\n")
                fh.flush()
                c += 1


def analyze(path: str) -> None:
    rows = [json.loads(x) for x in open(path)]
    n_b = len(BUCKETS)
    print(f"{len(rows)} cycles, {rows[-1]['t'] - rows[0]['t']:.0f}s; footprint "
          f"{rows[0]['footprint_mb']} -> {rows[-1]['footprint_mb']} MB; fds "
          f"{rows[0]['fds']} -> {rows[-1]['fds']}; threads {rows[0]['threads']} -> {rows[-1]['threads']}")
    errs = defaultdict(int)
    for r in rows:
        for k, v in r["res"].items():
            if k not in ("done", "cut"):
                errs[k] += v
    print("non-ok client results:", dict(errs))
    by = defaultdict(list)
    for r in rows[n_b:]:  # skip the first full rotation (warm-up)
        by[r["bucket"]].append(r["footprint_mb"])
    for b, xs in by.items():
        half = len(xs) // 2
        print(f"  {b:12s} visits={len(xs):3d} first={xs[0]:8.1f} mid={xs[half]:8.1f} "
              f"last={xs[-1]:8.1f} max={max(xs):8.1f} 2nd-half growth={xs[-1] - xs[half]:+.1f}")
    first, last = rows[n_b]["cats"], rows[-1]["cats"]
    deltas = {k: round(last.get(k, 0) - first.get(k, 0), 1) for k in set(first) | set(last)}
    print("category deltas after warm-up (MB):",
          dict(sorted(((k, v) for k, v in deltas.items() if abs(v) >= 1), key=lambda kv: -abs(kv[1]))))
    # Step attribution: which bucket was running when the footprint stepped up.
    steps = defaultdict(float)
    for a, b in zip(rows, rows[1:]):
        d = b["footprint_mb"] - a["footprint_mb"]
        if d > 2:
            steps[b["bucket"]] += d
    print("upward steps by bucket (MB):", {k: round(v, 1) for k, v in steps.items()})


def trend(path: str, window: int = 49) -> None:
    """Window minima: total footprint and the resident base without the KV pool
    (IOAccelerator) and transient logits/logprob tensors (Malloc Large)."""
    rows = [json.loads(x) for x in open(path) if '"footprint_mb": -1' not in x]
    print(f"{len(rows)} cycles; window = {window} cycles")
    for i in range(0, len(rows) - window + 1, window):
        w = rows[i:i + window]
        base = [r["footprint_mb"] - r["cats"].get("IOAccelerator (graphics)", 0)
                - r["cats"].get("Malloc Large", 0) for r in w]
        small = [r["cats"].get("Malloc Small", 0) + r["cats"].get("Untagged", 0) for r in w]
        print(f"  cycles {w[0]['cycle']:4d}-{w[-1]['cycle']:4d}: min footprint {min(r['footprint_mb'] for r in w):7.1f}"
              f"  min base {min(base):7.1f}  median base {sorted(base)[len(base) // 2]:7.1f}"
              f"  malloc-small+untagged {min(small):6.1f}..{max(small):6.1f}"
              f"  fds {max(r['fds'] for r in w)} threads {max(r['threads'] for r in w)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8361)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--burst", type=int, default=16)
    ap.add_argument("--sleep-every", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default="/tmp/r6/soak.jsonl")
    ap.add_argument("--analyze")
    ap.add_argument("--trend")
    a = ap.parse_args()
    if a.trend:
        trend(a.trend)
    elif a.analyze:
        analyze(a.analyze)
    else:
        MODEL = a.model
        asyncio.run(main_async(a))
