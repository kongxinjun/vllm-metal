# SPDX-License-Identifier: Apache-2.0
"""Abort-heavy and sleep/wake-heavy soak against a running ``vllm serve``.

Each cycle sends a burst of streaming completions, disconnects most of them
mid-stream, optionally sleeps and wakes the engine (needs
``VLLM_SERVER_DEV_MODE=1 --enable-sleep-mode``), then samples the EngineCore
process: phys_footprint (``footprint``), open fds (``lsof``), threads.
Growth across cycles after warm-up points at a leak.

  VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3-0.6B --port 8321 \
      --max-model-len 2048 --enable-sleep-mode
  python hunt/round4/resource_soak.py --port 8321 --cycles 40 --sleep-every 2
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import subprocess
import time

import aiohttp


def engine_pid(port: int) -> int:
    serve = subprocess.run(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.split()
    root = int(serve[0])
    out = subprocess.run(["pgrep", "-P", str(root)], capture_output=True, text=True).stdout.split()
    cmds = {pid: subprocess.run(["ps", "-o", "command=", "-p", pid], capture_output=True, text=True).stdout
            for pid in out}
    for pid, cmd in cmds.items():
        if "EngineCore" in cmd:
            return int(pid)
    raise RuntimeError(f"no EngineCore child of {root}: {cmds}")


def sample(pid: int) -> dict:
    fp = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    m = re.search(r"Footprint:\s+([\d.]+)\s+(\w+)", fp)
    mb = float(m.group(1)) * {"KB": 1 / 1024, "MB": 1, "GB": 1024}.get(m.group(2), 1) if m else -1
    fds = len(subprocess.run(["lsof", "-p", str(pid)], capture_output=True, text=True).stdout.splitlines()) - 1
    threads = len(subprocess.run(["ps", "-M", "-p", str(pid)], capture_output=True, text=True).stdout.splitlines()) - 1
    return {"footprint_mb": round(mb, 1), "fds": fds, "threads": threads}


async def one(session, url, prompt, max_tokens, cut_after):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": max_tokens, "stream": True,
            "temperature": random.choice([0.0, 0.8]), "logprobs": random.choice([None, 2])}
    got = 0
    try:
        async with session.post(url, json=body) as r:
            async for _ in r.content:
                got += 1
                if cut_after is not None and got >= cut_after:
                    return "cut"
    except Exception as exc:  # noqa: BLE001
        return f"err:{type(exc).__name__}"
    return "done"


async def main_async(args):
    base = f"http://127.0.0.1:{args.port}"
    pid = engine_pid(args.port)
    words = open(__file__).read().split()
    log = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as s:
        for c in range(args.cycles):
            tasks = []
            for _ in range(args.burst):
                prompt = " ".join(random.choices(words, k=random.randint(5, 600)))
                cut = random.choice([1, 3, 10, None]) if random.random() < 0.7 else None
                tasks.append(one(s, base + "/v1/completions", prompt, random.randint(4, 200), cut))
            res = await asyncio.gather(*tasks)
            if args.sleep_every and c % args.sleep_every == 0:
                async with s.post(base + "/sleep?level=1") as r:
                    assert r.status == 200, await r.text()
                async with s.post(base + "/wake_up") as r:
                    assert r.status == 200, await r.text()
            await asyncio.sleep(0.5)
            snap = sample(pid) | {"cycle": c, "t": round(time.time(), 1),
                                  "cut": res.count("cut"), "errors": sum(x.startswith("err") for x in res)}
            log.append(snap)
            print(json.dumps(snap), flush=True)
    return log


MODEL = "Qwen/Qwen3-0.6B"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8321)
    ap.add_argument("--cycles", type=int, default=40)
    ap.add_argument("--burst", type=int, default=24)
    ap.add_argument("--sleep-every", type=int, default=2)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    MODEL = a.model
    asyncio.run(main_async(a))
