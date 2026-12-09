"""Lifecycle stress against `vllm serve`: aborts mid-prefill / mid-spec-decode,
sleep/wake interleaved with traffic, LoRA load/unload under traffic, shutdown
with in-flight requests. After every phase: /health, a canary greedy request
must match its baseline, and EngineCore fds/threads/RSS are recorded.

  e_lifecycle.py <scenario> [--model M] [--port P] [-- extra serve args]
scenarios: abort_prefill, abort_spec, sleep_interleave, lora_churn, api_servers, shutdown_inflight
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time

import aiohttp
import psutil

LONG = " ".join(f"item{i}" for i in range(700))
CANARY = {"prompt": "def fibonacci(n):", "max_tokens": 16, "temperature": 0}


def start(model: str, port: int, extra: list[str], env_extra: dict | None = None) -> subprocess.Popen:
    env = dict(os.environ, VLLM_SERVER_DEV_MODE="1", **(env_extra or {}))
    if "--enable-lora" in extra:
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
    log = open(f"/tmp/r7/logs/life_{port}.log", "w")
    p = subprocess.Popen(["vllm", "serve", model, "--port", str(port), "--host", "127.0.0.1", "--max-model-len", "2048",
                          "--gpu-memory-utilization", "0.1", *extra], stdout=log, stderr=subprocess.STDOUT, env=env,
                         start_new_session=True)
    for _ in range(300):
        if p.poll() is not None:
            raise RuntimeError(f"server exited rc={p.returncode}")
        try:
            import urllib.request
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return p
        except Exception:
            time.sleep(1)
    raise RuntimeError("server did not start")


def engine_procs(p: subprocess.Popen) -> list[psutil.Process]:
    try:
        return [c for c in psutil.Process(p.pid).children(recursive=True) if "python" in c.name().lower() or "EngineCore" in " ".join(c.cmdline())]
    except psutil.Error:
        return []


def stats(p: subprocess.Popen) -> dict:
    out = {}
    for c in engine_procs(p) + [psutil.Process(p.pid)]:
        try:
            out[c.pid] = {"fds": c.num_fds(), "threads": c.num_threads(), "rss_mb": c.memory_info().rss >> 20}
        except psutil.Error:
            pass
    return out


async def post(s, port, path, body, timeout=60):
    async with s.post(f"http://127.0.0.1:{port}{path}", json=body, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
        txt = await r.text()
        return r.status, txt


async def canary(s, port, model):
    st, txt = await post(s, port, "/v1/completions", {"model": model, **CANARY})
    return st, (json.loads(txt)["choices"][0]["text"] if st == 200 else txt[:200])


async def stream_and_cut(s, port, body, cut_after_s):
    try:
        async with s.post(f"http://127.0.0.1:{port}/v1/completions", json={**body, "stream": True},
                          timeout=aiohttp.ClientTimeout(total=120)) as r:
            t0 = time.time()
            async for _ in r.content:
                if time.time() - t0 > cut_after_s:
                    break
    except Exception as e:  # noqa: BLE001
        return type(e).__name__
    return "cut"


async def health(s, port):
    try:
        async with s.get(f"http://127.0.0.1:{port}/health", timeout=aiohttp.ClientTimeout(total=5)) as r:
            return r.status
    except Exception as e:  # noqa: BLE001
        return type(e).__name__


async def scenario(name: str, port: int, model: str, p: subprocess.Popen) -> dict:
    rep = {"scenario": name, "phases": []}
    async with aiohttp.ClientSession() as s:
        st, base = await canary(s, port, model)
        rep["baseline"] = (st, base)
        rep["stats0"] = stats(p)

        async def check(phase, **kw):
            h = await health(s, port)
            try:
                st, txt = await asyncio.wait_for(canary(s, port, model), 60)
            except asyncio.TimeoutError:
                st, txt = "timeout", None
            ph = {"phase": phase, "health": h, "canary_status": st, "canary_same": txt == base, **kw, "stats": stats(p)}
            rep["phases"].append(ph)
            print(json.dumps({k: v for k, v in ph.items() if k != "stats"}), flush=True)
            return ph

        if name in ("abort_prefill", "abort_spec"):
            for rnd in range(6):
                body = {"model": model, "prompt": LONG + f" round {rnd}", "max_tokens": 200, "temperature": 0}
                cuts = await asyncio.gather(*[stream_and_cut(s, port, {**body, "prompt": body["prompt"] + str(i)}, 0.05 + 0.1 * (i % 5)) for i in range(16)])
                await asyncio.sleep(1)
                await check(f"round{rnd}", cuts=sorted(set(cuts)))
        elif name == "sleep_interleave":
            for rnd in range(5):
                tasks = [asyncio.create_task(post(s, port, "/v1/completions", {"model": model, "prompt": LONG[: 300 * (i + 1)], "max_tokens": 64, "temperature": 0}, timeout=90)) for i in range(6)]
                await asyncio.sleep(0.3)
                sl = await post(s, port, "/sleep?level=1", {})
                during = await asyncio.gather(*[asyncio.wait_for(post(s, port, "/v1/completions", {"model": model, **CANARY}, timeout=10), 12)], return_exceptions=True)
                wk = await post(s, port, "/wake_up", {})
                res = await asyncio.gather(*tasks, return_exceptions=True)
                await check(f"round{rnd}", sleep=sl[0], wake=wk[0],
                            during=[type(x).__name__ if isinstance(x, BaseException) else x[0] for x in during],
                            inflight=[type(x).__name__ if isinstance(x, BaseException) else x[0] for x in res])
        elif name == "lora_churn":
            ad = os.environ["R7_LORA_DIR"]
            for rnd in range(6):
                ld = asyncio.create_task(post(s, port, "/v1/load_lora_adapter", {"lora_name": f"a{rnd}", "lora_path": ad}))
                reqs = [asyncio.create_task(post(s, port, "/v1/completions", {"model": f"a{max(rnd - 1, 0)}" if rnd else model, "prompt": "Hello " * (i + 3), "max_tokens": 24, "temperature": 0}, timeout=60)) for i in range(8)]
                lr = await ld
                cut = await stream_and_cut(s, port, {"model": f"a{rnd}", "prompt": LONG, "max_tokens": 64}, 0.2)
                if rnd >= 2:
                    ul = await post(s, port, "/v1/unload_lora_adapter", {"lora_name": f"a{rnd - 2}"})
                else:
                    ul = (None, "")
                res = await asyncio.gather(*reqs, return_exceptions=True)
                await check(f"round{rnd}", load=lr[0], unload=ul[0], reqs=sorted({type(x).__name__ if isinstance(x, BaseException) else x[0] for x in res}))
        elif name == "api_servers":
            res = await asyncio.gather(*[post(s, port, "/v1/completions", {"model": model, "prompt": f"Count {i}", "max_tokens": 16, "temperature": 0}) for i in range(32)], return_exceptions=True)
            await check("burst", statuses=sorted({type(x).__name__ if isinstance(x, BaseException) else x[0] for x in res}))
        elif name == "shutdown_inflight":
            tasks = [asyncio.create_task(post(s, port, "/v1/completions", {"model": model, "prompt": LONG[: 200 * (i + 1)], "max_tokens": 300, "temperature": 0}, timeout=120)) for i in range(8)]
            await asyncio.sleep(1.0)
            kids = [c.pid for c in psutil.Process(p.pid).children(recursive=True)]
            t0 = time.time()
            os.killpg(p.pid, signal.SIGTERM)
            res = await asyncio.gather(*tasks, return_exceptions=True)
            try:
                p.wait(timeout=60)
                rep["exit"] = {"rc": p.returncode, "s": round(time.time() - t0, 1)}
            except subprocess.TimeoutExpired:
                rep["exit"] = {"rc": "hung", "s": 60}
            time.sleep(2)
            rep["leftover_children"] = [k for k in kids if psutil.pid_exists(k) and psutil.Process(k).status() != psutil.STATUS_ZOMBIE]
            rep["inflight"] = sorted({type(x).__name__ if isinstance(x, BaseException) else str(x[0]) for x in res})
            print(json.dumps({k: rep[k] for k in ("exit", "leftover_children", "inflight")}), flush=True)
    return rep


def main() -> None:
    name = sys.argv[1]
    args = sys.argv[2:]
    extra = args[args.index("--") + 1:] if "--" in args else []
    model = args[args.index("--model") + 1] if "--model" in args else "/tmp/r7/models/tiny_qwen3"
    port = int(args[args.index("--port") + 1]) if "--port" in args else 8372
    p = start(model, port, extra)
    try:
        rep = asyncio.run(scenario(name, port, model, p))
        with open("/tmp/r7/logs/lifecycle.jsonl", "a") as f:
            f.write(json.dumps(rep, default=str) + "\n")
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
