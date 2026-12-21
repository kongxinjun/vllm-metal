"""Drive a running server with rounds of mixed requests and record the
EngineCore memory footprint after each round, to spot steady growth.

  python leak_probe.py --port 8321 --model M --rounds 20 --out mem.csv
"""

import argparse
import concurrent.futures as cf
import json
import random
import re
import subprocess
import time
import urllib.request


def post(port, path, body, timeout=600):
    req = urllib.request.Request(
        f"http://localhost:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def stream_and_abort(port, body, n_chunks):
    """Open a streaming request and drop the connection after n_chunks."""
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/completions",
        data=json.dumps({**body, "stream": True}).encode(),
        headers={"Content-Type": "application/json"},
    )
    r = urllib.request.urlopen(req, timeout=600)
    for _ in range(n_chunks):
        r.readline()
    r.close()


def engine_pids():
    out = subprocess.run(["pgrep", "-f", "VLLM::EngineCore|EngineCore"], capture_output=True, text=True).stdout
    return [int(p) for p in out.split()]


def footprint(pid):
    out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    m = re.search(r"phys_footprint:\s*([\d.]+)\s*([KMG]B)", out)
    if not m:
        m = re.search(r"Footprint:\s*([\d.]+)\s*([KMG]B)", out)
    if not m:
        return None
    scale = {"KB": 1 / 1024, "MB": 1, "GB": 1024}[m.group(2)]
    return float(m.group(1)) * scale


def one_round(port, model, rng, concurrency):
    jobs = []
    for i in range(concurrency * 4):
        n = rng.choice([8, 64, 400, 1500])
        prompt = " ".join(rng.choice(["alpha", "beta", "gamma", "delta", str(rng.random())]) for _ in range(n))
        body = {
            "model": model,
            "prompt": prompt,
            "max_tokens": rng.choice([1, 16, 64]),
            "temperature": rng.choice([0, 0.8]),
            "logprobs": rng.choice([None, 3]),
            "seed": rng.choice([None, 7]),
        }
        if i % 5 == 4:
            jobs.append(("abort", body))
        else:
            jobs.append(("plain", body))

    def run(job):
        kind, body = job
        if kind == "abort":
            stream_and_abort(port, {**body, "max_tokens": 200}, 3)
            return 200
        return post(port, "/v1/completions", body)[0]

    with cf.ThreadPoolExecutor(concurrency) as ex:
        return list(ex.map(run, jobs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = random.Random(0)
    pids = engine_pids()
    print("engine pids", pids)
    with open(args.out, "w") as f:
        f.write("round,elapsed_s,statuses,footprint_mb\n")
        t0 = time.time()
        for r in range(args.rounds):
            st = one_round(args.port, args.model, rng, args.concurrency)
            time.sleep(1)
            fp = [footprint(p) for p in pids]
            line = f"{r},{time.time() - t0:.0f},{sorted(set(st))},{fp}"
            print(line, flush=True)
            f.write(line + "\n")


if __name__ == "__main__":
    main()
