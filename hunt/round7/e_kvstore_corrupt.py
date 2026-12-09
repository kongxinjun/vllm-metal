"""Corrupt fs-tier KV block files between restarts; outputs must stay correct or the engine must recompute.
  e_kvstore_corrupt.py <model> <mode: truncate|garbage|none>"""
import json, os, random, re, shutil, signal, subprocess, sys, time, urllib.request
MODEL, MODE = sys.argv[1], sys.argv[2]
ROOT = "/tmp/r7/kvstore"; PORT = 8382
PROMPTS = [f"Document {i}: " + " ".join(f"token{(i * 37 + j) % 997}" for j in range(300)) + " Summary:" for i in range(4)]
def start():
    cfg = json.dumps({"kv_connector_extra_config": {"secondary_tiers": [{"type": "fs", "root_dir": ROOT, "max_size_gib": 2}]}})
    log = open(f"/tmp/r7/logs/kvstore_{MODE}.log", "a")
    p = subprocess.Popen(["vllm", "serve", MODEL, "--port", str(PORT), "--host", "127.0.0.1", "--max-model-len", "2048",
                          "--gpu-memory-utilization", "0.1", "--kv-offloading-size", "0.5", "--kv-transfer-config", cfg],
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(200):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1); return p
        except Exception:
            if p.poll() is not None: raise RuntimeError("server died")
            time.sleep(1)
def ask(p):
    out = []
    for pr in PROMPTS:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", data=json.dumps({"model": MODEL, "prompt": pr, "max_tokens": 16, "temperature": 0}).encode(), headers={"content-type": "application/json"})
        try:
            out.append(json.loads(urllib.request.urlopen(req, timeout=120).read())["choices"][0]["text"])
        except Exception as e:
            out.append(f"ERR {type(e).__name__}: {e}")
    return out
def ext_hits():
    m = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=5).read().decode()
    vals = [float(x) for x in re.findall(r'^vllm:external_prefix_cache_hits_total\{[^}]*\} ([0-9.e+]+)', m, re.M)]
    return sum(vals)
def stop(p):
    os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=60)
shutil.rmtree(ROOT, ignore_errors=True)
p = start(); cold = ask(p); time.sleep(3); stop(p)
files = [os.path.join(d, f) for d, _, fs in os.walk(ROOT) for f in fs if not f.endswith(".json")]
rng = random.Random(0); rng.shuffle(files)
n = len(files) // 2
for f in files[:n]:
    if MODE == "truncate":
        os.truncate(f, os.path.getsize(f) // 2)
    elif MODE == "garbage":
        sz = os.path.getsize(f)
        with open(f, "r+b") as fh: fh.write(os.urandom(sz))
p = start(); warm = ask(p); hits = ext_hits(); alive = ask(p)[:1]; stop(p)
print("RESULT", json.dumps({"mode": MODE, "block_files": len(files), "corrupted": n if MODE != "none" else 0, "external_hits": hits,
                            "same_as_cold": [a == b for a, b in zip(cold, warm)], "warm": [w[:40] for w in warm], "cold": [c[:40] for c in cold]}), flush=True)
