"""Environment matrix: each case starts a fresh in-process engine in a subprocess
with a modified environment / model path and runs a request mix.

  e_env.py run <out.jsonl> [case ...]
  e_env.py case <json>
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

TINY = "/tmp/r7/models/tiny_qwen3"


def request_mix(llm) -> dict:
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    res = {}
    mix = {
        "greedy": SamplingParams(max_tokens=8, temperature=0),
        "logprobs": SamplingParams(max_tokens=4, logprobs=3),
        "prompt_logprobs": SamplingParams(max_tokens=2, prompt_logprobs=2),
        "penalties": SamplingParams(max_tokens=8, repetition_penalty=1.3, presence_penalty=0.5, frequency_penalty=0.5),
        "logit_bias": SamplingParams(max_tokens=4, logit_bias={100: 50.0}),
        "allowed": SamplingParams(max_tokens=4, allowed_token_ids=[100, 200, 300]),
        "bad_words": SamplingParams(max_tokens=8, bad_words=["the"]),
        "seeded": SamplingParams(max_tokens=8, temperature=1.0, seed=7, top_k=20, top_p=0.9, min_p=0.05),
        "n2": SamplingParams(max_tokens=4, n=2, temperature=1.0),
        "min_tokens": SamplingParams(max_tokens=8, min_tokens=4),
        "json": SamplingParams(max_tokens=24, structured_outputs=StructuredOutputsParams(json={"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]})),
        "grammar": SamplingParams(max_tokens=4, structured_outputs=StructuredOutputsParams(grammar='root ::= "yes" | "no"')),
    }
    for name, sp in mix.items():
        try:
            o = llm.generate(["Hello world, this is"], sp, use_tqdm=False)[0]
            res[name] = "ok"
        except BaseException as e:  # noqa: BLE001
            res[name] = f"{type(e).__name__}: {str(e)[:200]}"
            try:
                llm.generate(["ping"], SamplingParams(max_tokens=2), use_tqdm=False)
            except BaseException as e2:  # noqa: BLE001
                res[name + "_then_dead"] = f"{type(e2).__name__}: {str(e2)[:120]}"
                break
    return res


def worker(case: dict) -> dict:
    from vllm import LLM
    kw = dict(max_model_len=512, gpu_memory_utilization=0.1)
    kw.update(case.get("kw", {}))
    t = time.time()
    try:
        llm = LLM(model=case["model"], **kw)
    except BaseException as e:  # noqa: BLE001
        root = e
        while root.__cause__ is not None:
            root = root.__cause__
        return {"outcome": "startup_error", "err": f"{type(e).__name__}: {str(e)[:300]}", "root": f"{type(root).__name__}: {str(root)[:300]}"}
    out = {"startup_s": round(time.time() - t, 1)}
    if case.get("mix", True):
        out["mix"] = request_mix(llm)
        bad = {k: v for k, v in out["mix"].items() if v != "ok"}
        out["outcome"] = "works" if not bad else "request_errors"
    else:
        out["outcome"] = "works"
    return out


def cases() -> list[dict]:
    base = "/tmp/r7/envcases"
    os.makedirs(base, exist_ok=True)
    c = []
    # 1. No toolchain, cold caches.
    c.append({"name": "no_toolchain_cold_tmp", "model": TINY,
              "env": {"DEVELOPER_DIR": "/nonexistent", "TMPDIR": tempfile.mkdtemp(dir=base),
                      "TORCHINDUCTOR_CACHE_DIR": tempfile.mkdtemp(dir=base)}})
    # 2. Read-only model dir and read-only HF cache.
    ro = os.path.join(base, "ro_model")
    if not os.path.exists(ro):
        shutil.copytree(TINY, ro)
        subprocess.run(["chmod", "-R", "a-w", ro], check=True)
    rohf = os.path.join(base, "ro_hf")
    os.makedirs(rohf, exist_ok=True)
    subprocess.run(["chmod", "a-w", rohf], check=True)
    c.append({"name": "readonly_model_dir_and_hf_home", "model": ro, "env": {"HF_HOME": rohf}})
    # 3. Read-only TMPDIR.
    rotmp = os.path.join(base, "ro_tmp")
    os.makedirs(rotmp, exist_ok=True)
    subprocess.run(["chmod", "a-w", rotmp], check=True)
    c.append({"name": "readonly_tmpdir", "model": TINY, "env": {"TMPDIR": rotmp}})
    # 4. Offline with a cached repo id (real Qwen3-0.6B in the HF cache).
    c.append({"name": "hf_offline_repo_id", "model": "Qwen/Qwen3-0.6B", "env": {"HF_HUB_OFFLINE": "1"}, "mix": False})
    c.append({"name": "hf_offline_repo_id_mlx", "model": "mlx-community/Qwen3.5-0.8B-4bit", "env": {"HF_HUB_OFFLINE": "1"}, "mix": False})
    # 5. Odd model paths.
    sp = os.path.join(base, "dir with space", "模型 ü")
    if not os.path.exists(sp):
        os.makedirs(os.path.dirname(sp), exist_ok=True)
        shutil.copytree(TINY, sp)
    c.append({"name": "path_space_nonascii", "model": sp})
    ln = os.path.join(base, "link_to_tiny")
    if not os.path.islink(ln):
        os.symlink(TINY, ln)
    c.append({"name": "path_symlink_dir", "model": ln})
    lnf = os.path.join(base, "linkfiles")
    if not os.path.exists(lnf):
        os.makedirs(lnf)
        for f in os.listdir(TINY):
            os.symlink(os.path.join(TINY, f), os.path.join(lnf, f))
    c.append({"name": "path_symlinked_files", "model": lnf})
    c.append({"name": "path_relative", "model": "models/tiny_qwen3"})
    c.append({"name": "path_trailing_slash", "model": TINY + "/"})
    # 6. Memory-utilization edges.
    for g in [0.0, 0.001, 0.99, 1.0]:
        c.append({"name": f"gmu={g}", "model": TINY, "kw": {"gpu_memory_utilization": g}, "mix": False})
    c.append({"name": "kv_cache_memory_bytes=1", "model": TINY, "kw": {"kv_cache_memory_bytes": 1}, "mix": False})
    c.append({"name": "max_model_len>max_pos", "model": TINY, "kw": {"max_model_len": 100000}, "mix": False})
    return c


def run(out: str, only: list[str]) -> None:
    for case in cases():
        if only and case["name"] not in only:
            continue
        env = dict(os.environ)
        env.update(case.get("env", {}))
        t = time.time()
        try:
            cp = subprocess.run([sys.executable, __file__, "case", json.dumps(case)], env=env, capture_output=True,
                                text=True, timeout=300, cwd="/tmp/r7", start_new_session=True)
            line = [l for l in cp.stdout.splitlines() if l.startswith("RESULT ")]
            r = json.loads(line[-1][7:]) if line else {"outcome": "worker_died", "rc": cp.returncode, "stderr": cp.stderr[-1500:]}
        except subprocess.TimeoutExpired:
            r = {"outcome": "timeout"}
            subprocess.run(["pkill", "-f", "e_env.py case"], check=False)
        r.update(name=case["name"], wall_s=round(time.time() - t, 1))
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"{case['name']:32s} {r['outcome']:15s} {r.get('err', '')[:150]} {r.get('mix') if r.get('outcome') == 'request_errors' else ''}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "case":
        print("RESULT " + json.dumps(worker(json.loads(sys.argv[2]))), flush=True)
        os._exit(0)
    run(sys.argv[2], sys.argv[3:])
