# SPDX-License-Identifier: Apache-2.0
"""A logprobs request needs a working C++ toolchain, and kills EngineCore without one.

``vllm_metal/v1/sampling/ops/logprobs.py`` wraps ``batched_count_greater_than``
in ``torch.compile`` with the platform's ``simple_compile_backend``
(``inductor``). On the CPU tensors of the Metal sampler, inductor generates
C++ and runs ``clang++`` the first time it sees the graph (cold cache). Any
compile failure propagates out of ``sample_tokens``; the runner records it and
the next step raises, so EngineCore exits.

Each scenario runs in a fresh process with a private ``TMPDIR`` (inductor's
cache root, so the run starts cold as on a new machine):

  nocc    DEVELOPER_DIR points nowhere, so /usr/bin/clang++ (the xcrun shim)
          fails as on a Mac without the Command Line Tools.
  stale   build the precompiled header once, then rewrite the .h as macOS's
          /var/folders cleaner + inductor do (the .h is purged after 3 days
          without access, the .pch is read by every compile and survives,
          and inductor re-creates the .h without rebuilding the .pch); a
          second cold compile then fails on "has been modified since the
          precompiled header".
  control same as nocc / stale but no logprobs requested.

    python hunt/round6/repro_logprobs_compile.py nocc
    python hunt/round6/repro_logprobs_compile.py stale
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

MODEL = os.environ.get("REPRO_MODEL", "Qwen/Qwen3-0.6B")

CHILD = r"""
import os, sys, time
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import vllm_metal
print("vllm_metal from", vllm_metal.__file__, flush=True)
from vllm import LLM, SamplingParams
llm = LLM(model=sys.argv[1], max_model_len=512, gpu_memory_utilization=0.1, enforce_eager=True)
want_lp = sys.argv[2] == "1"
for i in range(2):
    try:
        out = llm.generate(["The capital of France is"],
                           SamplingParams(max_tokens=4, temperature=0.0,
                                          logprobs=1 if want_lp else None))
        print(f"request {i}: OK {out[0].outputs[0].text!r}", flush=True)
    except Exception as exc:
        print(f"request {i}: FAIL {type(exc).__name__}: {str(exc)[:300]}", flush=True)
try:  # a plain request afterwards: is the engine still alive?
    out = llm.generate(["Hello"], SamplingParams(max_tokens=4, temperature=0.0))
    print("request plain-after: OK", flush=True)
except Exception as exc:
    print(f"request plain-after: FAIL {type(exc).__name__}: {str(exc)[:200]}", flush=True)
"""


def run(env_extra: dict, logprobs: bool, tmpdir: str) -> str:
    env = dict(os.environ, TMPDIR=tmpdir, **env_extra)
    env.pop("TORCHINDUCTOR_CACHE_DIR", None)
    p = subprocess.run([sys.executable, "-c", CHILD, MODEL, "1" if logprobs else "0"],
                       env=env, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in (p.stdout + p.stderr).splitlines()
             if ln.startswith(("request", "vllm_metal from"))
             or "has been modified" in ln or "xcrun: error" in ln
             or "EngineDeadError" in ln or "sample_tokens failed" in ln]
    return "\n".join(dict.fromkeys(ln[:300] for ln in lines))


def main() -> None:
    mode = sys.argv[1]
    root = tempfile.mkdtemp(prefix=f"lpcompile-{mode}-", dir="/tmp/r6")
    if mode == "nocc":
        for lp in (False, True):
            d = tempfile.mkdtemp(dir=root)
            print(f"== no toolchain, logprobs={lp}")
            print(run({"DEVELOPER_DIR": "/nonexistent"}, lp, d))
    elif mode == "stale":
        d = tempfile.mkdtemp(dir=root)
        print("== warm: build the precompiled header with a working toolchain")
        print(run({}, True, d))
        hdr_dir = os.path.join(d, f"torchinductor_{os.environ['USER']}", "precompiled_headers")
        headers = [f for f in os.listdir(hdr_dir) if f.endswith(".h")]
        print("headers:", headers)
        time.sleep(1.1)
        for h in headers:  # what purge + re-create leaves behind
            path = os.path.join(hdr_dir, h)
            content = open(path).read()
            os.remove(path)
            open(path, "w").write(content)
        # Cold kernel cache, same header dir: the next run must compile again.
        for name in os.listdir(os.path.dirname(hdr_dir)):
            if name != "precompiled_headers":
                subprocess.run(["rm", "-rf", os.path.join(os.path.dirname(hdr_dir), name)])
        for lp in (False, True):
            print(f"== after header rewrite, logprobs={lp}")
            print(run({}, lp, d))
    print("artifacts under", root)


if __name__ == "__main__":
    main()
