# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL + ngram speculation: image requests must be refused (HTTP 400 /
validation error) and text requests must match the speculation-off output.
Used to check open PR #1462 (fix for #1364).

  PYTHONPATH=<checkout> python hunt/round5/vlm_spec_refusal.py spec|nospec
"""
import os, sys, base64, io, faulthandler
faulthandler.dump_traceback_later(int(os.environ.get("DUMP_AFTER", "150")), repeat=True, file=open("/tmp/r5/vl_stack.txt", "w"))
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
from vllm import LLM, SamplingParams
spec = sys.argv[1] == "spec"
kw = dict(max_model_len=4096, gpu_memory_utilization=0.3)
if spec:
    kw["speculative_config"] = {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_min": 1, "prompt_lookup_max": 3}
llm = LLM("mlx-community/Qwen3-VL-2B-Instruct-4bit", **kw)
IMG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAJ0lEQVR42u3NsQkAAAjAsP7/tF7hIASyp6lTCQQCgUAgEAgEgi/BAjLD/C5w/SM9AAAAAElFTkSuQmCC"
sp = SamplingParams(temperature=0, max_tokens=64)
import time; t0 = time.time()
try:
    o = llm.chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMG}}, {"type": "text", "text": "What color is this?"}]}], sp)
    print("IMAGE OK", round(time.time() - t0, 1), "s", o[0].outputs[0].finish_reason, len(o[0].outputs[0].token_ids), repr(o[0].outputs[0].text[:80]))
except Exception as e:
    print("IMAGE REJECTED", type(e).__name__, str(e)[:160])
texts = ["Count from 1 to 30 separated by commas.", "Repeat the word metal ten times, then explain what a GPU is in one sentence."]
outs = llm.chat([[{"role": "user", "content": t}] for t in texts], sp)
for o in outs:
    print("TEXT", o.outputs[0].token_ids[:64])
