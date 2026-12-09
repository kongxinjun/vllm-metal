"""Tiny random checkpoints per architecture: vllm-metal vs mlx_lm, float32.

For each HF model_type, build a tiny random model with transformers, save it in
float32 with the Qwen3 tokenizer, then compare teacher-forced prompt logprobs
and an 8-token greedy continuation between mlx_lm (reference) and vllm-metal.

  arch_sweep.py run <out.jsonl> [names...]
  arch_sweep.py build <name>        (subprocess)
  arch_sweep.py ref <name>          (subprocess)
  arch_sweep.py vllm <name>         (subprocess)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/tmp/r7/models/arch")
VOCAB = 151936
PROMPT = [(i * 7919 + 13) % 20000 + 100 for i in range(48)]
N_DECODE = 8
BASE = dict(vocab_size=VOCAB, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_position_embeddings=2048,
            initializer_range=0.08, bos_token_id=151643, eos_token_id=151645, pad_token_id=151643,
            tie_word_embeddings=False)
MOE = dict(num_experts=4, num_local_experts=4, num_experts_per_tok=2, moe_intermediate_size=128)

SPECS: dict[str, dict] = {
    "llama": {}, "mistral": {"sliding_window": None}, "qwen2": {}, "qwen3": {},
    "qwen3_moe": MOE, "qwen2_moe": {**MOE, "shared_expert_intermediate_size": 128},
    "mixtral": MOE, "gemma": {"tie_word_embeddings": True}, "gemma2": {"query_pre_attn_scalar": 64, "sliding_window": 16, "tie_word_embeddings": True},
    "gemma3_text": {"query_pre_attn_scalar": 64, "sliding_window": 16, "sliding_window_pattern": 2,
                    "layer_types": ["sliding_attention", "full_attention"] * 2},
    "cohere": {"use_qk_norm": False, "tie_word_embeddings": True}, "cohere2": {"tie_word_embeddings": True, "sliding_window": 16, "sliding_window_pattern": 2,
                                                   "layer_types": ["sliding_attention", "full_attention"] * 2},
    "phi3": {}, "stablelm": {}, "starcoder2": {}, "olmo": {}, "olmo2": {}, "olmo3": {"sliding_window": 16},
    "granite": {"attention_multiplier": 0.1, "residual_multiplier": 0.5, "embedding_multiplier": 2.0, "logits_scaling": 4.0},
    "granitemoe": {**MOE, "attention_multiplier": 0.1},
    "exaone4": {"sliding_window": 16, "sliding_window_pattern": 2,
                "layer_types": ["sliding_attention", "full_attention"] * 2},
    "smollm3": {"no_rope_layer_interval": 2},
    "glm4": {"partial_rotary_factor": 0.5}, "glm": {"partial_rotary_factor": 0.5},
    "ernie4_5": {}, "seed_oss": {}, "apertus": {}, "arcee": {}, "helium": {},
    "hunyuan_v1_dense": {}, "minicpm": {}, "nemotron": {"partial_rotary_factor": 0.5},
    "llama4_text": {"interleave_moe_layer_step": 1, "no_rope_layers": [1, 0, 1, 0], "attn_temperature_tuning": True,
                    "floor_scale": 4, "attn_scale": 0.5, "intermediate_size_mlp": 512, "num_local_experts": 2,
                    "intermediate_size": 128, "use_qk_norm": True},
    "afmoe": {**MOE, "global_attn_every_n_layers": 2, "sliding_window": 16},
    "dots1": {**MOE, "first_k_dense_replace": 1, "n_routed_experts": 4, "n_shared_experts": 1},
    "gpt_oss": {**MOE, "sliding_window": 16, "layer_types": ["sliding_attention", "full_attention"] * 2},
    "internlm3": {}, "phimoe": MOE, "bitnet": {},
}


def build(name: str) -> None:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM

    mt = name
    cfg_kw = {**BASE, **SPECS[name]}
    cfg = AutoConfig.for_model(mt, **cfg_kw)
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 1 and not p.abs().sum():  # zero-initialized biases/norm offsets
                p.normal_(0, 0.05)
    dst = ROOT / name
    m.save_pretrained(dst)
    src = Path(snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True))
    for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
        shutil.copy(src / f, dst / f)
    print("BUILT", m.config.architectures)


def ref(name: str) -> None:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, _ = load(str(ROOT / name))
    model.set_dtype(mx.float32)
    x = mx.array([PROMPT])
    logits = model(x).astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    tf = [lp[0, i, PROMPT[i + 1]].item() for i in range(len(PROMPT) - 1)]
    cache = make_prompt_cache(model)
    out = model(x, cache=cache)
    toks = []
    nxt = mx.argmax(out[0, -1]).item()
    for _ in range(N_DECODE):
        toks.append(nxt)
        out = model(mx.array([[nxt]]), cache=cache)
        nxt = mx.argmax(out[0, -1]).item()
    print("REF " + json.dumps({"tf": tf, "greedy": toks, "module": type(model).__module__}))


def vllm_run(name: str) -> None:
    import vllm_metal
    from vllm import LLM, SamplingParams

    llm = LLM(model=str(ROOT / name), dtype="float32", max_model_len=512, gpu_memory_utilization=0.1,
              enable_prefix_caching=False, max_num_seqs=4)
    o = llm.generate([{"prompt_token_ids": PROMPT}],
                     SamplingParams(max_tokens=N_DECODE, temperature=0, prompt_logprobs=0), use_tqdm=False)[0]
    tf = [d[PROMPT[i + 1]].logprob for i, d in enumerate(o.prompt_logprobs[1:])]
    print("VLLM " + json.dumps({"tf": tf, "greedy": list(o.outputs[0].token_ids), "vm": vllm_metal.__file__}))


def _sub(stage: str, name: str, timeout: int = 300) -> tuple[str | None, str]:
    try:
        cp = subprocess.run([sys.executable, __file__, stage, name], capture_output=True, text=True,
                            timeout=timeout, cwd="/tmp/r7")
    except subprocess.TimeoutExpired:
        subprocess.run(["pkill", "-f", f"arch_sweep.py {stage} {name}"], check=False)
        return None, "TIMEOUT"
    tag = {"build": "BUILT", "ref": "REF ", "vllm": "VLLM "}[stage]
    line = [l for l in cp.stdout.splitlines() if l.startswith(tag)]
    tail = "\n".join(l for l in cp.stderr.splitlines() if "Error" in l or "error" in l or "raise" in l)[-1500:]
    return (line[-1][len(tag):] if line else None), (tail or cp.stderr[-1500:])


def run(out: str, names: list[str]) -> None:
    for name in names or list(SPECS):
        t = time.time()
        r: dict = {"name": name}
        if not (ROOT / name / "config.json").exists():
            b, err = _sub("build", name)
            if b is None:
                r.update(outcome="build_failed", err=err[-400:])
        if "outcome" not in r:
            rr, err = _sub("ref", name)
            if rr is None:
                r.update(outcome="ref_failed", err=err[-400:])
            else:
                ref_d = json.loads(rr)
                vv, err = _sub("vllm", name)
                if vv is None:
                    r.update(outcome="vllm_failed", err=err[-600:], module=ref_d["module"])
                else:
                    v = json.loads(vv)
                    d = [abs(a - b) for a, b in zip(v["tf"], ref_d["tf"])]
                    r.update(module=ref_d["module"], max_tf_diff=max(d), mean_tf_diff=sum(d) / len(d),
                             first_bad=next((i for i, x in enumerate(d) if x > 1e-3), None),
                             greedy_match=v["greedy"] == ref_d["greedy"], ref_greedy=ref_d["greedy"], vllm_greedy=v["greedy"])
                    r["outcome"] = "match" if r["max_tf_diff"] < 1e-3 and r["greedy_match"] else "MISMATCH"
        r["wall_s"] = round(time.time() - t, 1)
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"{name:18s} {r['outcome']:12s} max={r.get('max_tf_diff', float('nan')):.2e} "
              f"greedy={r.get('greedy_match')} first_bad={r.get('first_bad')} {r.get('err', '')[-160:]!r}", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "run":
        run(sys.argv[2], sys.argv[3:])
    elif stage == "build":
        build(sys.argv[2])
    elif stage == "ref":
        ref(sys.argv[2])
    elif stage == "vllm":
        vllm_run(sys.argv[2])
        os._exit(0)
