"""Face 5: Full vLLM CLI/Request/Model contract matrix & #1663 sibling audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    VENV_PYTHON,
    check_swap_guard,
    get_swap_used_gb,
    make_tiny_lora,
    make_tiny_qwen3,
    run_isolated_subprocess,
    write_jsonl,
)

RESULTS_PATH = Path("/tmp/r9/face5_results.jsonl")
TINY_MODEL = Path("/tmp/r9/tiny_qwen3_padded")
TINY_LORA_A = Path("/tmp/r9/tiny_lora_a")
TINY_LORA_B = Path("/tmp/r9/tiny_lora_b")


def _run_py(code: str, *, env: dict[str, str] | None = None, timeout: int = 240) -> dict[str, Any]:
    e = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    if env:
        e.update(env)
    return run_isolated_subprocess([VENV_PYTHON, "-c", code], env=e, timeout=timeout)


def _record(name: str, res: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    rec = {
        "face": 5,
        "case": name,
        "returncode": res["returncode"],
        "timed_out": res["timed_out"],
        "elapsed_s": res["elapsed_s"],
        "stdout_tail": res["stdout"][-1500:],
        "stderr_tail": res["stderr"][-1500:],
    }
    if extra:
        rec.update(extra)
    write_jsonl(RESULTS_PATH, rec)
    status = "OK" if res["returncode"] == 0 and not res["timed_out"] else f"FAIL(rc={res['returncode']},to={res['timed_out']})"
    print(f"[Face5] {name}: {status} ({res['elapsed_s']}s)")
    if status != "OK":
        print("  STDOUT:", res["stdout"][-400:].replace("\n", " | "))
        print("  STDERR:", res["stderr"][-400:].replace("\n", " | "))


def run_pooling_registry_and_variants_audit() -> None:
    """Audit all pooling architectures (#1663 sibling scan) + real cached encoder/reranker checkpoints."""
    code = """
import json
from vllm.model_executor.models.registry import ModelRegistry

results = {}

# 1. Check vLLM ModelRegistry for all encoder/decoder pooling archs referenced in vllm_metal
archs = [
    "XLMRobertaModel", "RobertaModel", "XLMRobertaForMaskedLM", "RobertaForMaskedLM",
    "XLMRobertaForSequenceClassification", "RobertaForSequenceClassification",
    "XLMRobertaForTokenClassification", "RobertaForTokenClassification",
    "BgeM3EmbeddingModel", "Gemma2Model", "Gemma3TextModel",
    "BertModel", "BertForMaskedLM", "BertForSequenceClassification",
    "ModernBertModel", "NomicBertModel", "JinaBertModel",
    "Qwen3ForSequenceClassification", "Qwen3ForCausalLM", "D3ForSequenceClassification",
    "CamembertModel", "CamembertForMaskedLM",
]
reg_info = {}
supported_archs = set(ModelRegistry.get_supported_archs())
for a in archs:
    reg_info[a] = {
        "supported": a in supported_archs,
    }
results["registry"] = reg_info

# 2. Test real cached HuggingFace pooling/reranker models with real vLLM ModelConfig + LLM(runner='pooling')!
cached_models = [
    ("roberta_base", "FacebookAI/roberta-base", "embed"),
    ("xlm_roberta_base", "FacebookAI/xlm-roberta-base", "embed"),
    ("bge_small", "BAAI/bge-small-en-v1.5", "embed"),
    ("bge_reranker_base", "BAAI/bge-reranker-base", "classify"),
    ("bge_reranker_v2_m3", "BAAI/bge-reranker-v2-m3", "classify"),
    ("bge_m3", "BAAI/bge-m3", "embed"),
    ("jina_v2", "jinaai/jina-embeddings-v2-base-en", "embed"),
]
from vllm import LLM, PoolingParams
for label, mname, task in cached_models:
    try:
        llm = LLM(model=mname, runner="pooling", enforce_eager=True)
        if task == "embed":
            out = llm.embed(["Hello world", "", "   "])
            # Also test dimensions (Matryoshka) and normalize=False
            out_dim = llm.encode(["Hello world"], PoolingParams(dimensions=64, normalize=False))
            results[f"model_{label}"] = {
                "status": "ok",
                "embed_lens": [len(o.outputs.embedding) for o in out],
                "dim64_len": len(out_dim[0].outputs.data),
            }
        else:
            out = llm.classify(["Hello world"])
            results[f"model_{label}"] = {
                "status": "ok",
                "probs": [list(o.outputs.probs) for o in out],
            }
        del llm
    except Exception as e:
        results[f"model_{label}"] = {"status": "error", "type": type(e).__name__, "msg": str(e)[:400]}

print("POOLING_AUDIT:" + json.dumps(results))
"""
    _record("pooling_registry_and_variants", _run_py(code, timeout=300))


def run_hf_overrides_comparison() -> None:
    """Compare --hf-overrides across MLX text, PyTorch-MPS, and Pooling."""
    code = f"""
import json, os
from vllm import LLM, SamplingParams

results = {{}}
for backend in ("mlx", "mps"):
    os.environ["VLLM_METAL_BACKEND"] = backend
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    # Test overriding max_position_embeddings (smaller/larger) and rope_scaling
    for label, overrides in [
        ("max_pos_512", {{"max_position_embeddings": 512}}),
        ("rope_theta_change", {{"rope_theta": 50000.0}}),
    ]:
        key = f"{{backend}}_{{label}}"
        try:
            llm = LLM(
                model="{TINY_MODEL}",
                max_model_len=128,
                kv_cache_memory_bytes=64 * 1024 * 1024,
                enforce_eager=True,
                hf_overrides=overrides,
            )
            out = llm.generate(["Hello world"], SamplingParams(temperature=0.0, max_tokens=6))[0]
            toks = list(out.outputs[0].token_ids)
            del llm
            results[key] = {{"status": "ok", "tokens": toks}}
        except Exception as e:
            results[key] = {{"status": "error", "type": type(e).__name__, "msg": str(e)[:300]}}

# Compare rope_theta_change output vs baseline on MLX to see if hf_overrides actually took effect!
os.environ["VLLM_METAL_BACKEND"] = "mlx"
llm0 = LLM(model="{TINY_MODEL}", max_model_len=128, kv_cache_memory_bytes=64 * 1024 * 1024, enforce_eager=True)
base_toks = list(llm0.generate(["Hello world"], SamplingParams(temperature=0.0, max_tokens=6))[0].outputs[0].token_ids)
del llm0
results["mlx_baseline_tokens"] = base_toks
print("HF_OVERRIDES_REPORT:" + json.dumps(results))
"""
    _record("hf_overrides_comparison", _run_py(code, timeout=240))


def run_sampling_and_lora_edge_matrix() -> None:
    """Test SamplingParams fine-grained boundaries & LoRA + prompt_logprob_start / masked_token_ids."""
    code = f"""
import json, math
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

results = {{}}

# 1. SamplingParams fine-grained boundaries on MLX
llm = LLM(
    model="{TINY_MODEL}",
    max_model_len=256,
    max_num_batched_tokens=32,
    kv_cache_memory_bytes=64 * 1024 * 1024,
    enforce_eager=True,
    enable_lora=True,
    max_loras=2,
    max_lora_rank=8,
    masked_token_ids=[10, 20],
)
prompt = "The quick brown fox jumps over the lazy dog. " * 2

sp_cases = [
    ("bad_words_multi_utf8", SamplingParams(temperature=0.0, max_tokens=10, bad_words=["quick brown", "你好", " fox"])),
    ("stop_token_ids_include", SamplingParams(temperature=0.0, max_tokens=10, stop_token_ids=[34582], include_stop_str_in_output=True)),
    ("ignore_eos_min_tokens", SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True, min_tokens=6)),
    ("logit_bias_oob", SamplingParams(temperature=0.0, max_tokens=6, logit_bias={{999999: 5.0}})),
    ("logit_bias_neg_id", SamplingParams(temperature=0.0, max_tokens=6, logit_bias={{-1: 5.0}})),
    ("logit_bias_pos_inf", SamplingParams(temperature=0.0, max_tokens=6, logit_bias={{100: float("inf")}})),
    ("logit_bias_neg_inf", SamplingParams(temperature=0.0, max_tokens=6, logit_bias={{100: float("-inf")}})),
    ("logit_bias_huge", SamplingParams(temperature=0.0, max_tokens=6, logit_bias={{100: 1e38}})),
    ("allowed_empty", SamplingParams(temperature=0.0, max_tokens=6, allowed_token_ids=[])),
    ("allowed_oob", SamplingParams(temperature=0.0, max_tokens=6, allowed_token_ids=[999999])),
    ("seed_repro_a", SamplingParams(temperature=0.8, top_p=0.95, seed=12345, max_tokens=10)),
    ("seed_repro_b", SamplingParams(temperature=0.8, top_p=0.95, seed=12345, max_tokens=10)),
]
for cname, sp in sp_cases:
    try:
        outs = llm.generate([prompt], sp)
        results[cname] = {{"status": "ok", "tokens": list(outs[0].outputs[0].token_ids)}}
    except Exception as e:
        results[cname] = {{"status": "error", "type": type(e).__name__, "msg": str(e)[:300]}}

# 2. Multi-LoRA + prompt_logprob_start + masked_token_ids + chunked prefill in one mixed batch!
try:
    lr_a = LoRARequest("lora_a", 1, "{TINY_LORA_A}")
    lr_b = LoRARequest("lora_b", 2, "{TINY_LORA_B}")
    outs = llm.generate(
        [prompt, prompt, prompt],
        [
            SamplingParams(temperature=0.0, max_tokens=6, prompt_logprobs=2, prompt_logprob_start=8),
            SamplingParams(temperature=0.0, max_tokens=6, prompt_logprobs=2, prompt_logprob_start=16),
            SamplingParams(temperature=0.0, max_tokens=6),
        ],
        lora_request=[lr_a, lr_b, None],
    )
    results["lora_mixed_plp_start"] = {{
        "status": "ok",
        "tokens": [list(o.outputs[0].token_ids) for o in outs],
        "plp_lens": [len(o.prompt_logprobs) if o.prompt_logprobs is not None else None for o in outs],
    }}
except Exception as e:
    results["lora_mixed_plp_start"] = {{"status": "error", "type": type(e).__name__, "msg": str(e)[:300]}}

print("SAMPLING_LORA_REPORT:" + json.dumps(results))
"""
    _record("sampling_and_lora_edge_matrix", _run_py(code, timeout=240))


def main() -> None:
    baseline_swap = get_swap_used_gb()
    make_tiny_qwen3(TINY_MODEL, vocab_size=151936)
    make_tiny_lora(TINY_MODEL, TINY_LORA_A, rank=8, seed=7)
    make_tiny_lora(TINY_MODEL, TINY_LORA_B, rank=4, seed=13)
    run_pooling_registry_and_variants_audit()
    check_swap_guard(baseline_swap)
    run_hf_overrides_comparison()
    check_swap_guard(baseline_swap)
    run_sampling_and_lora_edge_matrix()
    check_swap_guard(baseline_swap)
    print(f"Face 5 complete. Results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
