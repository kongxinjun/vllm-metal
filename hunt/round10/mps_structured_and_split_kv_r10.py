"""P0-2: PyTorch-MPS Structured Outputs (#1726) & Split KV Cache (#1683) matrix."""

from __future__ import annotations

from typing import Any

from hunt.round10.common_r10 import (
    R10_TMP_ROOT,
    check_swap_guard,
    get_swap_used_gb,
    run_py_snippet,
    write_jsonl,
)

OUT_JSONL = R10_TMP_ROOT / "logs" / "p0_2_mps_structured_split_kv.jsonl"


def _record(name: str, res: dict[str, Any]) -> None:
    write_jsonl(
        OUT_JSONL,
        {
            "case": name,
            "rc": res["returncode"],
            "timed_out": res["timed_out"],
            "elapsed_s": res["elapsed_s"],
            "stdout_tail": res["stdout"][-2500:],
            "stderr_tail": res["stderr"][-2500:],
        },
    )
    print(f"[P0-2] {name}: rc={res['returncode']} elapsed={res['elapsed_s']}s")


def run_mps_grammar_bitmask_edges() -> None:
    """Lead #1: padded vocab, bitmask width < vocab_size, empty batch, all-masked grammar."""
    code = """
import json, traceback
import numpy as np
import torch
from types import SimpleNamespace
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker
from vllm_metal.pytorch_backend.bindings import install, register_kernel_overrides

register_kernel_overrides()
install()
device = torch.device("mps")

results = {}

# Case 1: padded vocab (logits.shape[1] > vocab_size)
try:
    vocab_size = 70
    padded_vocab = 128
    worker = StructuredOutputsWorker(vocab_size=vocab_size, mask_stride=1)
    batch = SimpleNamespace(
        req_ids=["r0"],
        cu_num_logits=torch.tensor([0, 1], dtype=torch.int32, device=device),
    )
    allowed = torch.zeros(1, vocab_size, dtype=torch.bool)
    allowed[0, 5] = True
    padded_bits = np.pad(allowed.numpy(), ((0, 0), (0, 96 - vocab_size)))
    bitmask = np.packbits(padded_bits, axis=1, bitorder="little").view(np.int32).copy()
    logits = torch.zeros(1, padded_vocab, device=device)
    worker.apply_grammar_bitmask(logits, batch, ["r0"], bitmask)
    torch.mps.synchronize()
    results["padded_vocab_gt_mask"] = {"status": "ok", "valid_at_5": bool(torch.isfinite(logits[0, 5]))}
except Exception as e:
    results["padded_vocab_gt_mask"] = {"status": "ERROR", "type": type(e).__name__, "msg": str(e)}

# Case 2: vocab_size > bitmask_bits (bitmask covers tokenizer vocab, vocab_size is padded)
try:
    tok_vocab = 70
    padded_vocab = 128
    worker = StructuredOutputsWorker(vocab_size=padded_vocab, mask_stride=1)
    batch = SimpleNamespace(
        req_ids=["r0"],
        cu_num_logits=torch.tensor([0, 1], dtype=torch.int32, device=device),
    )
    allowed = torch.zeros(1, tok_vocab, dtype=torch.bool)
    allowed[0, 5] = True
    padded_bits = np.pad(allowed.numpy(), ((0, 0), (0, 96 - tok_vocab)))
    bitmask = np.packbits(padded_bits, axis=1, bitorder="little").view(np.int32).copy()
    logits = torch.zeros(1, padded_vocab, device=device)
    worker.apply_grammar_bitmask(logits, batch, ["r0"], bitmask)
    torch.mps.synchronize()
    results["bitmask_narrower_than_vocab"] = {"status": "ok"}
except Exception as e:
    results["bitmask_narrower_than_vocab"] = {"status": "ERROR", "type": type(e).__name__, "msg": str(e)}

# Case 3: all-forbidden (unsatisfiable grammar -> all -inf)
try:
    vocab_size = 70
    worker = StructuredOutputsWorker(vocab_size=vocab_size, mask_stride=1)
    batch = SimpleNamespace(
        req_ids=["r0"],
        cu_num_logits=torch.tensor([0, 1], dtype=torch.int32, device=device),
    )
    bitmask = np.zeros((1, 3), dtype=np.int32)
    logits = torch.zeros(1, vocab_size, device=device)
    worker.apply_grammar_bitmask(logits, batch, ["r0"], bitmask)
    torch.mps.synchronize()
    results["all_forbidden"] = {"status": "ok", "all_neginf": bool(torch.isneginf(logits).all())}
except Exception as e:
    results["all_forbidden"] = {"status": "ERROR", "type": type(e).__name__, "msg": str(e)}

print(json.dumps(results, indent=2))
"""
    res = run_py_snippet(code, env={"VLLM_METAL_BACKEND": "mps"}, timeout=120)
    _record("mps_grammar_bitmask_edges", res)


def run_mps_padded_vocab_e2e_structured() -> None:
    """E2E test: Tiny Qwen3 with padded vocab (config.vocab_size > tokenizer vocab) + structured_outputs on MPS vs MLX."""
    code = """
import json
from pathlib import Path
from hunt.round10.common_r10 import make_tiny_padded_vocab_qwen3
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

model_dir = make_tiny_padded_vocab_qwen3(Path("/tmp/r10/models/tiny_qwen3_padded"))
llm = LLM(
    model=str(model_dir),
    max_model_len=256,
    max_num_seqs=4,
    kv_cache_memory_bytes=64 * 1024 * 1024,
)
sp_choice = SamplingParams(
    temperature=0.0,
    max_tokens=4,
    structured_outputs=StructuredOutputsParams(choice=["yes", "no"]),
)
sp_combo = SamplingParams(
    temperature=0.0,
    max_tokens=4,
    min_tokens=2,
    repetition_penalty=1.1,
    frequency_penalty=0.2,
    presence_penalty=0.2,
    logit_bias={10: 0.5},
    prompt_logprobs=2,
    logprobs=2,
    structured_outputs=StructuredOutputsParams(regex="[0-9]+"),
)
sp_n2 = SamplingParams(
    temperature=0.7,
    seed=42,
    n=2,
    max_tokens=4,
    structured_outputs=StructuredOutputsParams(choice=["yes", "no"]),
)
outs = llm.generate(["Answer:", "Number:", "Pick:"], [sp_choice, sp_combo, sp_n2])
print(json.dumps([
    {"req": i, "texts": [o.text for o in out.outputs], "n_prompt_lp": len(out.prompt_logprobs or [])}
    for i, out in enumerate(outs)
], indent=2))
"""
    res_mps = run_py_snippet(code, env={"VLLM_METAL_BACKEND": "mps"}, timeout=180)
    _record("mps_padded_vocab_e2e_structured", res_mps)
    res_mlx = run_py_snippet(code, env={"VLLM_METAL_BACKEND": "mlx"}, timeout=180)
    _record("mlx_padded_vocab_e2e_structured", res_mlx)


def run_mps_split_kv_unit_and_e2e() -> None:
    """Lead #2: Multi-tensor KVCacheConfig short-circuit + forced multi-buffer E2E with prefix caching & preemption."""
    code_unit = """
import json
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, KVCacheLayout, KVCacheTensor
from vllm_metal.pytorch_backend.kv_cache import allocate_kv_cache_split

# Two KVCacheTensors where tensors[0].size <= chunk_limit < tensors[1].size
spec_small = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
spec_big = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
page_bytes = spec_small.page_size_bytes
num_blocks = 16
layer_bytes = num_blocks * page_bytes  # 16 * 16 * 2 * 64 * 2 * 2 = 131072 B

t0 = KVCacheTensor(size=layer_bytes, shared_by=["l0"], offset=0, layer_stride=layer_bytes)
t1 = KVCacheTensor(size=3 * layer_bytes, shared_by=["l1", "l2", "l3"], offset=0, layer_stride=layer_bytes)
cfg = KVCacheConfig(
    num_blocks=num_blocks,
    kv_cache_tensors=[t0, t1],
    kv_cache_groups=[
        KVCacheGroupSpec(layer_names=["l0"], kv_cache_spec=spec_small),
        KVCacheGroupSpec(layer_names=["l1", "l2", "l3"], kv_cache_spec=spec_big),
    ],
)
chunk_limit = 2 * layer_bytes  # t0 fits, t1 exceeds!
try:
    views = allocate_kv_cache_split(cfg, torch.device("mps"), KVCacheLayout.LBNHC, chunk_limit=chunk_limit)
    storages = {k: v.untyped_storage().data_ptr() for k, v in views.items()}
    print(json.dumps({
        "status": "returned",
        "num_unique_storages": len(set(storages.values())),
        "l1_l2_l3_same_storage": len({storages["l1"], storages["l2"], storages["l3"]}) == 1,
        "chunk_limit": chunk_limit,
        "t0_size": t0.size,
        "t1_size": t1.size,
    }, indent=2))
except Exception as e:
    print(json.dumps({"status": "ERROR", "type": type(e).__name__, "msg": str(e)}, indent=2))
"""
    res_u = run_py_snippet(code_unit, env={"VLLM_METAL_BACKEND": "mps"}, timeout=120)
    _record("mps_split_kv_multi_tensor_unit", res_u)

    # E2E forced multi-buffer via _override_max_buffer_length_for_test
    code_e2e = """
import json
from pathlib import Path
from hunt.round10.common_r10 import make_tiny_qwen3
from vllm_metal.pytorch_backend.mps_ops import _load_mps_module
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

model_dir = make_tiny_qwen3(Path("/tmp/r10/models/tiny_qwen3_4L"), num_hidden_layers=4)
# Force 4 Metal buffers on a small 16 MiB KV cache (each layer ~4 MiB, override limit to 6 MiB)
_load_mps_module()._override_max_buffer_length_for_test(8 * 1024 * 1024)
try:
    llm = LLM(
        model=str(model_dir),
        max_model_len=256,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        enable_prefix_caching=True,
        kv_cache_memory_bytes=16 * 1024 * 1024,
    )
    prefix = "The quick brown fox jumps over the lazy dog. " * 4
    sp = SamplingParams(temperature=0.0, max_tokens=16)
    sp_so = SamplingParams(
        temperature=0.0,
        max_tokens=8,
        structured_outputs=StructuredOutputsParams(choice=["alpha", "beta"]),
    )
    out1 = llm.generate([prefix + "A", prefix + "B", prefix + "C", "Choose:"], [sp, sp, sp, sp_so])
    # Second wave to trigger prefix cache reuse + block zeroing
    out2 = llm.generate([prefix + "A", prefix + "D"], [sp, sp])
    print(json.dumps({
        "wave1": [o.outputs[0].token_ids for o in out1],
        "wave2": [o.outputs[0].token_ids for o in out2],
        "prefix_match": out1[0].outputs[0].token_ids == out2[0].outputs[0].token_ids,
    }, indent=2))
finally:
    _load_mps_module()._override_max_buffer_length_for_test(-1)
"""
    res_e = run_py_snippet(code_e2e, env={"VLLM_METAL_BACKEND": "mps"}, timeout=180)
    _record("mps_split_kv_forced_multibuffer_e2e", res_e)


def main() -> None:
    baseline = get_swap_used_gb()
    run_mps_grammar_bitmask_edges()
    check_swap_guard(baseline)
    run_mps_padded_vocab_e2e_structured()
    check_swap_guard(baseline)
    run_mps_split_kv_unit_and_e2e()
    check_swap_guard(baseline)


if __name__ == "__main__":
    main()
