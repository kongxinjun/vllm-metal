"""P0-4: Hybrid Align (#1539), Mamba-2 (#1725), ShortConv (#1575), LongRoPE (#1710)."""

from __future__ import annotations

from typing import Any

from hunt.round10.common_r10 import (
    QWEN35_4BIT,
    R10_TMP_ROOT,
    check_swap_guard,
    get_swap_used_gb,
    run_py_snippet,
    write_jsonl,
)

OUT_JSONL = R10_TMP_ROOT / "logs" / "p0_4_hybrid_align_mamba_shortconv_longrope.jsonl"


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
    print(f"[P0-4] {name}: rc={res['returncode']} elapsed={res['elapsed_s']}s")


def run_longrope_probes() -> None:
    """Lead #5: #1710 LongRoPE missing key, hf_overrides merge, mscale overwrite, MLX vs MPS."""
    code = """
import json
from pathlib import Path
from hunt.round10.common_r10 import make_tiny_longrope_phi3
from vllm.engine.arg_utils import EngineArgs
from vllm_metal.v1.model_adapter import DefaultModelAdapter, mlx_lm_overrides

adapter = DefaultModelAdapter()
results = {}

# Case A: original_max_position_embeddings ONLY at top-level (not inside rope_parameters)
ckpt_top = make_tiny_longrope_phi3(
    Path("/tmp/r10/models/tiny_phi3_top_orig"),
    original_max_position_embeddings=512,
    max_position_embeddings=2048,
    include_orig_in_rope_scaling=False,
    short_mscale=None,
    long_mscale=1.15,
)
try:
    vcfg = EngineArgs(model=str(ckpt_top), max_model_len=256).create_engine_config()
    ov = adapter.longrope_overrides(vcfg.model_config)
    results["top_level_orig_max_pos"] = {"status": "ok", "overrides": ov}
except Exception as e:
    results["top_level_orig_max_pos"] = {"status": "ERROR", "type": type(e).__name__, "msg": str(e)}

# Case B: normal LongRoPE with short_mscale=None, long_mscale=1.15 + max_model_len <= orig
ckpt_norm = make_tiny_longrope_phi3(
    Path("/tmp/r10/models/tiny_phi3_norm"),
    original_max_position_embeddings=512,
    max_position_embeddings=2048,
    include_orig_in_rope_scaling=True,
    short_mscale=None,
    long_mscale=1.15,
)
for mlen in [511, 512, 513]:
    try:
        vcfg = EngineArgs(model=str(ckpt_norm), max_model_len=mlen).create_engine_config()
        ov = adapter.longrope_overrides(vcfg.model_config)
        results[f"boundary_mlen_{mlen}"] = {
            "status": "ok",
            "has_override": bool(ov),
            "long_mscale": ov.get("rope_scaling", {}).get("long_mscale") if ov else "N/A",
        }
    except Exception as e:
        results[f"boundary_mlen_{mlen}"] = {"status": "ERROR", "type": type(e).__name__, "msg": str(e)}

# Case C: combined with --hf-overrides rope_theta (#1705 + #1710 merge)
try:
    vcfg = EngineArgs(
        model=str(ckpt_norm),
        max_model_len=256,
        hf_overrides={"rope_theta": 20000.0},
    ).create_engine_config()
    loaded = mlx_lm_overrides(vcfg.model_config)
    lr = adapter.longrope_overrides(vcfg.model_config)
    merged = loaded | lr
    results["hf_overrides_plus_longrope"] = {
        "status": "ok",
        "loaded_keys": sorted(loaded.keys()),
        "lr_keys": sorted(lr.keys()),
        "rope_parameters_long_factor_0": merged.get("rope_parameters", {}).get("long_factor", [None])[0],
        "rope_scaling_long_factor_0": merged.get("rope_scaling", {}).get("long_factor", [None])[0],
    }
except Exception as e:
    results["hf_overrides_plus_longrope"] = {"status": "ERROR", "type": type(e).__name__, "msg": str(e)}

print(json.dumps(results, indent=2))
"""
    res = run_py_snippet(code, env={"VLLM_METAL_BACKEND": "mlx"}, timeout=120)
    _record("longrope_unit_and_merge_probes", res)


def run_shortconv_kernel_probes() -> None:
    """Lead #7: #1575 ShortConv Metal kernel vs _native_conv across dtypes, seqlen=1/<L_cache, L_cache=1."""
    code = """
import json
import mlx.core as mx
import mlx.nn as nn
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import PagedAttentionContext, set_context
from vllm_metal.attention.impls.shortconv import ShortConvPagedWrapper

class DummyShortConv(nn.Module):
    def __init__(self, d_model: int, L_cache: int, bias: bool = False, dtype=mx.bfloat16):
        super().__init__()
        self.L_cache = L_cache
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=L_cache, groups=d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.set_dtype(dtype)

results = {}

# Test 1: Metal vs _native_conv across mixed batch + state dtype fp32 vs bf16 + short chunks
for state_dtype_name, state_dtype in [("bf16", mx.bfloat16), ("fp32", mx.float32)]:
    for seq_lens in [[1, 1, 1], [1, 2, 5], [2, 1, 1], [1]]:
        key = f"state_{state_dtype_name}_lens_{'_'.join(map(str, seq_lens))}"
        try:
            mx.random.seed(0)
            d_model, L_cache = 16, 4
            inner = DummyShortConv(d_model, L_cache, bias=False, dtype=mx.bfloat16)
            mx.eval(inner.parameters())
            cache_gpu = PagedStateCache(
                num_layers=1, num_slots=8, conv_state_shape=(L_cache - 1, d_model),
                ssm_state_shape=None, dtype=state_dtype, layer_group_ordinals=(0,),
            )
            cache_ref = PagedStateCache(
                num_layers=1, num_slots=8, conv_state_shape=(L_cache - 1, d_model),
                ssm_state_shape=None, dtype=state_dtype, layer_group_ordinals=(0,),
            )
            init_state = mx.random.normal((8, L_cache - 1, d_model)).astype(state_dtype)
            cache_gpu.conv_states[0] = init_state
            cache_ref.conv_states[0] = mx.array(init_state)

            wrapper_gpu = ShortConvPagedWrapper(inner, 0, 0, cache_gpu)
            wrapper_ref = ShortConvPagedWrapper(inner, 0, 0, cache_ref)

            cu = [0]
            for s in seq_lens:
                cu.append(cu[-1] + s)
            x = mx.random.normal((1, cu[-1], d_model)).astype(mx.bfloat16)
            slots = list(range(len(seq_lens)))
            ctx = PagedAttentionContext(
                is_prefill=True, slot_mapping=[], block_tables=[], context_lens=seq_lens,
                cu_seqlens=cu, state_group_slot_mappings=(slots,),
            )
            set_context(ctx)
            try:
                y_gpu = wrapper_gpu(x)
                proj = inner.in_proj(x)
                y_ref_g, upd_ref = wrapper_ref._native_conv(proj, cu, slots, mx.array(slots, dtype=mx.int32))
                y_ref = inner.out_proj(y_ref_g).astype(x.dtype)
                cache_gpu.apply_pending_states()
                mx.eval(y_gpu, y_ref, cache_gpu.conv_states[0], upd_ref)
                out_diff = float(mx.max(mx.abs(y_gpu.astype(mx.float32) - y_ref.astype(mx.float32))).item())
                st_diff = float(mx.max(mx.abs(cache_gpu.conv_states[0][:len(slots)].astype(mx.float32) - upd_ref.astype(mx.float32))).item())
                results[key] = {"status": "ok", "out_diff": round(out_diff, 5), "state_diff": round(st_diff, 5)}
            finally:
                set_context(None)
        except Exception as e:
            results[key] = {"status": "ERROR", "type": type(e).__name__, "msg": str(e)[:250]}

# Test 2: Quantized out_proj with fp32 state_cache
try:
    mx.random.seed(1)
    d_model, L_cache = 64, 4
    inner = DummyShortConv(d_model, L_cache, bias=False, dtype=mx.bfloat16)
    nn.quantize(inner, group_size=64, bits=4, class_predicate=lambda p, m: p == "out_proj")
    mx.eval(inner.parameters())
    cache = PagedStateCache(
        num_layers=1, num_slots=4, conv_state_shape=(L_cache - 1, d_model),
        ssm_state_shape=None, dtype=mx.float32, layer_group_ordinals=(0,),
    )
    wrapper = ShortConvPagedWrapper(inner, 0, 0, cache)
    x = mx.random.normal((1, 3, d_model)).astype(mx.bfloat16)
    ctx = PagedAttentionContext(
        is_prefill=True, slot_mapping=[], block_tables=[], context_lens=[3],
        cu_seqlens=[0, 3], state_group_slot_mappings=([0],),
    )
    set_context(ctx)
    try:
        y = wrapper(x)
        mx.eval(y)
        results["quant_out_proj_fp32_state"] = {"status": "ok", "out_dtype": str(y.dtype)}
    finally:
        set_context(None)
except Exception as e:
    results["quant_out_proj_fp32_state"] = {"status": "ERROR", "type": type(e).__name__, "msg": str(e)[:250]}

print(json.dumps(results, indent=2))
"""
    res = run_py_snippet(code, env={"VLLM_METAL_BACKEND": "mlx"}, timeout=120)
    _record("shortconv_packed_kernel_probes", res)


def run_mamba2_mixed_probes() -> None:
    """Lead #6: #1725 Mamba-2 mixed prefill/decode batching vs serial reference & boundary cases."""
    code = """
import json
import mlx.core as mx
import mlx.nn as nn
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import PagedAttentionContext, set_context
from vllm_metal.attention.impls.mamba2 import Mamba2PagedStateWrapper

class FakeMamba2Mixer(nn.Module):
    def __init__(self, d_model: int = 16, ssm_state_size: int = 32):
        super().__init__()
        self.ssm_state_size = ssm_state_size
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=3, bias=False)

    def __call__(self, x, mask=None, cache=None):
        # Deterministic stateful transform: add state[0] mean to x, update state[0]
        if cache is not None:
            st = cache[0]
            if st is None:
                st = mx.zeros((x.shape[0], 2, x.shape[-1]), dtype=x.dtype)
            y = x + st[:, -1:, :] * 0.1
            cache[0] = mx.concatenate([st[:, 1:, :], x[:, -1:, :]], axis=1)
            return y
        return x

results = {}
# Case 1: Empty batch (cu_seqlens=[0]) or decode count mismatch
inner = FakeMamba2Mixer()
cache = PagedStateCache(
    num_layers=1, num_slots=8, conv_state_shape=(2, 16),
    ssm_state_shape=(1, 32), dtype=mx.float32, layer_group_ordinals=(0,),
)
wrapper = Mamba2PagedStateWrapper(inner, 0, 0, cache)

# Case 1a: multi-token decode request (e.g. spec decode verify window) with num_decode_requests=1
try:
    x = mx.ones((1, 5, 16), dtype=mx.float32)
    ctx = PagedAttentionContext(
        is_prefill=True, slot_mapping=[], block_tables=[], context_lens=[2, 3],
        cu_seqlens=[0, 2, 5], num_decode_requests=1, state_group_slot_mappings=([0, 1],),
    )
    set_context(ctx)
    try:
        y = wrapper(x)
        mx.eval(y)
        results["multi_token_decode_in_mixed"] = {"status": "SILENT_CORRUPT_OR_OK", "in_shape": list(x.shape), "out_shape": list(y.shape)}
    finally:
        set_context(None)
except Exception as e:
    results["multi_token_decode_in_mixed"] = {"status": "ERROR", "type": type(e).__name__, "msg": str(e)[:250]}

print(json.dumps(results, indent=2))
"""
    res = run_py_snippet(code, env={"VLLM_METAL_BACKEND": "mlx"}, timeout=120)
    _record("mamba2_mixed_step_probes", res)


def run_align_state_and_qwen35_apc_probes() -> None:
    """Lead #4: #1539 AlignStateManager stateful SM + real Qwen3.5-0.8B-4bit mid-block preemption/sleep/APC parity."""
    code_sm = """
import json
from hunt.round10.stateful_scheduler_sm import check_align_state_machine_unit

out = [check_align_state_machine_unit(block_size=bs, seed=s) for bs in (8, 16) for s in range(5)]
print(json.dumps(out, indent=2))
"""
    res_sm = run_py_snippet(code_sm, env={"VLLM_METAL_BACKEND": "mlx"}, timeout=120)
    _record("align_state_sm_unit", res_sm)

    # Real cached Qwen3.5-0.8B-4bit: test mid-block preemption + sleep/wake + APC parity vs no-APC serial oracle
    code_e2e = f"""
import json
from pathlib import Path
from vllm import LLM, SamplingParams
from hunt.round10.diff_oracle import compare_token_sequences

model = {QWEN35_4BIT!r}
if not Path(model).exists():
    print(json.dumps({{"skipped": "model not found"}}))
else:
    prompts = [
        "Explain the difference between a stack and a queue in computer science. " * 2 + "Question 1:",
        "Explain the difference between a stack and a queue in computer science. " * 2 + "Question 2:",
        "Write a short poem about the ocean and mountains under moonlight.",
        "Explain the difference between a stack and a queue in computer science. " * 2 + "Question 1:",
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=20)
    # Serial no-APC baseline
    llm_ref = LLM(model=model, max_model_len=512, max_num_seqs=1, enable_prefix_caching=False, gpu_memory_utilization=0.3)
    ref_seqs = [llm_ref.generate([p], sp)[0].outputs[0].token_ids for p in prompts]
    del llm_ref

    # APC + tight KV + chunked prefill + sleep/wake
    llm_apc = LLM(
        model=model,
        max_model_len=512,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        enable_prefix_caching=True,
        enable_sleep_mode=True,
        gpu_memory_utilization=0.3,
    )
    out_w1 = llm_apc.generate(prompts[:2], sp)
    llm_apc.sleep(level=1)
    llm_apc.wake_up()
    out_w2 = llm_apc.generate(prompts[2:], sp)
    cand_seqs = [o.outputs[0].token_ids for o in out_w1] + [o.outputs[0].token_ids for o in out_w2]
    parity = compare_token_sequences(ref_seqs, cand_seqs)
    print(json.dumps({{
        "ok": parity.ok,
        "exact": parity.exact_matches,
        "total": parity.total_tokens,
        "first_mismatch": parity.first_mismatch,
    }}, indent=2))
"""
    res_e2e = run_py_snippet(code_e2e, env={"VLLM_METAL_BACKEND": "mlx"}, timeout=240)
    _record("qwen35_align_apc_sleep_parity", res_e2e)


def main() -> None:
    baseline = get_swap_used_gb()
    run_longrope_probes()
    check_swap_guard(baseline)
    run_shortconv_kernel_probes()
    check_swap_guard(baseline)
    run_mamba2_mixed_probes()
    check_swap_guard(baseline)
    run_align_state_and_qwen35_apc_probes()
    check_swap_guard(baseline)


if __name__ == "__main__":
    main()
