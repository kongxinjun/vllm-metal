"""P0-3: PyTorch-MPS W8A8 E4M3 FP8 contract gating & kernel boundary matrix (#1668)."""

from __future__ import annotations

from typing import Any

from hunt.round10.common_r10 import (
    R10_TMP_ROOT,
    check_swap_guard,
    get_swap_used_gb,
    run_py_snippet,
    write_jsonl,
)

OUT_JSONL = R10_TMP_ROOT / "logs" / "p0_3_mps_fp8.jsonl"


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
    print(f"[P0-3] {name}: rc={res['returncode']} elapsed={res['elapsed_s']}s")


def run_fp8_gating_probes() -> None:
    """Lead #3: Test configure_mps & engine startup on unsupported compressed-tensors / modelopt / block-fp8 configs."""
    code = """
import json
from pathlib import Path
from hunt.round10.common_r10 import make_tiny_qwen3, make_tiny_quant_config_checkpoint
from vllm.engine.arg_utils import EngineArgs

base = make_tiny_qwen3(Path("/tmp/r10/models/tiny_qwen3_fp8_base"))
cases = {
    "ct_w4a16_int4": {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": 128},
            }
        },
    },
    "ct_w8a8_int8": {
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel"},
                "input_activations": {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "token", "dynamic": True},
            }
        },
    },
    "ct_w8a16_fp8": {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {"num_bits": 8, "type": "float", "symmetric": True, "strategy": "channel"},
            }
        },
    },
    "fp8_blockwise": {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
    },
    "modelopt_nvfp4": {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
    },
}

results = {}
for name, qcfg in cases.items():
    ckpt = make_tiny_quant_config_checkpoint(base, Path(f"/tmp/r10/models/quant_{name}"), quantization_config=qcfg)
    try:
        args = EngineArgs(model=str(ckpt), max_model_len=128)
        vcfg = args.create_engine_config()
        results[name] = {
            "configure_mps": "ACCEPTED",
            "resolved_quant": vcfg.model_config.quantization,
            "quant_config_cls": type(vcfg.quant_config).__name__ if vcfg.quant_config else None,
        }
    except Exception as e:
        results[name] = {"configure_mps": "REJECTED", "type": type(e).__name__, "msg": str(e)[:300]}

print(json.dumps(results, indent=2))
"""
    res = run_py_snippet(code, env={"VLLM_METAL_BACKEND": "mps"}, timeout=120)
    _record("mps_fp8_configure_gating", res)


def run_fp8_kernel_edge_shapes() -> None:
    """Test MPSFp8LinearKernel & _static_scaled_fp8_quant on M=0,1,3,17, fp16/bf16, bias, scale=0/neg."""
    code = """
import json
import torch
from torch.nn.functional import ScalingType
from vllm.model_executor.kernels.linear.fp8 import Fp8LinearLayerConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape, QuantKey, ScaleDesc
from vllm_metal.pytorch_backend import fp8

fp8.install()
device = torch.device("mps")
results = {}

for recipe_name, act_gs, w_gs in [
    ("tensorwise", GroupShape.PER_TENSOR, GroupShape.PER_TENSOR),
    ("rowwise", GroupShape.PER_TOKEN, GroupShape.PER_CHANNEL),
]:
    for dtype_name, out_dtype in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        for m in [0, 1, 3, 17]:
            for use_bias in [False, True]:
                key = f"{recipe_name}_{dtype_name}_M{m}_bias{int(use_bias)}"
                try:
                    k, n = 64, 32
                    cfg = Fp8LinearLayerConfig(
                        weight_shape=(n, k),
                        input_dtype=out_dtype,
                        out_dtype=out_dtype,
                        activation_quant_key=QuantKey(dtype=torch.float8_e4m3fn, scale=ScaleDesc(torch.float32, False, act_gs), symmetric=True),
                        weight_quant_key=QuantKey(dtype=torch.float8_e4m3fn, scale=ScaleDesc(torch.float32, True, w_gs), symmetric=True),
                    )
                    kern = fp8.MPSFp8LinearKernel(cfg, [])
                    a = torch.randn(m, k, device=device, dtype=torch.float32).clamp(-4, 4).to(torch.float8_e4m3fn)
                    b = torch.randn(n, k, device=device, dtype=torch.float32).clamp(-4, 4).to(torch.float8_e4m3fn).t()
                    as_t = torch.ones((m, 1) if recipe_name == "rowwise" else (1,), device=device, dtype=torch.float32)
                    bs_t = torch.ones((1, n) if recipe_name == "rowwise" else (1,), device=device, dtype=torch.float32)
                    bias = torch.ones(n, device=device, dtype=out_dtype) if use_bias else None
                    out = kern.apply_scaled_mm(
                        A=a, B=b, out_dtype=out_dtype, As=as_t, Bs=bs_t, bias=bias, output_shape=[m, n]
                    )
                    torch.mps.synchronize()
                    if m > 0:
                        ref = (a.float() @ b.float()) + (bias.float() if bias is not None else 0.0)
                        max_err = float((out.float() - ref).abs().max().item())
                        results[key] = {"status": "ok", "max_err": round(max_err, 5), "finite": bool(torch.isfinite(out).all())}
                    else:
                        results[key] = {"status": "ok", "shape": list(out.shape)}
                except Exception as e:
                    results[key] = {"status": "ERROR", "type": type(e).__name__, "msg": str(e)[:250]}

# Test _static_scaled_fp8_quant edge cases
for sname, sval in [("zero", 0.0), ("neg", -1.0), ("tiny", 1e-12)]:
    try:
        inp = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
        out = torch.empty_like(inp, dtype=torch.float8_e4m3fn)
        scale = torch.tensor([sval], device=device, dtype=torch.float32)
        fp8._static_scaled_fp8_quant(out, inp, scale)
        torch.mps.synchronize()
        results[f"static_quant_{sname}"] = {"status": "ok", "finite": bool(torch.isfinite(out.float()).all())}
    except Exception as e:
        results[f"static_quant_{sname}"] = {"status": "ERROR", "type": type(e).__name__, "msg": str(e)[:250]}

print(json.dumps(results, indent=2))
"""
    res = run_py_snippet(code, env={"VLLM_METAL_BACKEND": "mps"}, timeout=120)
    _record("mps_fp8_kernel_edge_shapes", res)


def main() -> None:
    baseline = get_swap_used_gb()
    run_fp8_gating_probes()
    check_swap_guard(baseline)
    run_fp8_kernel_edge_shapes()
    check_swap_guard(baseline)


if __name__ == "__main__":
    main()
