"""P1-1: MLA 16x8x4 simdgroup_matrix & Analytical Split-KV boundary suite (#1526)."""

from __future__ import annotations

from typing import Any

from hunt.round10.common_r10 import (
    R10_TMP_ROOT,
    check_swap_guard,
    get_swap_used_gb,
    run_py_snippet,
    write_jsonl,
)

OUT_JSONL = R10_TMP_ROOT / "logs" / "p1_1_mla_splitkv.jsonl"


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
    print(f"[P1-1] {name}: rc={res['returncode']} elapsed={res['elapsed_s']}s")


def run_mla_kernel_boundary_matrix() -> None:
    """Lead #8: non-16-multiple num_heads, block sizes, Split-KV crossover, 128 MiB scratch cap."""
    code = """
import json, math
import mlx.core as mx
from vllm_metal.metal import get_ops, metal_mla_paged_attention

ops = get_ops()
results = {}

def ref_mla(q_nope, q_pe, latent_cache, block_tables, context_lens, cu_seqlens_q, scale):
    # q_nope: [T, H, 512], q_pe: [T, H, 64], latent_cache: [B, BS, 576]
    outs = []
    bs = latent_cache.shape[1]
    for r, ctx_len in enumerate(context_lens):
        s, e = cu_seqlens_q[r], cu_seqlens_q[r + 1]
        n_q = e - s
        n_blk = math.ceil(ctx_len / bs)
        lat = latent_cache[block_tables[r, :n_blk]].reshape(-1, 576)[:ctx_len].astype(mx.float32)
        k_nope = lat[:, :512]
        k_pe = lat[:, 512:]
        for idx, t in enumerate(range(s, e)):
            vis = ctx_len - (n_q - 1 - idx)
            qn = q_nope[t].astype(mx.float32)  # [H, 512]
            qp = q_pe[t].astype(mx.float32)    # [H, 64]
            scores = (qn @ k_nope[:vis].T + qp @ k_pe[:vis].T) * scale
            w = mx.softmax(scores, axis=-1)
            o = w @ k_nope[:vis]
            outs.append(o)
    return mx.stack(outs, axis=0)

# 1. Parity across non-16-multiple heads, block sizes, split/no-split context lengths
configs = [
    ("h12_bs8_ctx64", 12, 8, [64, 33], [0, 1, 2], mx.bfloat16),
    ("h20_bs16_ctx512", 20, 16, [512, 129], [0, 1, 2], mx.float16),
    ("h24_bs32_ctx1024_verify", 24, 32, [1024, 257], [0, 3, 4], mx.bfloat16),
    ("h1_bs8_ctx256", 1, 8, [256], [0, 1], mx.float16),
]
for name, H, bs, ctx_lens, cu, dtype in configs:
    try:
        mx.random.seed(7)
        T = cu[-1]
        max_blk = max(math.ceil(c / bs) for c in ctx_lens)
        num_blocks = len(ctx_lens) * max_blk + 2
        q_nope = (mx.random.normal((T, H, 512)) * 0.1).astype(dtype)
        q_pe = (mx.random.normal((T, H, 64)) * 0.1).astype(dtype)
        cache = (mx.random.normal((num_blocks, bs, 576)) * 0.1).astype(dtype)
        bt = mx.arange(len(ctx_lens) * max_blk, dtype=mx.int32).reshape(len(ctx_lens), max_blk)
        scale = 1.0 / math.sqrt(576)
        plan = ops.mla_decode_plan(ctx_lens, cu, H)
        out = metal_mla_paged_attention(
            q_nope=q_nope, q_pe=q_pe, latent_cache=cache, block_tables=bt,
            plan=plan, scale=scale, head_major_out=False,
        )
        ref = ref_mla(q_nope, q_pe, cache, bt, ctx_lens, cu, scale)
        mx.eval(out, ref)
        err = float(mx.max(mx.abs(out.astype(mx.float32) - ref)).item())
        results[name] = {"status": "ok", "max_err": round(err, 5), "finite": bool(mx.isfinite(out).all().item())}
    except Exception as e:
        results[name] = {"status": "ERROR", "type": type(e).__name__, "msg": str(e)[:250]}

# 2. Probe 128 MiB split-KV scratch cap with 128 heads + large batch long context
for n_reqs, ctx_len in [(64, 8192), (128, 8192), (256, 4096)]:
    key = f"scratch_cap_h128_b{n_reqs}_ctx{ctx_len}"
    try:
        plan = ops.mla_decode_plan([ctx_len] * n_reqs, list(range(n_reqs + 1)), 128)
        results[key] = {"status": "ok"}
    except Exception as e:
        results[key] = {"status": "ERROR", "type": type(e).__name__, "msg": str(e)[:250]}

print(json.dumps(results, indent=2))
"""
    res = run_py_snippet(code, env={"VLLM_METAL_BACKEND": "mlx"}, timeout=180)
    _record("mla_kernel_boundary_matrix", res)


def main() -> None:
    baseline = get_swap_used_gb()
    run_mla_kernel_boundary_matrix()
    check_swap_guard(baseline)


if __name__ == "__main__":
    main()
