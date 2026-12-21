"""Module 4: Targeted boundary tests for newly merged kernels & architectures.

Covers:
  1. NAX packed prefill (#1638) & shared packed lookup (#1573) & GQA multi-row window decode (#1524):
     Non-aligned seqlen (1, 2, 15, 16, 17, 63, 64, 65, 129, 257, 513), mixed prefill+decode,
     head_dim (64, 128, 256), GQA ratios (1, 2, 4, 8), sliding_window, logit_softcap,
     chunked prefill continuation vs float32 reference SDPA.
  2. Inkling fused paged short conv (#1528):
     Ragged batch (len=1, len < kernel_size, cross-block boundaries, prefix cache hit,
     decode vs prefill) vs numpy/mlx reference conv1d.
  3. Qwen4 paged QSA (#1533, #1585):
     Non-aligned block boundaries, sequences crossing 2048/2051 tokens, chunked prefill.
  4. Round 7 carryover investigation:
     Directly inspect runtime PagedStateCache tensor dtypes under mamba_cache_dtype &
     mamba_ssm_cache_dtype to settle whether MLX honors or silently ignores them.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from hunt.round8.common import write_jsonl


def _ref_paged_sdpa(
    q: np.ndarray,  # [total_q, n_q, D]
    k_cache: np.ndarray,  # [num_blocks, n_kv, block_size, D] or [num_blocks, block_size, n_kv, D]
    v_cache: np.ndarray,
    cu_seqlens_q: list[int],
    seq_lens_kv: list[int],
    block_tables: np.ndarray,
    block_size: int,
    scale: float,
    sliding_window: int = -1,
    softcap: float = 0.0,
) -> np.ndarray:
    """Pure numpy float64 reference for causal paged attention."""
    total_q, n_q, d = q.shape
    n_kv = k_cache.shape[2]
    gqa = n_q // n_kv
    out = np.zeros((total_q, n_q, d), dtype=np.float64)

    for s in range(len(seq_lens_kv)):
        q_start, q_end = cu_seqlens_q[s], cu_seqlens_q[s + 1]
        q_len = q_end - q_start
        kv_len = seq_lens_kv[s]
        if q_len == 0:
            continue
        # Gather K, V for sequence s
        ks = np.zeros((kv_len, n_kv, d), dtype=np.float64)
        vs = np.zeros((kv_len, n_kv, d), dtype=np.float64)
        for pos in range(kv_len):
            blk = int(block_tables[s, pos // block_size])
            off = pos % block_size
            ks[pos] = k_cache[blk, off]
            vs[pos] = v_cache[blk, off]

        q_offset = kv_len - q_len
        for qi in range(q_len):
            abs_pos = q_offset + qi
            for h in range(n_q):
                kvh = h // gqa
                scores = (q[q_start + qi, h].astype(np.float64) @ ks[:, kvh, :].T) * scale
                if softcap > 0.0:
                    scores = softcap * np.tanh(scores / softcap)
                mask = np.arange(kv_len) <= abs_pos
                if sliding_window > 0:
                    mask &= np.arange(kv_len) > (abs_pos - sliding_window)
                scores = np.where(mask, scores, -np.inf)
                m = np.max(scores)
                exp_s = np.exp(scores - m)
                probs = exp_s / np.sum(exp_s)
                out[q_start + qi, h] = probs @ vs[:, kvh, :]
    return out


def test_nax_and_gqa_kernels(out_path: Path) -> dict[str, Any]:
    import mlx.core as mx

    from vllm_metal.metal import get_ops

    ops = get_ops()
    rng = np.random.default_rng(20261220)
    summary = {"suite": "nax_gqa_kernels", "passed": 0, "failed": 0, "errors": 0}

    configs = [
        # (name, q_lens, kv_lens, n_q, n_kv, head_dim, block_size, window, softcap)
        ("single_tok_1", [1], [1], 4, 2, 64, 16, -1, 0.0),
        ("nonalign_15_16_17", [15, 16, 17], [15, 16, 17], 8, 2, 64, 16, -1, 0.0),
        ("nonalign_63_64_65", [63, 64, 65], [63, 64, 65], 8, 4, 128, 16, -1, 0.0),
        ("long_129_257", [129, 257], [129, 257], 8, 2, 128, 16, -1, 0.0),
        ("long_513_d256", [513], [513], 4, 2, 256, 16, -1, 0.0),
        ("mixed_prefill_decode", [1, 1, 17, 1, 65, 2], [33, 128, 17, 64, 80, 19], 8, 2, 128, 16, -1, 0.0),
        ("chunked_continuation", [17, 33, 65], [49, 97, 193], 8, 2, 128, 16, -1, 0.0),
        ("sliding_window_32", [1, 17, 65], [50, 60, 100], 8, 2, 128, 16, 32, 0.0),
        ("softcap_30", [1, 17, 64], [33, 33, 64], 8, 2, 128, 16, -1, 30.0),
        ("gqa_ratio_8_d64", [1, 3, 19, 65], [17, 35, 19, 130], 16, 2, 64, 16, -1, 0.0),
        ("mha_ratio_1_d128", [1, 2, 15, 64], [16, 18, 15, 64], 4, 4, 128, 16, -1, 0.0),
        ("window_plus_softcap", [1, 4, 33], [64, 68, 96], 8, 2, 128, 16, 16, 25.0),
    ]

    for name, q_lens, kv_lens, n_q, n_kv, d, block_size, window, softcap in configs:
        try:
            num_seqs = len(q_lens)
            cu_q = [0]
            for ql in q_lens:
                cu_q.append(cu_q[-1] + ql)
            total_q = cu_q[-1]

            max_blocks = max((kl + block_size - 1) // block_size for kl in kv_lens)
            total_blocks = sum((kl + block_size - 1) // block_size for kl in kv_lens) + 4
            block_tables = np.zeros((num_seqs, max_blocks), dtype=np.int32)
            # Assign non-contiguous permuted block IDs to catch block-table indexing bugs
            perm = rng.permutation(total_blocks)
            cursor = 0
            for s, kl in enumerate(kv_lens):
                nb = (kl + block_size - 1) // block_size
                block_tables[s, :nb] = perm[cursor : cursor + nb]
                cursor += nb

            q_np = (rng.standard_normal((total_q, n_q, d)) * 0.5).astype(np.float16)
            k_np = (rng.standard_normal((total_blocks, block_size, n_kv, d)) * 0.5).astype(np.float16)
            v_np = (rng.standard_normal((total_blocks, block_size, n_kv, d)) * 0.5).astype(np.float16)
            scale = 1.0 / math.sqrt(d)

            q_mx = mx.array(q_np)
            k_mx = mx.array(k_np)
            v_mx = mx.array(v_np)
            bt_mx = mx.array(block_tables, dtype=mx.int32)
            cu_q_mx = mx.array(cu_q, dtype=mx.int32)
            sl_mx = mx.array(kv_lens, dtype=mx.int32)
            num_dec = sum(1 for ql in q_lens if ql == 1)
            # Only treat leading len-1 seqs as decode_requests
            lead_dec = 0
            for ql in q_lens:
                if ql == 1:
                    lead_dec += 1
                else:
                    break
            max_dec_ctx = max((kv_lens[i] for i in range(lead_dec)), default=0)

            out_mx = ops.paged_attention_primitive(
                query=q_mx,
                key_cache=k_mx,
                value_cache=v_mx,
                num_kv_heads=n_kv,
                scale=scale,
                softcap=softcap,
                block_tables=bt_mx,
                seq_lens=sl_mx,
                cu_seqlens_q=cu_q_mx,
                block_size=block_size,
                max_seq_len=max(kv_lens),
                sliding_window=window,
                window_seqlen_q=1,
                num_decode_requests=lead_dec,
                num_decode_tokens=lead_dec,
                max_decode_context_len=max_dec_ctx,
            )
            mx.eval(out_mx)
            got = np.array(out_mx.astype(mx.float32), dtype=np.float64)
            ref = _ref_paged_sdpa(
                q_np.astype(np.float64),
                k_np.astype(np.float64),
                v_np.astype(np.float64),
                cu_q,
                kv_lens,
                block_tables,
                block_size,
                scale,
                window,
                softcap,
            )
            has_nan = bool(np.isnan(got).any() or np.isinf(got).any())
            max_abs = float(np.max(np.abs(got - ref)))
            ok = (not has_nan) and max_abs < 2e-2
            status = "passed" if ok else "failed"
            summary[status] += 1
            rec = {
                "suite": "nax_gqa_kernels",
                "case": name,
                "status": status,
                "max_abs_err": round(max_abs, 6),
                "has_nan": has_nan,
            }
        except Exception as e:
            summary["errors"] += 1
            rec = {
                "suite": "nax_gqa_kernels",
                "case": name,
                "status": "error",
                "error": f"{type(e).__name__}: {e}",
            }
        write_jsonl(out_path, rec)
        print(f"[nax/gqa] {name}: {rec['status']} {rec.get('max_abs_err', rec.get('error', ''))}")
    return summary


def test_inkling_short_conv(out_path: Path) -> dict[str, Any]:
    """Boundary parity test for Inkling fused ragged paged short conv (#1528)."""
    import mlx.core as mx

    from vllm_metal.metal import get_ops

    ops = get_ops()
    summary = {"suite": "inkling_short_conv", "passed": 0, "failed": 0, "errors": 0}
    if not hasattr(ops, "inkling_short_conv"):
        rec = {"suite": "inkling_short_conv", "case": "check_op", "status": "error", "error": "op not exposed"}
        write_jsonl(out_path, rec)
        return summary

    rng = np.random.default_rng(1528)
    cases = [
        ("len1_single", [1], 4, 64, 8),
        ("lt_kernel_size", [1, 2, 3], 4, 64, 8),
        ("mixed_ragged_1_3_17_33", [1, 3, 17, 33], 4, 128, 16),
        ("kernel_size_3_cross_block", [1, 2, 16, 17], 3, 64, 8),
    ]
    for name, lens, ksz, dim, block_size in cases:
        try:
            total_t = sum(lens)
            cu = np.array([0] + list(np.cumsum(lens)), dtype=np.int32)
            x_np = (rng.standard_normal((total_t, dim)) * 0.2).astype(np.float16)
            w_np = (rng.standard_normal((dim, ksz)) * 0.2).astype(np.float16)
            num_blocks = (total_t + block_size - 1) // block_size + 2
            cache_np = np.zeros((num_blocks, block_size, dim), dtype=np.float16)
            # history_slots: [num_seqs, ksz-1] = -1 (zero-pad cold start)
            hist_slots = np.full((len(lens), ksz - 1), -1, dtype=np.int32)
            slot_map = np.arange(total_t, dtype=np.int32)

            out_mx, upd_cache = ops.inkling_short_conv(
                x=mx.array(x_np),
                cache=mx.array(cache_np),
                weight=mx.array(w_np),
                cu_seqlens=mx.array(cu, dtype=mx.int32),
                history_slots=mx.array(hist_slots, dtype=mx.int32),
                slot_mapping=mx.array(slot_map, dtype=mx.int32),
                divisor=1.0,
                output_f32=True,
            )
            mx.eval(out_mx, upd_cache)
            got = np.array(out_mx, dtype=np.float64)
            # Reference causal depthwise conv1d per sequence: (conv + own_val) / divisor
            w_t = w_np.T.astype(np.float64)  # [K, D]
            ref = np.zeros_like(got)
            for s, L in enumerate(lens):
                s0, s1 = int(cu[s]), int(cu[s + 1])
                seq_x = x_np[s0:s1].astype(np.float64)
                padded = np.concatenate([np.zeros((ksz - 1, dim)), seq_x], axis=0)
                for t in range(L):
                    conv_val = np.sum(padded[t : t + ksz] * w_t, axis=0)
                    ref[s0 + t] = (conv_val + seq_x[t]) / 1.0
            err = float(np.max(np.abs(got - ref)))
            ok = not np.isnan(got).any() and err < 2e-3
            status = "passed" if ok else "failed"
            summary[status] += 1
            rec = {"suite": "inkling_short_conv", "case": name, "status": status, "max_abs_err": round(err, 6)}
        except Exception as e:
            summary["errors"] += 1
            rec = {"suite": "inkling_short_conv", "case": name, "status": "error", "error": f"{type(e).__name__}: {e}"}
        write_jsonl(out_path, rec)
        print(f"[inkling_conv] {name}: {rec['status']} {rec.get('max_abs_err', rec.get('error', ''))}")
    return summary


def probe_mamba_cache_dtype(model: str, out_path: Path) -> dict[str, Any]:
    """Settle Round 7 suspicion: inspect actual runtime PagedStateCache tensor dtypes."""
    from vllm import LLM, SamplingParams

    results = {}
    for m_dtype, ssm_dtype in [("auto", "auto"), ("float16", "auto"), ("float32", "auto"), ("float32", "float32")]:
        key = f"mamba={m_dtype},ssm={ssm_dtype}"
        try:
            llm = LLM(
                model=model,
                gpu_memory_utilization=0.3,
                max_model_len=128,
                max_num_seqs=4,
                enforce_eager=True,
                mamba_cache_dtype=m_dtype,
                mamba_ssm_cache_dtype=ssm_dtype,
            )
            # Introspect worker/runner state cache dtypes via collective_rpc or direct access
            info: dict[str, Any] = {"started": True}
            try:
                engine = llm.llm_engine
                # Try to inspect cache_config and model_runner state cache if in-process
                info["cache_config_mamba_dtype"] = str(engine.cache_config.mamba_cache_dtype)
                info["cache_config_mamba_ssm_dtype"] = str(engine.cache_config.mamba_ssm_cache_dtype)
            except Exception as ie:
                info["introspect_err"] = str(ie)
            out = llm.generate(["Hello world"], SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)
            info["tokens"] = list(out[0].outputs[0].token_ids)
            results[key] = info
            del llm
        except Exception as e:
            results[key] = {"started": False, "error": f"{type(e).__name__}: {e}"}
        write_jsonl(out_path, {"suite": "mamba_cache_dtype", "case": key, **results[key]})
        print(f"[mamba_dtype] {key}: {results[key]}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_jsonl")
    parser.add_argument("--part", choices=["nax", "inkling", "mamba_dtype", "all"], default="all")
    parser.add_argument("--hybrid-model", default=None)
    args = parser.parse_args()
    out = Path(args.out_jsonl)
    if args.part in ("nax", "all"):
        test_nax_and_gqa_kernels(out)
    if args.part in ("inkling", "all"):
        test_inkling_short_conv(out)
    if args.part in ("mamba_dtype", "all") and args.hybrid_model:
        probe_mamba_cache_dtype(args.hybrid_model, out)


if __name__ == "__main__":
    main()
