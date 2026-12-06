# SPDX-License-Identifier: Apache-2.0
"""Three-way differential fuzz of the shared Metal sampling filter (#1474/#1473).

For each random row and (temperature, top_k, top_p, min_p):

* MLX:  ``get_ops().sampling_filter`` (what ``SamplingBatch`` dispatches);
* MPS:  temperature + log-space min-p in torch, then
        ``pytorch_backend.sampling.apply_top_k_top_p`` (in-place shader entry);
* ref:  float64 vLLM semantics: x/T; min-p keeps x >= max + log(min_p);
        top-k keeps x >= k-th largest (boundary ties kept); top-p sorts the
        survivors descending (ties by token id), keeps the shortest prefix
        whose mass reaches p.

The kept sets are compared. A difference counts as *borderline* when the
token sits on a cutoff (its logit equals the boundary value, its scaled logit
is within 1e-5 of the min-p threshold, or its prefix mass is within 1e-5 of
p); anything else is *hard*. MLX vs MPS run the same shader on the same
float32 input, so with T == 1 and min_p == 0 they must agree exactly.

Row shapes stress the kernel's structure: 1/16-logit histogram bins and a
1024-entry candidate buffer (flat rows, many exact ties, bf16 grids, top-k or
nucleus sizes past 1024, tails > 16 nats below the max), -inf masks, +inf.

    python hunt/round6/sampling_filter_fuzz.py --cases 3000 --seed 0
"""

from __future__ import annotations

import argparse
import json
import random

import mlx.core as mx
import numpy as np
import torch

from vllm_metal.metal import get_ops
from vllm_metal.pytorch_backend.sampling import apply_top_k_top_p

VOCABS = [2, 7, 31, 511, 512, 513, 1023, 1024, 1025, 4097, 32000, 151936, 262144]


def make_row(rng: np.random.Generator, pyr: random.Random, vocab: int) -> tuple[np.ndarray, str]:
    kind = pyr.choice(["normal", "normal", "wide", "flat", "grid", "bf16", "spike", "zipf",
                       "two_level", "far_tail"])
    if kind == "normal":
        x = rng.normal(0, pyr.choice([0.5, 2, 5]), vocab)
    elif kind == "wide":
        x = rng.normal(0, 40, vocab)
    elif kind == "flat":
        x = np.full(vocab, pyr.choice([0.0, 3.5, -7.0]))
    elif kind == "grid":  # exact ties on the histogram bin width
        x = np.round(rng.normal(0, 2, vocab) * 16) / 16
    elif kind == "bf16":
        x = np.array(mx.array(rng.normal(0, 3, vocab).astype(np.float32)).astype(mx.bfloat16).astype(mx.float32))
    elif kind == "spike":
        x = rng.normal(0, 1, vocab)
        x[rng.integers(0, vocab, pyr.randint(1, 3))] += pyr.choice([8, 20, 60])
    elif kind == "zipf":
        x = -np.log(np.arange(1, vocab + 1)) * pyr.choice([0.7, 1.0, 1.3])
        rng.shuffle(x)
    elif kind == "two_level":  # a big tie group just above a big tie group
        x = np.where(rng.random(vocab) < 0.3, 1.0, 0.0) + rng.choice([0, 1e-7], vocab)
    else:  # far_tail: a few near the max, the rest > 16 nats below it
        x = rng.normal(-30, 3, vocab)
        x[rng.integers(0, vocab, pyr.randint(1, 40))] = rng.normal(0, 1)
    if pyr.random() < 0.25:
        frac = pyr.choice([0.1, 0.5, 0.99])
        mask = rng.random(vocab) < frac
        mask[rng.integers(0, vocab)] = False  # keep at least one finite logit
        x = np.where(mask, -np.inf, x)
    if pyr.random() < 0.03:
        x[rng.integers(0, vocab)] = np.inf
    return x.astype(np.float32), kind


def reference(x32: np.ndarray, temp: float, k: int, p: float, min_p: float):
    """float64 vLLM semantics; also returns per-token borderline flags."""
    v = len(x32)
    x = (x32 / np.float32(temp)).astype(np.float32).astype(np.float64) if temp > 0 else x32.astype(np.float64)
    keep = np.isfinite(x) | (x == np.inf)
    keep &= ~np.isnan(x)
    border = np.zeros(v, bool)
    if temp <= 0:
        return keep, border
    xmax = np.max(x[keep]) if keep.any() else -np.inf
    if min_p > 0:
        thr = xmax + np.log(min_p)
        border |= np.abs(x - thr) <= 1e-5 * max(1.0, abs(thr))
        keep &= x >= thr
    if 0 < k < v:
        kth = np.sort(x[np.isfinite(x) | (x == np.inf)])[::-1]
        if len(kth) > k:
            kv = kth[k - 1]
            border |= x == kv
            keep &= x >= kv
    if p < 1.0 and np.isfinite(xmax):
        idx = np.nonzero(keep)[0]
        order = idx[np.lexsort((idx, -x[idx]))]  # descending, ties by id
        w = np.exp(x[order] - xmax)
        cum = np.cumsum(w) / w.sum()
        before = np.concatenate([[0.0], cum[:-1]])
        kept_n = int(np.searchsorted(cum, p, side="left")) + 1
        kept_n = min(max(kept_n, 1), len(order))
        new_keep = np.zeros(v, bool)
        new_keep[order[:kept_n]] = True
        # Tokens whose prefix mass straddles p, or tie with the cutoff logit.
        cut_val = x[order[kept_n - 1]]
        border[order[np.abs(before - p) <= 1e-5]] = True
        border[order[np.abs(cum - p) <= 1e-5]] = True
        border |= (x == cut_val) & keep
        keep = new_keep
    return keep, border


def run_mlx(rows: np.ndarray, temps, ks, ps, mps_, dtype) -> np.ndarray:
    out = get_ops().sampling_filter(
        mx.array(rows).astype(dtype), mx.array(temps, dtype=mx.float32),
        mx.array(ks, dtype=mx.int32), mx.array(ps, dtype=mx.float32),
        mx.array(mps_, dtype=mx.float32))
    mx.eval(out)
    return np.array(out)


def run_mps(rows: np.ndarray, temps, ks, ps, mps_) -> np.ndarray:
    t = torch.from_numpy(rows.copy()).to("mps")
    temp = torch.tensor(temps, device="mps")
    t.div_(torch.where(temp == 0, 1, temp)[:, None])
    mp = torch.tensor(mps_, device="mps")
    if (mp > 0).any():
        thr = t.amax(-1, keepdim=True) + mp[:, None].log()
        t.masked_fill_((mp[:, None] > 0) & (t < thr), -float("inf"))
    k = torch.tensor(ks, dtype=torch.int32)
    p = torch.tensor(ps, dtype=torch.float32)
    out = apply_top_k_top_p(t, k, p)
    torch.mps.synchronize()
    return out.cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/tmp/r6/sampling_filter.jsonl")
    args = ap.parse_args()
    pyr = random.Random(args.seed)
    rng = np.random.default_rng(args.seed)
    stats = {"cases": 0, "hard_ref_mlx": 0, "border_ref_mlx": 0, "hard_ref_mps": 0,
             "mlx_vs_mps_exact_diff": 0, "nonmasked_value_changed": 0, "errors": 0}
    with open(args.out, "w") as fh:
        for case in range(args.cases):
            vocab = pyr.choice(VOCABS)
            n_rows = pyr.choice([1, 1, 2, 5])
            rows, kinds, temps, ks, ps, mins = [], [], [], [], [], []
            for _ in range(n_rows):
                x, kind = make_row(rng, pyr, vocab)
                rows.append(x)
                kinds.append(kind)
                temps.append(pyr.choice([0.0, 1e-3, 0.3, 1.0, 1.0, 1.7, 100.0]))
                ks.append(pyr.choice([0, 0, 1, 2, 5, 50, 1023, 1024, 1025, 2000, vocab - 1, vocab, vocab + 5, -1]))
                ps.append(pyr.choice([1.0, 1.0, 0.999999, 0.95, 0.9, 0.5, 1e-6, 1e-9]))
                mins.append(pyr.choice([0.0, 0.0, 0.0, 1e-9, 0.05, 0.5, 1.0]))
                if temps[-1] == 0.0:  # SamplingBatch neutralizes greedy rows
                    ks[-1], ps[-1], mins[-1] = 0, 1.0, 0.0
            arr = np.stack(rows)
            dtype = pyr.choice([mx.float32, mx.float32, mx.float16, mx.bfloat16])
            try:
                got = run_mlx(arr, temps, ks, ps, mins, dtype)
                arr_in = np.array(mx.array(arr).astype(dtype).astype(mx.float32))
                got_mps = run_mps(arr_in, temps, ks, ps, mins)
            except Exception as exc:  # noqa: BLE001 - record and continue
                stats["errors"] += 1
                fh.write(json.dumps({"case": case, "error": f"{type(exc).__name__}: {exc}"[:300]}) + "\n")
                continue
            stats["cases"] += 1
            for r in range(n_rows):
                keep_ref, border = reference(arr_in[r], temps[r], ks[r], ps[r], mins[r])
                keep_mlx = got[r] > -np.inf
                keep_mps = got_mps[r] > -np.inf
                if temps[r] > 0:
                    # Kept entries must carry the scaled logit unchanged.
                    scaled = arr_in[r] / np.float32(temps[r])
                    sel = keep_mlx & np.isfinite(scaled)
                    if not np.array_equal(got[r][sel], scaled[sel]):
                        stats["nonmasked_value_changed"] += 1
                d_mlx = keep_ref != keep_mlx
                d_mps = keep_ref != keep_mps
                hard_mlx = int((d_mlx & ~border).sum())
                hard_mps = int((d_mps & ~border).sum())
                exact_pair = temps[r] in (0.0, 1.0) and mins[r] == 0.0
                mlx_mps_diff = int((keep_mlx != keep_mps).sum()) if exact_pair else 0
                stats["hard_ref_mlx"] += hard_mlx > 0
                stats["border_ref_mlx"] += int(d_mlx.any() and hard_mlx == 0)
                stats["hard_ref_mps"] += hard_mps > 0
                stats["mlx_vs_mps_exact_diff"] += mlx_mps_diff > 0
                if hard_mlx or hard_mps or mlx_mps_diff:
                    rec = {"case": case, "row": r, "vocab": vocab, "kind": kinds[r], "dtype": str(dtype),
                           "temp": temps[r], "k": ks[r], "p": ps[r], "min_p": mins[r],
                           "n_ref": int(keep_ref.sum()), "n_mlx": int(keep_mlx.sum()),
                           "n_mps": int(keep_mps.sum()), "hard_mlx": hard_mlx, "hard_mps": hard_mps,
                           "mlx_mps_diff": mlx_mps_diff}
                    fh.write(json.dumps(rec) + "\n")
                    print("MISMATCH", json.dumps(rec), flush=True)
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
