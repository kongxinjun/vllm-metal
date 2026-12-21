# SPDX-License-Identifier: Apache-2.0
"""Round-4 chi-square sampler test re-pointed at the #1474 filter kernel.

#1474 replaced the sort-based MLX filter with a histogram / radix-select
shader that keeps at most 1024 candidates in threadgroup memory, and #1473
moved min-p to log space. This run adds the configurations that exercise the
new structure: top-k and nucleus sizes past 1024 on large vocabularies, flat
and far-tail rows (tokens > 16 nats below the max share one histogram bin),
extreme top-p / min-p, low temperatures. The analytic float64 distribution
and goodness-of-fit come from ``hunt/round4/sampler_stats.py``.

    python hunt/round6/sampler_stats.py --configs 80 --paths native,seeded,torch
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path

import mlx.core as mx
import numpy as np
from scipy import stats
from vllm.sampling_params import SamplingParams

_spec = importlib.util.spec_from_file_location(
    "r4stats", Path(__file__).resolve().parents[1] / "round4" / "sampler_stats.py")
r4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r4)

from vllm_metal.v1.sampling_batch import SamplingBatch, native_sampling_key  # noqa: E402


def make_logits(rng: np.random.Generator, kind: str, vocab: int) -> np.ndarray:
    if kind == "flat":
        x = np.zeros(vocab)
        x[rng.integers(0, vocab, 3)] = rng.normal(0, 0.5, 3)
        return x
    if kind == "far_tail":
        x = rng.normal(-25, 2, vocab)
        x[rng.integers(0, vocab, 30)] = rng.normal(0, 1, 30)
        return x
    if kind == "bin_ties":  # exact ties on the 1/16-logit histogram grid
        return np.round(rng.standard_normal(vocab) * 16) / 16
    return r4.make_logits(rng, kind, vocab)


def draw_native(logits: np.ndarray, sp: SamplingParams, n: int, seed: int) -> np.ndarray:
    vocab = logits.size
    chunk_rows = max(1, min(4096, (256 << 20) // (4 * vocab)))
    row = mx.array(logits.astype(np.float32))[None]
    out = []
    for chunk in range(0, n, chunk_rows):
        rows = min(chunk_rows, n - chunk)
        batch = mx.broadcast_to(row, (rows, vocab))
        toks = SamplingBatch._native_random_tokens(
            batch, [sp] * rows, native_sampling_key(seed, chunk, domain="engine"))
        mx.eval(toks)
        out.extend(toks.tolist())
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", type=int, default=80)
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--paths", default="native,seeded")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    paths = args.paths.split(",")
    rng = random.Random(args.seed)
    pvals: dict[str, list[float]] = {p: [] for p in paths}
    failures = 0
    for i in range(args.configs):
        vocab = rng.choice([7, 1000, 1025, 4096, 32000, 151936])
        kind = rng.choice(["normal", "zipf", "ties", "flat", "far_tail", "bin_ties"])
        logits = make_logits(np.random.default_rng(rng.randrange(1 << 30)), kind, vocab)
        sp = SamplingParams(
            temperature=rng.choice([0.05, 0.25, 0.7, 1.0, 1.5]),
            top_k=rng.choice([0, 0, 1, 50, 1023, 1024, 1025, 3000]),
            top_p=rng.choice([1.0, 1.0, 0.999999, 0.9, 0.5, 1e-9]),
            min_p=rng.choice([0.0, 0.0, 1e-9, 0.05, 1.0]),
        )
        probs = r4.analytic(logits, sp.temperature, sp.top_k, sp.top_p, sp.min_p)
        for path in paths:
            n = args.draws if path != "seeded" else min(args.draws, 2000)
            if vocab >= 32000 and path != "native":
                n = min(n, 1000)
            s_seed = rng.randrange(1 << 30)
            s = (draw_native(logits, sp, n, s_seed) if path == "native"
                 else r4.draw(path, logits, sp, n, seed=s_seed))
            if kind in ("ties", "bin_ties", "flat"):
                _, inv = np.unique(logits, return_inverse=True)
                r = r4.gof(inv[s], np.bincount(inv, weights=probs))
            else:
                r = r4.gof(s, probs)
            if r["bins"] >= 3:
                pvals[path].append(r["p"])
            bad = r["illegal"] > 0 or r["p"] < 1e-4
            failures += bad
            rec = {"i": i, "path": path, "vocab": vocab, "kind": kind, **r4._kw(sp), **r}
            print(("FAIL " if bad else "ok   ") + json.dumps(rec), flush=True)
    for path, ps in pvals.items():
        ks = stats.kstest(ps, "uniform").pvalue if len(ps) > 3 else float("nan")
        print(f"{path}: {len(ps)} configs, min p={min(ps) if ps else float('nan'):.3g}, KS(uniform) p={ks:.3g}")
    print(f"failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
