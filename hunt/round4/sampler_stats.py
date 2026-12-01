# SPDX-License-Identifier: Apache-2.0
"""Goodness-of-fit tests for the Metal samplers against analytic distributions.

For each random configuration (logit shape, temperature, top-k, top-p, min-p)
draw N samples and run a chi-square test against the float64 distribution
vLLM's semantics define (temperature -> top-k -> min-p -> top-p). Tokens of
zero analytic mass must never be drawn. Under a correct sampler the p-values
are uniform, so the script also KS-tests the collected p-values.

Paths: ``native`` (MLX Gumbel kernel, unseeded batch rows), ``seeded``
(per-request seed keys over successive output positions), ``torch`` (vendored
vLLM sampler on CPU, forced by asking for sample logprobs).

Usage: python hunt/round4/sampler_stats.py --configs 60 --draws 20000
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from scipy import stats
from vllm.sampling_params import SamplingParams

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vllm_metal.v1.sampling import Sampler  # noqa: E402
from vllm_metal.v1.sampling_batch import (  # noqa: E402
    SamplingBatch,
    create_request_generator,
    native_sampling_key,
    sample_from_logits,
)


def analytic(logits: np.ndarray, t: float, k: int, p: float, min_p: float) -> np.ndarray:
    x = logits.astype(np.float64) / t
    v = x.size
    order = np.argsort(-x, kind="stable")
    xs = x[order]
    if 0 < k < v:
        xs = np.where(xs < xs[k - 1], -np.inf, xs)
    if min_p > 0:
        pr = np.exp(xs - xs.max())
        pr /= pr.sum()
        xs = np.where(pr >= min_p * pr[0], xs, -np.inf)
    if p < 1.0:
        pr = np.exp(xs - xs.max())
        pr /= pr.sum()
        lead = np.cumsum(pr) - pr
        xs = np.where(lead < p, xs, -np.inf)
    pr = np.exp(xs - xs.max())
    pr /= pr.sum()
    out = np.zeros(v)
    out[order] = pr
    return out


def make_logits(rng: np.random.Generator, kind: str, vocab: int) -> np.ndarray:
    if kind == "normal":
        return rng.standard_normal(vocab) * rng.choice([0.5, 2.0, 5.0])
    if kind == "zipf":  # LM-like: a handful of likely tokens, long tail
        ranks = rng.permutation(vocab) + 1
        return -1.1 * np.log(ranks) * rng.choice([1.0, 3.0]) + rng.standard_normal(vocab) * 0.1
    if kind == "ties":  # many exact ties around the top-k / top-p boundary
        return np.round(rng.standard_normal(vocab) * 2) / 2
    raise ValueError(kind)


def draw(path: str, logits: np.ndarray, sp: SamplingParams, n: int, seed: int) -> np.ndarray:
    vocab = logits.size
    if path == "native":
        batch = mx.array(np.broadcast_to(logits.astype(np.float32), (n, vocab)))
        out = []
        for chunk in range(0, n, 4096):
            rows = min(4096, n - chunk)
            toks = SamplingBatch._native_random_tokens(
                batch[:rows], [sp] * rows, native_sampling_key(seed, chunk, domain="engine")
            )
            mx.eval(toks)
            out.extend(toks.tolist())
        return np.array(out)
    if path == "seeded":
        # One request with a fixed seed, successive output positions.
        row = mx.array(logits.astype(np.float32))[None]
        sps = [SamplingParams(**{**_kw(sp), "seed": seed})]
        out = []
        for pos in range(n):
            toks = SamplingBatch._native_random_tokens(
                row, sps, None, row_keys=[native_sampling_key(seed, pos)]
            )
            mx.eval(toks)
            out.append(toks.item())
        return np.array(out)
    if path == "torch":
        torch.manual_seed(seed)
        sampler = Sampler()
        sp_lp = SamplingParams(**{**_kw(sp), "logprobs": 1})
        rows = 512
        out = []
        for _ in range(0, n, rows):
            b = SamplingBatch([sp_lp] * rows, [[1]] * rows, [[]] * rows, vocab_size=vocab)
            res = sample_from_logits(
                mx.array(np.tile(logits.astype(np.float32), (rows, 1))), b, sampler
            )
            out.extend(res.token_ids)
        return np.array(out[:n])
    if path == "torch_seeded":
        sp_s = SamplingParams(**{**_kw(sp), "seed": seed, "logprobs": 1})
        gen = create_request_generator(sp_s)
        sampler = Sampler()
        out = []
        for _ in range(n):
            b = SamplingBatch([sp_s], [[1]], [[]], vocab_size=vocab, generators={0: gen})
            res = sample_from_logits(mx.array(logits.astype(np.float32))[None], b, sampler)
            out.append(res.token_ids[0])
        return np.array(out)
    raise ValueError(path)


def _kw(sp: SamplingParams) -> dict:
    return {"temperature": sp.temperature, "top_k": sp.top_k, "top_p": sp.top_p, "min_p": sp.min_p}


def gof(samples: np.ndarray, probs: np.ndarray) -> dict:
    counts = np.bincount(samples, minlength=probs.size)
    illegal = int(counts[probs == 0].sum())
    n = samples.size
    exp = probs * n
    big = exp >= 5
    obs_b, exp_b = list(counts[big]), list(exp[big])
    rest_o, rest_e = counts[~big & (probs > 0)].sum(), exp[~big & (probs > 0)].sum()
    if rest_e > 0:
        obs_b.append(rest_o)
        exp_b.append(rest_e)
    if len(exp_b) < 2:
        return {"p": 1.0, "illegal": illegal, "bins": len(exp_b)}
    exp_b = np.array(exp_b) * (sum(obs_b) / sum(exp_b))
    p = float(stats.chisquare(obs_b, exp_b).pvalue)
    return {"p": p, "illegal": illegal, "bins": len(exp_b)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", type=int, default=40)
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--paths", default="native,torch")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    paths = args.paths.split(",")
    rng = random.Random(args.seed)
    pvals: dict[str, list[float]] = {p: [] for p in paths}
    failures = 0
    for i in range(args.configs):
        vocab = rng.choice([7, 64, 1000, 4096, 32000])
        kind = rng.choice(["normal", "zipf", "ties"])
        logits = make_logits(np.random.default_rng(rng.randrange(1 << 30)), kind, vocab)
        sp = SamplingParams(
            temperature=rng.choice([0.25, 0.7, 1.0, 1.5]),
            top_k=rng.choice([0, 0, 1, 5, 50]),
            top_p=rng.choice([1.0, 1.0, 0.9, 0.5, 0.1]),
            min_p=rng.choice([0.0, 0.0, 0.05, 0.3]),
        )
        probs = analytic(logits, sp.temperature, sp.top_k, sp.top_p, sp.min_p)
        for path in paths:
            n = args.draws if "seeded" not in path else min(args.draws, 3000)
            s = draw(path, logits, sp, n, seed=rng.randrange(1 << 30))
            if kind == "ties":
                # Which tied tokens survive a top-k/top-p boundary is positional
                # (implementation-defined); the mass per tied value class is not.
                _, inv = np.unique(logits, return_inverse=True)
                r = gof(inv[s], np.bincount(inv, weights=probs))
            else:
                r = gof(s, probs)
            if r["bins"] >= 3:  # 1-2 bins give degenerate p-values (often exactly 1)
                pvals[path].append(r["p"])
            bad = r["illegal"] > 0 or r["p"] < 1e-4
            failures += bad
            rec = {"i": i, "path": path, "vocab": vocab, "kind": kind, **_kw(sp), **r}
            print(("FAIL " if bad else "ok   ") + json.dumps(rec), flush=True)
    for path, ps in pvals.items():
        ks = stats.kstest(ps, "uniform").pvalue if len(ps) > 3 else float("nan")
        print(f"{path}: {len(ps)} configs, min p={min(ps):.3g}, KS(uniform) p={ks:.3g}")
    print(f"failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
