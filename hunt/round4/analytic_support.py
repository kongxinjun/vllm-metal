# SPDX-License-Identifier: Apache-2.0
"""Tie-aware candidate sets under vLLM sampling semantics."""

from __future__ import annotations

import numpy as np


def candidate_set(logits: np.ndarray, sp) -> set[int]:
    """Tokens that may legally be drawn (ties at a cut boundary all count).

    Order: temperature -> top-k (value threshold) -> min-p -> top-p. Greedy
    rows may return any maximal token; the native path picks the lowest id.
    """
    if sp.temperature < 1e-5:
        return {int(np.flatnonzero(logits == logits.max()).min())}
    x = logits / sp.temperature
    keep = np.ones(x.size, bool)
    if 0 < sp.top_k < x.size:
        keep &= x >= np.sort(x)[::-1][sp.top_k - 1]
    if sp.min_p > 0:
        p = np.exp(np.where(keep, x, -np.inf) - x[keep].max())
        p /= p.sum()
        keep &= p >= sp.min_p * p.max() * (1 - 1e-5)
    if sp.top_p < 1.0:
        p = np.exp(np.where(keep, x, -np.inf) - x[keep].max())
        p /= p.sum()
        # Positional cut among ties: a tied value is allowed if any copy of it
        # could fall before the cut, so use the mass strictly above the value.
        above = np.array([p[p > v].sum() for v in p])
        keep &= above < sp.top_p * (1 + 1e-5)
    return set(np.flatnonzero(keep).tolist())
