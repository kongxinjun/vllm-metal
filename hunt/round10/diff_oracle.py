"""Differential oracle helpers: MLX vs PyTorch-MPS and Mixed Batch vs Serial Reference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParityResult:
    exact_matches: int
    total_tokens: int
    first_mismatch: dict[str, Any] | None

    @property
    def ok(self) -> bool:
        return self.exact_matches == self.total_tokens


def compare_token_sequences(
    ref_seqs: list[list[int]],
    cand_seqs: list[list[int]],
) -> ParityResult:
    assert len(ref_seqs) == len(cand_seqs), (
        f"Batch size mismatch: {len(ref_seqs)} vs {len(cand_seqs)}"
    )
    exact = 0
    total = 0
    first_mismatch = None
    for idx, (r, c) in enumerate(zip(ref_seqs, cand_seqs, strict=True)):
        n = min(len(r), len(c))
        if len(r) != len(c) and first_mismatch is None:
            first_mismatch = {
                "req_idx": idx,
                "reason": "length_mismatch",
                "ref_len": len(r),
                "cand_len": len(c),
            }
        for pos in range(n):
            total += 1
            if r[pos] == c[pos]:
                exact += 1
            elif first_mismatch is None:
                first_mismatch = {
                    "req_idx": idx,
                    "pos": pos,
                    "ref_token": r[pos],
                    "cand_token": c[pos],
                }
    return ParityResult(exact_matches=exact, total_tokens=total, first_mismatch=first_mismatch)


def max_abs_diff(a: Any, b: Any) -> float:
    import numpy as np

    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    if arr_a.size == 0:
        return 0.0
    if not (np.isfinite(arr_a).all() and np.isfinite(arr_b).all()):
        return float("inf")
    return float(np.max(np.abs(arr_a - arr_b)))
