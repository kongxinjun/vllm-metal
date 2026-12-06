# SPDX-License-Identifier: Apache-2.0
"""Property test of the TurboQuant prefill planner (CPU only).

For random batches (lengths, contexts, shared prefixes, translated block sizes,
workspace limits) ``_turboquant_prefill_plan`` must:

* map every admitted request's kernel block j to a materialized buffer block
  whose source is ``raw_table[j // ratio] * ratio + j % ratio`` (shared
  sources deduplicated, so the same source never appears twice);
* materialize exactly the gathered pages/offsets of those sources;
* restore the original query order: concat(prefill rows, fallback rows)[restore]
  is the identity;
* never exceed the workspace limit it was given;
* admit only requests with at least the policy's minimum new tokens.

    pytest -q hunt/round6/test_tq_prefill_plan.py -p no:cacheprovider
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vllm_metal.attention.impls.sdpa import _KernelMetadata  # noqa: E402
from vllm_metal.attention.impls.turboquant_prefill import (  # noqa: E402
    _turboquant_prefill_plan,
    min_prefill_tokens,
)
from vllm_metal.attention.block_tables import build_block_tables  # noqa: E402


@st.composite
def batches(draw):
    kernel_bs = draw(st.sampled_from([8, 16, 32]))
    ratio = draw(st.sampled_from([1, 1, 2, 9]))
    cache_bs = kernel_bs * ratio
    n = draw(st.integers(1, 6))
    pool = draw(st.integers(n, 4 * n + 8))
    shared = draw(st.lists(st.integers(0, pool - 1), min_size=0, max_size=3, unique=True))
    reqs = []
    for _ in range(n):
        q = draw(st.sampled_from([1, 5, 127, 128, 129, 256, 300, 700, 1024]))
        ctx = q + draw(st.integers(0, 900))
        pages = -(-ctx // cache_bs)
        prefix = shared[: draw(st.integers(0, len(shared)))]
        rest = draw(st.lists(st.integers(0, pool - 1), min_size=pages, max_size=pages))
        table = (prefix + rest)[:pages]
        reqs.append((q, ctx, table))
    limit = draw(st.sampled_from([1 << 22, 1 << 23, 1 << 24, 1 << 25, 1 << 26, 1 << 28]))
    return kernel_bs, cache_bs, reqs, limit


@settings(max_examples=6000, deadline=None, suppress_health_check=list(HealthCheck))
@given(batches(), st.sampled_from([(16, 8, 128), (8, 2, 128), (32, 8, 128), (8, 8, 256)]))
def test_plan_properties(batch, geometry):
    kernel_bs, cache_bs, reqs, limit = batch
    nq, nkv, hd = geometry
    lengths = [q for q, _, _ in reqs]
    contexts = [c for _, c, _ in reqs]
    raw = [t for _, _, t in reqs]
    cu = [0] + list(np.cumsum(lengths).tolist())
    ctx = SimpleNamespace(cu_seqlens=cu, context_lens=contexts)
    tables, kbs = build_block_tables(raw, cache_bs)
    meta = _KernelMetadata(
        slot_mapping=mx.zeros((1,), mx.int64), seq_lens=mx.array(contexts, mx.int32),
        cu_seqlens_q=mx.array(cu, mx.int32), block_tables=tables, block_size=kbs,
        max_seq_len=max(contexts), tq_prefill_workspace_bytes=limit)
    plan = _turboquant_prefill_plan(ctx, meta, raw, cache_bs, nq, nkv, hd,
                                    key_quant_type="q8_0", value_bits=4)
    if plan is None:
        event("no plan")
        return
    event("plan with fallback" if plan.fallback is not None else "plan, whole batch")
    ratio = cache_bs // kbs
    assert plan.workspace_bytes <= limit
    # Gathered (page, offset) pairs, one kernel block per kbs rows.
    pages = np.array(plan.pool_pages).reshape(-1, kbs)
    offs = np.array(plan.pool_offsets).reshape(-1, kbs)
    sources = []
    for p, o in zip(pages, offs):
        assert (p == p[0]).all() and (np.diff(o) == 1).all() and o[0] % kbs == 0
        sources.append(int(p[0]) * ratio + int(o[0]) // kbs)
    assert len(set(sources)) == len(sources)
    batch_ids = (list(range(len(reqs))) if plan.prefill.query_indices is None else
                 sorted({int(np.searchsorted(cu, qi, side="right") - 1)
                         for qi in np.array(plan.prefill.query_indices).tolist()}))
    ptables = np.array(plan.prefill.block_tables)
    pseq = np.array(plan.prefill.seq_lens).tolist()
    for r, i in enumerate(batch_ids):
        minimum = min_prefill_tokens(nq, nkv, hd, context_len=contexts[i], key_quant_type="q8_0", value_bits=4)
        assert lengths[i] >= minimum, (i, lengths[i], minimum)
        assert pseq[r] == contexts[i]
        for j in range(-(-contexts[i] // kbs)):
            src = raw[i][j // ratio] * ratio + j % ratio
            assert sources[ptables[r][j]] == src, (i, j)
    if plan.fallback is not None:
        order = np.concatenate([np.array(plan.prefill.query_indices), np.array(plan.fallback.query_indices)])
        restored = order[np.array(plan.restore_indices)]
        assert (restored == np.arange(cu[-1])).all()
        fb = np.array(plan.fallback.query_indices).tolist()
        assert sorted(fb + np.array(plan.prefill.query_indices).tolist()) == list(range(cu[-1]))
