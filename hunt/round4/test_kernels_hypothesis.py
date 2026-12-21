# SPDX-License-Identifier: Apache-2.0
"""Hypothesis front-end for the round-4 kernel fuzzers (shrinks failing cases).

  PYTHONPATH=<hypothesis dir>:. python -m pytest hunt/round4/test_kernels_hypothesis.py \
      -p no:cacheprovider -q --hypothesis-seed=0
Raise ``HUNT_EXAMPLES`` (default 60) for longer runs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paged_attn_fuzz  # noqa: E402
from vllm_metal.v1.sampling_batch import SamplingBatch  # noqa: E402

EXAMPLES = int(os.environ.get("HUNT_EXAMPLES", "60"))
SETTINGS = settings(max_examples=EXAMPLES, deadline=None, suppress_health_check=list(HealthCheck))


@st.composite
def attention_cases(draw):
    head = draw(st.sampled_from([64, 80, 96, 128, 256, 512]))
    kvh = draw(st.sampled_from([1, 2, 4, 8]))
    ratio = draw(st.sampled_from([1, 2, 4, 5, 6, 8]))
    block = draw(st.sampled_from([8, 16, 32]))
    dtype = draw(st.sampled_from(["bf16", "f16", "f32"]))
    spec = draw(st.booleans())
    decode = draw(st.lists(
        st.tuples(st.integers(2, 6) if spec else st.just(1), st.integers(1, 2500)), max_size=5))
    decode = [[q, max(q, kv)] for q, kv in decode]
    prefill = draw(st.lists(
        st.tuples(st.integers(1, 200), st.integers(0, 400)), max_size=3))
    prefill = [[q, q + c] for q, c in prefill]
    if not decode and not prefill:
        prefill = [[draw(st.integers(1, 64)), 64]]
    return {
        "head": head, "kv_heads": kvh, "q_heads": kvh * ratio, "block": block, "dtype": dtype,
        "decode": decode, "prefill": prefill,
        "window": draw(st.one_of(st.just(-1), st.integers(1, 600))),
        "softcap": draw(st.sampled_from([0.0, 0.0, 30.0])),
        "sink": draw(st.sampled_from([None, None, -1.0, 2.0])),
        "nax": draw(st.booleans()), "interleave": draw(st.booleans()),
        "seed": draw(st.integers(0, 2**30)),
    }


@SETTINGS
@given(case=attention_cases(), poison=st.sampled_from(["nan", "big"]))
def test_paged_attention_matches_oracle(case, poison):
    res = paged_attn_fuzz.run_case(case, poison)
    assert res["ok"], res


@SETTINGS
@given(
    logits=st.lists(st.floats(-20, 20, width=32), min_size=2, max_size=64),
    top_k=st.integers(0, 70),
    top_p=st.floats(0.05, 1.0),
    min_p=st.sampled_from([0.0, 0.0, 0.01, 0.2, 0.9]),
    temperature=st.sampled_from([0.0, 0.3, 1.0, 2.0]),
    seed=st.integers(0, 2**31),
)
def test_native_sampler_stays_in_candidate_set(logits, top_k, top_p, min_p, temperature, seed):
    """Every native draw must come from the vLLM-defined candidate set."""
    from vllm.sampling_params import SamplingParams

    from analytic_support import candidate_set

    sp = SamplingParams(temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p)
    x = mx.array([logits] * 256, dtype=mx.float32)
    toks = SamplingBatch._native_random_tokens(
        x, [sp] * 256, mx.random.key(seed))
    mx.eval(toks)
    allowed = candidate_set(np.array(logits, np.float64), sp)
    drawn = set(toks.tolist())
    assert drawn <= allowed, (sorted(drawn - allowed), sorted(allowed))
