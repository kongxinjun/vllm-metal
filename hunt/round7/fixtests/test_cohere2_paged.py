# SPDX-License-Identifier: Apache-2.0
"""Paged-attention regressions for Cohere2."""

import mlx.core as mx
import pytest
from mlx_lm.models import cohere2
from mlx_lm.models.base import create_causal_mask

from tests.stub_runner import make_kv_cache
from vllm_metal.attention.attention_contracts import attention_contract_for
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.sdpa import sdpa_forward

_WINDOW = 4
_SEQ_LEN = 9
_ARGS = cohere2.ModelArgs(
    model_type="cohere2",
    hidden_size=256,
    head_dim=64,
    num_hidden_layers=2,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=32,
    sliding_window=_WINDOW,
    sliding_window_pattern=2,
)


@pytest.mark.parametrize(
    ("layer_idx", "window"),
    [(0, _WINDOW), (1, -1)],
    ids=["sliding_rope", "full_nope"],
)
def test_paged_attention_matches_mlx_lm(layer_idx: int, window: int) -> None:
    """Cohere2 rotates Q/K only on sliding-window layers; its global layers
    keep a ``rope`` module but are position-free."""
    mx.random.seed(0)
    attention = cohere2.Attention(_ARGS, layer_idx)
    x = mx.random.normal((1, _SEQ_LEN, _ARGS.hidden_size))
    cache = make_kv_cache(
        num_layers=1,
        num_kv_heads=_ARGS.num_key_value_heads,
        head_dim=_ARGS.head_dim,
        num_blocks=1,
        block_size=16,
        dtype=mx.float32,
        sliding_window_per_layer=[window],
    )
    ctx = PagedAttentionContext(
        slot_mapping=list(range(_SEQ_LEN)),
        block_tables=[[0]],
        context_lens=[_SEQ_LEN],
        offsets=[],
        cu_seqlens=[0, _SEQ_LEN],
    )

    actual, _ = sdpa_forward(
        attention,
        x,
        ctx,
        cache,
        layer_idx=0,
        attention_contract=attention_contract_for(attention),
    )
    mask = create_causal_mask(_SEQ_LEN, window_size=window if window > 0 else None)
    expected = attention(x, mask=mask)
    mx.eval(actual, expected)

    assert mx.allclose(actual, expected, atol=2e-5, rtol=2e-5).item()
