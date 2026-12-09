# SPDX-License-Identifier: Apache-2.0
"""Paged-attention regressions for AFMoE (Arcee Trinity)."""

import mlx.core as mx
import pytest
from mlx_lm.models import afmoe
from mlx_lm.models.base import create_causal_mask

from tests.stub_runner import make_kv_cache
from vllm_metal.attention.attention_contracts import attention_contract_for
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.sdpa import sdpa_forward

_WINDOW = 4
_SEQ_LEN = 9
_ARGS = afmoe.ModelArgs(
    model_type="afmoe",
    vocab_size=32,
    hidden_size=256,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    layer_types=["sliding_attention", "full_attention"],
    sliding_window=_WINDOW,
    max_position_embeddings=128,
    rope_theta=10000.0,
)


@pytest.mark.parametrize(
    ("local", "window"),
    [(True, _WINDOW), (False, -1)],
    ids=["sliding_rope", "full_nope"],
)
def test_paged_attention_matches_mlx_lm(local: bool, window: int) -> None:
    """AFMoE's global layers have ``rope=None`` and every layer gates its
    output with ``sigmoid(gate_proj(x))``."""
    mx.random.seed(0)
    attention = afmoe.Attention(_ARGS, is_local_attention=local)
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
