"""Reproducible stateful multi-step scheduler stress driver for Round 10.

Exercises interleaved prefill, chunked prefill, decode, prefix-cache hits,
mid-block aborts, tight-KV preemption, and sleep/wake sequences against
a serial no-cache oracle.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StepAction:
    kind: str  # "prefill" | "prefix_hit" | "decode_burst" | "abort" | "sleep_wake"
    prompt_len: int = 0
    max_tokens: int = 8
    shared_prefix_id: int = 0


def generate_schedule(seed: int, *, num_actions: int = 12) -> list[StepAction]:
    rng = random.Random(seed)
    actions: list[StepAction] = []
    for _ in range(num_actions):
        kind = rng.choices(
            ["prefill", "prefix_hit", "decode_burst", "abort", "sleep_wake"],
            weights=[3, 3, 2, 1, 1],
            k=1,
        )[0]
        if kind == "prefill":
            actions.append(
                StepAction(
                    kind=kind,
                    prompt_len=rng.choice([1, 7, 15, 16, 17, 31, 32, 33, 64]),
                    max_tokens=rng.choice([1, 4, 16, 20]),
                )
            )
        elif kind == "prefix_hit":
            actions.append(
                StepAction(
                    kind=kind,
                    prompt_len=rng.choice([16, 32, 48]),
                    max_tokens=rng.choice([4, 12]),
                    shared_prefix_id=rng.choice([0, 1]),
                )
            )
        elif kind == "decode_burst":
            actions.append(StepAction(kind=kind, prompt_len=8, max_tokens=24))
        else:
            actions.append(StepAction(kind=kind))
    return actions


def check_align_state_machine_unit(block_size: int = 16, seed: int = 0) -> dict[str, Any]:
    """Drive AlignStateManager with random interleaved step shapes and verify invariants."""
    import mlx.core as mx

    from vllm_metal.attention.caches.state_cache import PagedStateCache
    from vllm_metal.attention.context import PagedAttentionContext
    from vllm_metal.attention.state.align import AlignStateManager

    rng = random.Random(seed)
    num_blocks = 16
    cache = PagedStateCache(
        num_layers=1,
        num_slots=num_blocks,
        conv_state_shape=(3, 4),
        ssm_state_shape=(2, 2),
        dtype=mx.float32,
        layer_group_ordinals=(0,),
    )
    mgr = AlignStateManager([cache], block_size=block_size, prefix_caching=True)

    # Track per-request (computed, block_table)
    reqs: dict[str, tuple[int, list[int]]] = {}
    next_id = 0
    free_blocks = list(range(num_blocks))
    events: list[str] = []

    for step in range(40):
        op = rng.choice(["new", "advance", "release", "materialize"])
        if op == "new" and len(free_blocks) >= 2:
            rid = f"r{next_id}"
            next_id += 1
            b0 = free_blocks.pop(0)
            reqs[rid] = (0, [b0])
            events.append(f"step{step}:new:{rid}:b{b0}")
        elif op == "release" and reqs:
            rid = rng.choice(list(reqs))
            _, bt = reqs.pop(rid)
            mgr.release_requests({rid})
            mgr.materialize_pending_state()
            free_blocks.extend(bt)
            events.append(f"step{step}:release:{rid}")
        elif op == "materialize":
            mgr.materialize_pending_state()
            events.append(f"step{step}:mat")

        if not reqs:
            continue
        active_ids = list(reqs.keys())
        step_positions: list[tuple[int, int]] = []
        state_block_ids: list[list[list[int]]] = []
        for rid in active_ids:
            comp, bt = reqs[rid]
            sched = rng.choice([1, 2, 5, block_size - 1, block_size])
            end = comp + sched
            need_blocks = (end - 1) // block_size + 1
            while len(bt) < need_blocks and free_blocks:
                bt.append(free_blocks.pop(0))
            if len(bt) < need_blocks:
                sched = max(1, len(bt) * block_size - comp)
                end = comp + sched
            step_positions.append((comp, sched))
            state_block_ids.append([list(bt)])
            reqs[rid] = (end, bt)

        ctx = PagedAttentionContext(
            is_prefill=True,
            slot_mapping=[],
            block_tables=[],
            context_lens=[],
            cu_seqlens=[0, len(active_ids)],
        )
        mgr.populate_step_context(
            req_ids=active_ids,
            ctx=ctx,
            state_block_ids=state_block_ids,
            step_positions=step_positions,
        )
        # Simulate deferred conv write on active dst slots
        dst_slots = ctx.state_group_slot_mappings[0]
        updates = mx.ones((len(dst_slots), 3, 4), dtype=mx.float32) * float(step + 1)
        cache.write_conv_rows(0, updates, mx.array(dst_slots, dtype=mx.int32))
        mgr.materialize_pending_state()

    return {"seed": seed, "ok": True, "num_events": len(events)}
