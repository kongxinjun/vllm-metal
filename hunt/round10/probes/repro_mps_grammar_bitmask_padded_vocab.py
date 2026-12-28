"""Standalone unit-level reproducer for #1726 MPS apply_grammar_bitmask padded-vocab crash.

Note on scope:
- Upstream Triton ``_apply_grammar_bitmask_kernel`` masks out-of-range bitmask loads
  (``mask=bitmask_offset < bitmask_stride``) to 0 -> forbids padded columns >= bitmask_stride * 32.
- Metal's ``vllm_metal.pytorch_backend.sampling.apply_grammar_bitmask`` instead allocates
  ``mask`` with width ``vocab_size = logits.shape[-1]`` and calls ``mask.index_copy_(0, rows, forbidden)``,
  crashing with RuntimeError when ``logits.shape[-1] > bitmask.shape[1] * 32``.
- On standard tp=1 models using ``LogitsProcessor._get_logits``, logits are sliced to
  ``org_vocab_size`` before reaching ``StructuredOutputsWorker``, so this is currently a
  unit/kernel-contract divergence (P2) unless a custom model returns padded logits.
"""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_METAL_BACKEND", "mps")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")


def main() -> None:
    from types import SimpleNamespace

    import numpy as np
    import torch
    from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker

    from vllm_metal.pytorch_backend.bindings import install, register_kernel_overrides

    register_kernel_overrides()
    install()
    device = torch.device("mps")
    vocab_size = 70
    padded_vocab = 128
    worker = StructuredOutputsWorker(vocab_size=vocab_size, mask_stride=1)
    batch = SimpleNamespace(
        req_ids=["r0"],
        cu_num_logits=torch.tensor([0, 1], dtype=torch.int32, device=device),
    )
    allowed = torch.zeros(1, vocab_size, dtype=torch.bool)
    allowed[0, 5] = True
    padded_bits = np.pad(allowed.numpy(), ((0, 0), (0, 96 - vocab_size)))
    bitmask = np.packbits(padded_bits, axis=1, bitorder="little").view(np.int32).copy()
    logits = torch.zeros(1, padded_vocab, device=device)
    worker.apply_grammar_bitmask(logits, batch, ["r0"], bitmask)
    torch.mps.synchronize()
    print("UNEXPECTED: succeeded")


if __name__ == "__main__":
    main()
