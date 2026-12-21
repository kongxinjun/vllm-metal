"""Minimal reproducer for two XLM-RoBERTa / RoBERTa encoder pooling bugs on vllm-metal.

Bug A (transformers 5.x AttributeError):
  vllm_metal/v1/pooling/backends/encoder/models/xlm_roberta.py:43 accesses
  `hf_config.position_embedding_type` directly. In transformers 5.x (5.25.1),
  RobertaConfig / XLMRobertaConfig no longer define a default
  `position_embedding_type` attribute, so checkpoints omitting that field crash
  with AttributeError during EngineCore startup.

Bug B (*ForMaskedLM architecture routing miss):
  vllm_metal/v1/pooling/backends/encoder/models/xlm_roberta.py:21 only lists
  {"XLMRobertaModel", "RobertaModel"} in _ARCHITECTURES. Real HF checkpoints
  used with `--runner pooling` (e.g. FacebookAI/roberta-base,
  sentence-transformers/all-roberta-large-v1, FacebookAI/xlm-roberta-base) have
  architectures=["RobertaForMaskedLM"] / ["XLMRobertaForMaskedLM"]. vLLM accepts
  them for pooling and mlx_vlm's xlm_roberta.Model.sanitize already strips
  `roberta.` prefixes and `lm_head.*` weights, but supports_xlm_roberta_encoder()
  returns False and falls through to mlx_lm text generation -> ModuleNotFoundError.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import RobertaConfig, RobertaForMaskedLM, XLMRobertaConfig, XLMRobertaModel

from vllm_metal.v1.pooling.backends.encoder.models.xlm_roberta import (
    load_xlm_roberta_backend,
    supports_xlm_roberta_encoder,
)


def repro_missing_position_embedding_type() -> None:
    print("=== Repro A: missing position_embedding_type on transformers 5.x ===")
    with tempfile.TemporaryDirectory() as td:
        cfg = XLMRobertaConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            max_position_embeddings=32,
        )
        print("  hasattr(XLMRobertaConfig(), 'position_embedding_type'):", hasattr(cfg, "position_embedding_type"))
        model = XLMRobertaModel(cfg)
        model.save_pretrained(td, safe_serialization=True)
        mc = SimpleNamespace(
            model=td,
            served_model_name=td,
            hf_config=cfg,
            dtype=torch.float32,
            quantization=None,
            revision=None,
            runner_type="pooling",
            multimodal_config=None,
            pooler_config=SimpleNamespace(
                task="embed",
                seq_pooling_type="CLS",
                pooling_type="CLS",
                use_activation=True,
                enable_chunked_processing=False,
            ),
        )
        try:
            backend = load_xlm_roberta_backend(mc)
            print("  PASS: loaded", type(backend.pooling_backend).__name__)
        except Exception as e:
            print(f"  FAIL: {type(e).__name__}: {e}")


def repro_masked_lm_architecture() -> None:
    print("=== Repro B: RobertaForMaskedLM / XLMRobertaForMaskedLM under --runner pooling ===")
    with tempfile.TemporaryDirectory() as td:
        cfg = RobertaConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            max_position_embeddings=32,
            architectures=["RobertaForMaskedLM"],
        )
        model = RobertaForMaskedLM(cfg)
        model.save_pretrained(td, safe_serialization=True)
        mc = SimpleNamespace(
            model=td,
            served_model_name=td,
            hf_config=cfg,
            dtype=torch.float32,
            quantization=None,
            revision=None,
            runner_type="pooling",
            multimodal_config=None,
            pooler_config=SimpleNamespace(
                task="embed",
                seq_pooling_type="CLS",
                pooling_type="CLS",
                use_activation=True,
                enable_chunked_processing=False,
            ),
        )
        supported = supports_xlm_roberta_encoder(mc)
        print("  supports_xlm_roberta_encoder(RobertaForMaskedLM):", supported)
        if not supported:
            print("  FAIL: skipped encoder backend -> falls through to mlx_lm generation (ModuleNotFoundError)")
        else:
            backend = load_xlm_roberta_backend(mc)
            print("  PASS: loaded", type(backend.pooling_backend).__name__)


if __name__ == "__main__":
    repro_missing_position_embedding_type()
    repro_masked_lm_architecture()
