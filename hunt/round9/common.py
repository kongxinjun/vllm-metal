"""Shared utilities for vllm-metal Round 9 bug-hunting harness."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import psutil

VENV_PYTHON = os.environ.get("VLLM_R9_PYTHON", "/tmp/r9/venv/bin/python")
DEFAULT_TOX_SRC = "/Users/zwx/.cache/hunt-models/Qwen2.5-0.5B-Instruct-AWQ"
QWEN35_4BIT = "/Users/zwx/.cache/hunt-models/Qwen3.5-0.8B-4bit"


def get_swap_used_gb() -> float:
    return psutil.swap_memory().used / (1024**3)


def check_swap_guard(baseline_gb: float, max_growth_gb: float = 1.5) -> None:
    cur = get_swap_used_gb()
    if cur - baseline_gb > max_growth_gb:
        raise RuntimeError(
            f"Swap guard triggered: baseline={baseline_gb:.2f}GB, current={cur:.2f}GB "
            f"(growth={cur - baseline_gb:.2f}GB > {max_growth_gb:.2f}GB)"
        )


def _copy_tokenizer(out_dir: Path, tokenizer_src: str = DEFAULT_TOX_SRC) -> Any:
    from transformers import AutoTokenizer

    tok_src_path = Path(tokenizer_src)
    if tok_src_path.is_dir():
        for fname in (
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
        ):
            src_f = tok_src_path / fname
            if src_f.exists():
                shutil.copy2(src_f, out_dir / fname)
        return AutoTokenizer.from_pretrained(out_dir, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(tokenizer_src, local_files_only=True)
    tok.save_pretrained(out_dir)
    return tok


def make_tiny_qwen3(
    out_dir: Path,
    *,
    vocab_size: int | None = None,
    num_hidden_layers: int = 2,
    hidden_size: int = 256,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 64,
    intermediate_size: int = 512,
    dtype: str = "bfloat16",
    tokenizer_src: str = DEFAULT_TOX_SRC,
    seed: int = 42,
) -> Path:
    """Create a tiny Qwen3 checkpoint using a cached real tokenizer."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    out_dir = Path(out_dir)
    if (out_dir / "config.json").exists() and (out_dir / "model.safetensors").exists():
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = _copy_tokenizer(out_dir, tokenizer_src)
    actual_vocab = vocab_size if vocab_size is not None else max(len(tok), tok.vocab_size)
    cfg = Qwen3Config(
        vocab_size=actual_vocab,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        torch_dtype=dtype,
    )
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(cfg)
    td = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    model = model.to(dtype=td)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_tiny_qwen3_moe(
    out_dir: Path,
    *,
    num_experts: int = 8,
    num_experts_per_tok: int = 2,
    hidden_size: int = 128,
    moe_intermediate_size: int = 64,
    intermediate_size: int = 256,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 32,
    dtype: str = "bfloat16",
    norm_topk_prob: bool = True,
    tokenizer_src: str = DEFAULT_TOX_SRC,
    seed: int = 123,
) -> Path:
    """Create a tiny unquantized Qwen3MoE checkpoint for MPS/MLX MoE tests."""
    import torch
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    out_dir = Path(out_dir)
    if (out_dir / "config.json").exists() and (out_dir / "model.safetensors").exists():
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = _copy_tokenizer(out_dir, tokenizer_src)
    actual_vocab = max(len(tok), tok.vocab_size)
    cfg = Qwen3MoeConfig(
        vocab_size=actual_vocab,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_intermediate_size=moe_intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        decoder_sparse_step=1,
        norm_topk_prob=norm_topk_prob,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        torch_dtype=dtype,
    )
    torch.manual_seed(seed)
    model = Qwen3MoeForCausalLM(cfg)
    td = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    model = model.to(dtype=td)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_tiny_lora(
    base_model_dir: Path,
    lora_dir: Path,
    *,
    rank: int = 8,
    seed: int = 7,
) -> Path:
    """Create a minimal PEFT LoRA adapter matching a tiny Qwen3 checkpoint."""
    import torch
    from safetensors.torch import save_file

    lora_dir = Path(lora_dir)
    if (lora_dir / "adapter_config.json").exists() and (
        lora_dir / "adapter_model.safetensors"
    ).exists():
        return lora_dir

    cfg = json.loads((Path(base_model_dir) / "config.json").read_text())
    hidden = cfg["hidden_size"]
    n_layers = cfg["num_hidden_layers"]
    n_heads = cfg["num_attention_heads"]
    head_dim = cfg.get("head_dim", hidden // n_heads)
    q_dim = n_heads * head_dim

    lora_dir.mkdir(parents=True, exist_ok=True)
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": rank,
        "lora_alpha": rank * 2,
        "lora_dropout": 0.0,
        "target_modules": ["q_proj", "o_proj"],
        "bias": "none",
        "base_model_name_or_path": str(base_model_dir),
    }
    (lora_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2))

    gen = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(n_layers):
        tensors[f"base_model.model.model.layers.{layer}.self_attn.q_proj.lora_A.weight"] = (
            torch.randn((rank, hidden), generator=gen, dtype=torch.bfloat16) * 0.02
        )
        tensors[f"base_model.model.model.layers.{layer}.self_attn.q_proj.lora_B.weight"] = (
            torch.randn((q_dim, rank), generator=gen, dtype=torch.bfloat16) * 0.02
        )
        tensors[f"base_model.model.model.layers.{layer}.self_attn.o_proj.lora_A.weight"] = (
            torch.randn((rank, q_dim), generator=gen, dtype=torch.bfloat16) * 0.02
        )
        tensors[f"base_model.model.model.layers.{layer}.self_attn.o_proj.lora_B.weight"] = (
            torch.randn((hidden, rank), generator=gen, dtype=torch.bfloat16) * 0.02
        )
    save_file(tensors, str(lora_dir / "adapter_model.safetensors"))
    return lora_dir


def run_isolated_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    """Run a child command in a new session so we can cleanly terminate its process group."""
    merged_env = os.environ.copy()
    merged_env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    merged_env.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    if env:
        merged_env.update(env)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=merged_env,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, 15)
            stdout, stderr = proc.communicate(timeout=5)
        except Exception:
            try:
                os.killpg(proc.pid, 9)
            except Exception:
                pass
            stdout, stderr = proc.communicate()
    elapsed = time.monotonic() - t0
    return {
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "elapsed_s": round(elapsed, 3),
        "stdout": stdout,
        "stderr": stderr,
    }


def write_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def cleanup_dir_quiet(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
