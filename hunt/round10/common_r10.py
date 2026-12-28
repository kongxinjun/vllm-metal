"""Shared utilities and expanded Tiny model factory for vllm-metal Round 10."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import psutil

VENV_PYTHON = os.environ.get("VLLM_R10_PYTHON", "/tmp/r10/venv/bin/python")
DEFAULT_TOK_SRC = "/Users/zwx/.cache/hunt-models/Qwen2.5-0.5B-Instruct-AWQ"
QWEN35_4BIT = "/Users/zwx/.cache/hunt-models/Qwen3.5-0.8B-4bit"
R10_TMP_ROOT = Path(os.environ.get("VLLM_R10_TMP", "/tmp/r10"))


def get_swap_used_gb() -> float:
    return psutil.swap_memory().used / (1024**3)


def check_swap_guard(baseline_gb: float, max_growth_gb: float = 1.5) -> None:
    cur = get_swap_used_gb()
    if cur - baseline_gb > max_growth_gb:
        raise RuntimeError(
            f"Swap guard triggered: baseline={baseline_gb:.2f}GB, current={cur:.2f}GB "
            f"(growth={cur - baseline_gb:.2f}GB > {max_growth_gb:.2f}GB)"
        )


def _copy_tokenizer(out_dir: Path, tokenizer_src: str = DEFAULT_TOK_SRC) -> Any:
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
    tokenizer_src: str = DEFAULT_TOK_SRC,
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


def make_tiny_padded_vocab_qwen3(
    out_dir: Path,
    *,
    pad_extra: int = 256,
    num_hidden_layers: int = 2,
    hidden_size: int = 256,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 64,
    intermediate_size: int = 512,
    dtype: str = "bfloat16",
    tokenizer_src: str = DEFAULT_TOK_SRC,
    seed: int = 43,
) -> Path:
    """Create a tiny Qwen3 whose config.vocab_size exceeds tokenizer vocab (padded lm_head)."""
    out_dir = Path(out_dir)
    if (out_dir / "config.json").exists() and (out_dir / "model.safetensors").exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = _copy_tokenizer(out_dir, tokenizer_src)
    tok_vocab = max(len(tok), tok.vocab_size)
    # Intentionally larger than tokenizer vocab and non-power-of-two aligned
    padded_vocab = tok_vocab + pad_extra
    return make_tiny_qwen3(
        out_dir,
        vocab_size=padded_vocab,
        num_hidden_layers=num_hidden_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        dtype=dtype,
        tokenizer_src=tokenizer_src,
        seed=seed,
    )


def make_tiny_longrope_phi3(
    out_dir: Path,
    *,
    original_max_position_embeddings: int = 512,
    max_position_embeddings: int = 2048,
    include_orig_in_rope_scaling: bool = True,
    short_mscale: float | None = None,
    long_mscale: float | None = 1.15,
    dtype: str = "bfloat16",
    tokenizer_src: str = DEFAULT_TOK_SRC,
    seed: int = 51,
) -> Path:
    """Create a tiny Phi-3 LongRoPE checkpoint for #1710 / #1705 testing."""
    import torch
    from transformers import Phi3Config, Phi3ForCausalLM

    out_dir = Path(out_dir)
    if (out_dir / "config.json").exists() and (out_dir / "model.safetensors").exists():
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = _copy_tokenizer(out_dir, tokenizer_src)
    vocab_size = max(len(tok), tok.vocab_size)
    head_dim = 64
    half_dim = head_dim // 2
    short_factor = [1.0 + 0.01 * i for i in range(half_dim)]
    long_factor = [2.0 + 0.1 * i for i in range(half_dim)]
    rope_scaling: dict[str, Any] = {
        "type": "longrope",
        "short_factor": short_factor,
        "long_factor": long_factor,
    }
    if include_orig_in_rope_scaling:
        rope_scaling["original_max_position_embeddings"] = original_max_position_embeddings
    if short_mscale is not None:
        rope_scaling["short_mscale"] = short_mscale
    if long_mscale is not None:
        rope_scaling["long_mscale"] = long_mscale

    cfg = Phi3Config(
        vocab_size=vocab_size,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=max_position_embeddings,
        original_max_position_embeddings=original_max_position_embeddings,
        rope_scaling=rope_scaling,
        tie_word_embeddings=True,
        torch_dtype=dtype,
    )
    torch.manual_seed(seed)
    model = Phi3ForCausalLM(cfg)
    td = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    model = model.to(dtype=td)
    model.save_pretrained(out_dir, safe_serialization=True)

    # Optionally strip original_max_position_embeddings from rope_parameters/rope_scaling
    # on disk to mirror real HF Phi-3 checkpoints that only store it at top-level.
    if not include_orig_in_rope_scaling:
        cfg_path = out_dir / "config.json"
        raw = json.loads(cfg_path.read_text())
        for key in ("rope_scaling", "rope_parameters"):
            if isinstance(raw.get(key), dict):
                raw[key].pop("original_max_position_embeddings", None)
        raw["original_max_position_embeddings"] = original_max_position_embeddings
        cfg_path.write_text(json.dumps(raw, indent=2))
    return out_dir


def make_tiny_quant_config_checkpoint(
    base_dir: Path,
    out_dir: Path,
    *,
    quantization_config: dict[str, Any],
) -> Path:
    """Clone a tiny Qwen3 checkpoint's weights/tokenizer with a custom quantization_config."""
    out_dir = Path(out_dir)
    if (out_dir / "config.json").exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in Path(base_dir).iterdir():
        if item.name == "config.json":
            continue
        dst = out_dir / item.name
        if not dst.exists():
            os.symlink(item.resolve(), dst)
    raw = json.loads((Path(base_dir) / "config.json").read_text())
    raw["quantization_config"] = quantization_config
    (out_dir / "config.json").write_text(json.dumps(raw, indent=2))
    return out_dir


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


def run_py_snippet(
    code: str,
    *,
    env: dict[str, str] | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    return run_isolated_subprocess([VENV_PYTHON, "-c", code], env=env, timeout=timeout)


def write_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def cleanup_dir_quiet(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
