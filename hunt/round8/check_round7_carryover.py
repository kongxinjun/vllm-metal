"""Module 6: Quick carryover status check from Round 7 (--hf-overrides & afmoe)."""

from __future__ import annotations

import inspect
from pathlib import Path


def main() -> None:
    # 1. Check whether MLX text loading in model_lifecycle.py still ignores hf_overrides
    from vllm_metal.v1 import model_lifecycle

    src = inspect.getsource(model_lifecycle)
    has_hf_overrides = "hf_overrides" in src
    print(f"[carryover] model_lifecycle mentions hf_overrides: {has_hf_overrides}")
    for i, line in enumerate(Path(model_lifecycle.__file__).read_text().splitlines(), 1):
        if "mlx_lm_load_model(" in line:
            print(f"[carryover] model_lifecycle.py:{i}: {line.strip()}")

    # 2. Check whether attention_contracts.py handles afmoe
    from vllm_metal.attention import attention_contracts

    ac_src = Path(attention_contracts.__file__).read_text()
    print(f"[carryover] attention_contracts mentions afmoe: {'afmoe' in ac_src}")


if __name__ == "__main__":
    main()
