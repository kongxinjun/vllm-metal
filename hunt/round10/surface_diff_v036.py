"""Enumerate vLLM 0.36.0 surface and diff against v0.35.0 baseline."""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import pkgutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def enumerate_current_surface() -> dict[str, Any]:
    import vllm
    from pydantic import BaseModel
    from vllm import PoolingParams, SamplingParams
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, SpeculativeConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    out: dict[str, Any] = {"vllm_version": vllm.__version__}
    out["engine_args"] = sorted(f.name for f in dataclasses.fields(AsyncEngineArgs))
    out["model_config"] = sorted(f.name for f in dataclasses.fields(ModelConfig))
    out["cache_config"] = sorted(f.name for f in dataclasses.fields(CacheConfig))
    out["scheduler_config"] = sorted(f.name for f in dataclasses.fields(SchedulerConfig))
    out["speculative_config"] = sorted(f.name for f in dataclasses.fields(SpeculativeConfig))

    p = make_arg_parser(FlexibleArgumentParser())
    cli: dict[str, Any] = {}
    for a in p._actions:
        if not a.option_strings or a.dest == "help":
            continue
        cli[a.dest] = {
            "flags": a.option_strings,
            "choices": list(a.choices) if a.choices else None,
            "default": repr(a.default)[:80],
            "type": getattr(a.type, "__name__", repr(a.type))[:40],
        }
    out["serve_cli"] = cli

    def struct_fields(cls: Any) -> list[str]:
        if hasattr(cls, "__struct_fields__"):
            return sorted(cls.__struct_fields__)
        return sorted(f.name for f in dataclasses.fields(cls))

    out["sampling_params"] = struct_fields(SamplingParams)
    out["pooling_params"] = struct_fields(PoolingParams)

    reqs: dict[str, list[str]] = {}
    import vllm.entrypoints as ep

    for m in pkgutil.walk_packages(ep.__path__, "vllm.entrypoints."):
        if not (m.name.endswith("protocol") or ".protocol" in m.name):
            continue
        try:
            mod = importlib.import_module(m.name)
        except Exception:
            continue
        for n, c in inspect.getmembers(mod, inspect.isclass):
            if issubclass(c, BaseModel) and n.endswith("Request") and c.__module__ == mod.__name__:
                reqs[f"{c.__module__}.{n}"] = sorted(c.model_fields)
    out["http_requests"] = reqs

    # Inspect MRv2 Triton kernels under vllm.v1.worker.gpu
    triton_kernels: list[str] = []
    try:
        import vllm.v1.worker.gpu as gpu_pkg

        for m in pkgutil.walk_packages(gpu_pkg.__path__, "vllm.v1.worker.gpu."):
            try:
                mod = importlib.import_module(m.name)
            except Exception:
                continue
            for name, obj in inspect.getmembers(mod):
                if name.endswith("_kernel") and getattr(obj, "__module__", "") == m.name:
                    triton_kernels.append(f"{m.name}.{name}")
    except Exception as exc:
        out["triton_kernel_scan_error"] = repr(exc)
    out["mrv2_triton_kernels"] = sorted(set(triton_kernels))
    return out


def load_v035_baseline() -> dict[str, Any] | None:
    try:
        raw = subprocess.check_output(
            ["git", "show", "fork/hunt/round8:hunt/round7/contract/surface_v035.json"],
            stderr=subprocess.DEVNULL,
        ).decode()
        return json.loads(raw)
    except Exception:
        return None


def diff_surfaces(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    diff: dict[str, Any] = {
        "old_version": old.get("vllm_version"),
        "new_version": new.get("vllm_version"),
    }
    for key in ("engine_args", "sampling_params", "pooling_params"):
        old_set = set(old.get(key, []))
        new_set = set(new.get(key, []))
        diff[key] = {
            "added": sorted(new_set - old_set),
            "removed": sorted(old_set - new_set),
        }
    old_cli = set(old.get("serve_cli", {}).keys())
    new_cli = set(new.get("serve_cli", {}).keys())
    diff["serve_cli"] = {
        "added": sorted(new_cli - old_cli),
        "removed": sorted(old_cli - new_cli),
    }
    old_reqs = old.get("http_requests", {})
    new_reqs = new.get("http_requests", {})
    req_added_fields: dict[str, list[str]] = {}
    for cls_name, fields in new_reqs.items():
        added = sorted(set(fields) - set(old_reqs.get(cls_name, [])))
        if added:
            req_added_fields[cls_name] = added
    diff["http_request_added_fields"] = req_added_fields
    return diff


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/r10/surface")
    out_dir.mkdir(parents=True, exist_ok=True)
    cur = enumerate_current_surface()
    (out_dir / "surface_v036.json").write_text(json.dumps(cur, indent=2))
    old = load_v035_baseline()
    if old is not None:
        d = diff_surfaces(old, cur)
        (out_dir / "surface_diff_035_to_036.json").write_text(json.dumps(d, indent=2))
        print(json.dumps(d, indent=2))
    else:
        print("Enumerated v0.36 surface (no v0.35 baseline found in git).")


if __name__ == "__main__":
    main()
