"""Enumerate vLLM's accepted input surface: CLI/EngineArgs, SamplingParams, PoolingParams, HTTP request bodies."""
import dataclasses, importlib, inspect, json, pkgutil, sys
import vllm
from pydantic import BaseModel

out = {"vllm_version": vllm.__version__}

from vllm.engine.arg_utils import EngineArgs, AsyncEngineArgs
out["engine_args"] = sorted(f.name for f in dataclasses.fields(AsyncEngineArgs))

from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.entrypoints.common.cli_args import make_arg_parser
p = make_arg_parser(FlexibleArgumentParser())
cli = {}
for a in p._actions:
    if not a.option_strings or a.dest == "help":
        continue
    cli[a.dest] = {"flags": a.option_strings, "choices": list(a.choices) if a.choices else None,
                   "default": repr(a.default)[:80], "type": getattr(a.type, "__name__", repr(a.type))[:40]}
out["serve_cli"] = cli

from vllm import SamplingParams, PoolingParams
def struct_fields(cls):
    if hasattr(cls, "__struct_fields__"):
        return list(cls.__struct_fields__)
    return [f.name for f in dataclasses.fields(cls)]
out["sampling_params"] = struct_fields(SamplingParams)
out["pooling_params"] = struct_fields(PoolingParams)

reqs = {}
import vllm.entrypoints as ep
for m in pkgutil.walk_packages(ep.__path__, "vllm.entrypoints."):
    if not (m.name.endswith("protocol") or ".protocol" in m.name):
        continue
    try:
        mod = importlib.import_module(m.name)
    except Exception as e:
        print("skip", m.name, e, file=sys.stderr); continue
    for n, c in inspect.getmembers(mod, inspect.isclass):
        if issubclass(c, BaseModel) and n.endswith("Request") and c.__module__ == mod.__name__:
            reqs[f"{c.__module__}.{n}"] = sorted(c.model_fields)
out["http_requests"] = reqs
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("engine_args", len(out["engine_args"]), "serve_cli", len(cli), "sampling", len(out["sampling_params"]),
      "pooling", len(out["pooling_params"]), "request models", len(reqs), "request fields", sum(map(len, reqs.values())))
for k, v in reqs.items(): print(" ", k.split(".")[-1], len(v))
