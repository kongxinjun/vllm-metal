import json, os, sys
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
def find(obj, depth=0, seen=None):
    seen = seen or set()
    if id(obj) in seen or depth > 6: return None
    seen.add(id(obj))
    if type(obj).__name__ == "PagedStateCache": return obj
    for k, v in list(getattr(obj, "__dict__", {}).items()):
        if k.startswith("__"): continue
        r = find(v, depth + 1, seen)
        if r is not None: return r
    return None
def main():
    from vllm import LLM
    kw = json.loads(sys.argv[1])
    llm = LLM(model="/tmp/r7/models/tiny_qwen35", max_model_len=256, gpu_memory_utilization=0.1, **kw)
    sc = find(llm.llm_engine)
    print("RESULT", kw, "conv", sc.conv_states[0].dtype if sc else None, "recurrent", sc.recurrent_states[0].dtype if sc and sc.recurrent_states else None, flush=True)
if __name__ == "__main__":
    main()
