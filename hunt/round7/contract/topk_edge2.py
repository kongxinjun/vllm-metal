import os, sys
def main():
    from vllm import LLM, SamplingParams
    llm = LLM(model="/tmp/r7/models/tiny_qwen3", max_model_len=256, gpu_memory_utilization=0.1)
    cases = [dict(temperature=0.6, top_p=0.95, top_k=2**63 - 1), dict(temperature=0.6, top_p=0.95, top_k=2**31),
             dict(temperature=0.6, top_p=0.95, top_k=2**63), dict(temperature=1.0, top_p=0.95, top_k=2**31)]
    for kw in cases:
        try:
            llm.generate(["hi there"], SamplingParams(max_tokens=4, **kw), use_tqdm=False); r = "ok"
        except Exception as e:
            r = f"{type(e).__name__}: {str(e)[:150]}"
        print("ROW", kw, r, flush=True)
        try:
            llm.generate(["ping"], SamplingParams(max_tokens=2), use_tqdm=False)
        except Exception as e:
            print("ROW DEAD after", kw, type(e).__name__, flush=True); os._exit(0)
    os._exit(0)
if __name__ == "__main__":
    main()
