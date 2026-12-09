import os, sys, json
def main():
    from vllm import LLM, SamplingParams
    llm = LLM(model="/tmp/r7/models/tiny_qwen3", max_model_len=256, gpu_memory_utilization=0.1)
    for k in [151936, 151937, 2**31 - 1, 2**31, 2**32, 2**63 - 1, 2**63, 2**64]:
        for temp in (1.0,):
            try:
                o = llm.generate(["hi there"], SamplingParams(max_tokens=4, temperature=temp, top_k=k), use_tqdm=False)[0]
                r = "ok"
            except Exception as e:
                r = f"{type(e).__name__}: {str(e)[:120]}"
            try:
                llm.generate(["ping"], SamplingParams(max_tokens=2), use_tqdm=False); alive = True
            except Exception as e:
                alive = f"DEAD {type(e).__name__}"
            print("ROW", k, r, "alive=", alive, flush=True)
            if alive is not True:
                os._exit(0)
    os._exit(0)
if __name__ == "__main__":
    main()
