import sys, os, json
def main():
    from vllm import LLM, SamplingParams
    kw = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    try:
        llm = LLM(model=sys.argv[1], max_model_len=512, gpu_memory_utilization=0.1, **kw)
        o = llm.generate(["Hello, my name is"], SamplingParams(max_tokens=6, temperature=0), use_tqdm=False)[0]
        print("RESULT ok", repr(o.outputs[0].text), flush=True)
    except Exception as e:
        print("RESULT err", type(e).__name__, str(e)[:400], flush=True)
    os._exit(0)
if __name__ == "__main__":
    main()
