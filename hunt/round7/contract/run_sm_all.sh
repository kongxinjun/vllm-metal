source /tmp/r7/env035.sh; cd /tmp/r7
python hunt/contract/sampling_matrix.py /tmp/r7/models/tiny_qwen35 /tmp/r7/logs/sm_hybrid.jsonl --pairs 300 > /tmp/r7/logs/sm_hybrid.log 2>&1
python hunt/contract/sampling_matrix.py /tmp/r7/models/tiny_qwen3moe /tmp/r7/logs/sm_moe.jsonl --pairs 300 > /tmp/r7/logs/sm_moe.log 2>&1
HF_HUB_OFFLINE=1 python hunt/contract/sampling_matrix.py "/Users/zwx/.cache/huggingface/hub/models--bartowski--Qwen_Qwen3-0.6B-GGUF/snapshots/60b85c0e3d8fe0f6474f406922a26d12aca4550d/Qwen_Qwen3-0.6B-Q4_K_M.gguf" /tmp/r7/logs/sm_gguf.jsonl --pairs 300 --extra-engine-json '{"tokenizer": "Qwen/Qwen3-0.6B"}' > /tmp/r7/logs/sm_gguf.log 2>&1
echo ALL_DONE >> /tmp/r7/logs/sm_gguf.log
