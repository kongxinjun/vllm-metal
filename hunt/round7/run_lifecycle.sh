source /tmp/r7/env035.sh; cd /tmp/r7; rm -f /tmp/r7/logs/lifecycle.jsonl
export R7_LORA_DIR=/tmp/r7/models/tiny_qwen3_lora
run() { echo "### $1"; python hunt/e_lifecycle.py "$@" 2>&1 | grep -v objc | grep -E '^\{|Error|error|Traceback' | cut -c1-400; }
run abort_prefill --port 8375 -- --max-num-batched-tokens 64
run abort_spec --port 8376 -- --speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_max":3}'
run sleep_interleave --port 8377 -- --enable-sleep-mode
run lora_churn --port 8378 -- --enable-lora --max-lora-rank 8 --max-loras 2
run api_servers --port 8379 -- --api-server-count 2
run shutdown_inflight --port 8380
echo LIFECYCLE_DONE
