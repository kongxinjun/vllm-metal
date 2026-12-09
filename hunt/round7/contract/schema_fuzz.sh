#!/bin/bash
# schema_fuzz.sh <port> <model-name-in-api> <outdir> [path-regex...]
# Runs schemathesis per path group against a running vllm serve; after each group checks /health and a canary.
PORT=$1; MODEL=$2; OUT=$3; shift 3
mkdir -p $OUT
PY=/Users/zwx/LearnSpace/vllm-metal/.venv-vllm-metal/bin/python
canary() { curl -s -m 60 localhost:$PORT/v1/completions -H 'content-type: application/json' \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"def fibonacci(n):\",\"max_tokens\":12,\"temperature\":0}" | $PY -c "import json,sys;print(json.load(sys.stdin)['choices'][0]['text'])" 2>&1 | tail -1; }
BASE=$(canary); echo "baseline canary: $BASE"
for rx in "$@"; do
  tag=$(echo "$rx" | tr -c 'a-zA-Z0-9' '_')
  PYTHONPATH=/tmp/r7/extra/common $PY -m schemathesis.cli run "http://127.0.0.1:$PORT/openapi.json" \
    --include-path-regex "$rx" --include-method POST --checks not_a_server_error \
    --max-examples ${MAXEX:-60} --request-timeout 60 --workers 1 --phases examples,coverage,fuzzing \
    --suppress-health-check all --no-color > $OUT/st_$tag.log 2>&1
  rc=$?
  H=$(curl -s -o /dev/null -w "%{http_code}" -m 5 localhost:$PORT/health); C=$(canary)
  same=$([ "$C" == "$BASE" ] && echo same || echo DIFF)
  echo "$rx rc=$rc health=$H canary=$same $(grep -E -o '[0-9]+ (passed|failed|errored)' $OUT/st_$tag.log | tr '\n' ' ')"
done
