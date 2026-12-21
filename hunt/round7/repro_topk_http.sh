#!/bin/bash
# repro_topk_http.sh <port>: one request with a large top_k, then /health and a normal request.
P=$1; M=/tmp/r7/models/tiny_qwen3
curl -s -m 30 -o /dev/null -w "huge top_k request: HTTP %{http_code}\n" localhost:$P/v1/completions -H 'content-type: application/json' \
  -d "{\"model\":\"$M\",\"prompt\":\"Hello\",\"max_tokens\":4,\"temperature\":0.7,\"top_p\":0.95,\"top_k\":2147483648}"
sleep 2
curl -s -m 10 -o /dev/null -w "/health: HTTP %{http_code}\n" localhost:$P/health
curl -s -m 30 -o /dev/null -w "normal request: HTTP %{http_code}\n" localhost:$P/v1/completions -H 'content-type: application/json' \
  -d "{\"model\":\"$M\",\"prompt\":\"Hello\",\"max_tokens\":4}"
