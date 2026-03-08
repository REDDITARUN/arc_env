#!/bin/bash
echo "=== Starting 3 Unsloth GGUF models via llama-server ==="

LLAMA=./llama.cpp/llama-server

# Phi-4-mini-reasoning (Reasoner) — port 8002
echo "[1/3] Starting Phi-4-mini-reasoning on :8002..."
$LLAMA \
    --model models/phi4-mini-reasoning/Phi-4-mini-reasoning-Q4_K_M.gguf \
    --alias phi4-mini-reasoning \
    -ngl 99 --ctx-size 16384 \
    --port 8002 -fa on \
    2>&1 &

sleep 3

# GLM-4.7-Flash (Coder) — port 8003
echo "[2/3] Starting GLM-4.7-Flash on :8003..."
$LLAMA \
    --model models/glm-4.7-flash/GLM-4.7-Flash-UD-Q4_K_XL.gguf \
    --alias glm-4.7-flash \
    -ngl 99 --ctx-size 16384 \
    --port 8003 -fa on \
    2>&1 &

sleep 3

# Qwen3-VL-4B-Thinking (Vision) — port 8001
echo "[3/3] Starting Qwen3-VL-4B-Thinking on :8001..."
$LLAMA \
    --model models/qwen3-vl-4b-thinking/Qwen3-VL-4B-Thinking-Q4_K_M.gguf \
    --mmproj models/qwen3-vl-4b-thinking/mmproj-F16.gguf \
    --alias qwen3-vl-4b-thinking \
    -ngl 99 --ctx-size 8192 \
    --port 8001 -fa on \
    2>&1 &

echo ""
echo "Waiting for models to load..."
sleep 20

echo "Checking model health..."
for port in 8001 8002 8003; do
    python -c "
import urllib.request, json
try:
    r = urllib.request.urlopen(f'http://localhost:$port/v1/models')
    d = json.loads(r.read())
    print(f'  Port $port: OK - {d[\"data\"][0][\"id\"]}')
except:
    print(f'  Port $port: NOT READY (may still be loading)')
" 2>/dev/null
done

echo ""
echo "Models running. Start the UI with:"
echo "  python -m arc_collab_env.web.app"
