#!/bin/bash
set -e
echo "=== ARC Collective Setup ==="

# 1. Install Python deps
echo "[1/5] Installing Python dependencies..."
pip install -e . 2>/dev/null || pip install openenv-core[core]>=0.2.1 fastapi pydantic uvicorn numpy matplotlib gradio openai

# 2. Clone ARC-AGI data if not present
if [ ! -d "ARC-AGI" ]; then
    echo "[2/5] Cloning ARC-AGI dataset..."
    git clone --depth 1 https://github.com/fchollet/ARC-AGI.git
else
    echo "[2/5] ARC-AGI data already present."
fi

# 3. Build llama.cpp with CUDA
if [ ! -f "llama.cpp/llama-server" ]; then
    echo "[3/5] Building llama.cpp with CUDA..."
    if [ ! -d "llama.cpp" ]; then
        git clone --depth 1 https://github.com/ggml-org/llama.cpp
    fi
    apt-get update -qq && apt-get install -y -qq build-essential cmake curl libcurl4-openssl-dev > /dev/null 2>&1
    cmake llama.cpp -B llama.cpp/build -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON -DLLAMA_CURL=ON 2>&1 | tail -2
    cmake --build llama.cpp/build --config Release -j$(nproc) --target llama-server llama-cli 2>&1 | tail -3
    cp llama.cpp/build/bin/llama-* llama.cpp/ 2>/dev/null
    echo "llama.cpp built successfully."
else
    echo "[3/5] llama.cpp already built."
fi

# 4. Download Unsloth GGUF models
echo "[4/5] Downloading Unsloth GGUF models..."
pip install -q huggingface_hub hf_transfer 2>/dev/null
python -c "
import os
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
from huggingface_hub import snapshot_download

models = [
    ('unsloth/Qwen3-VL-4B-Thinking-GGUF', 'models/qwen3-vl-4b-thinking', ['*Q4_K_M*', '*mmproj*']),
    ('unsloth/Phi-4-mini-reasoning-GGUF', 'models/phi4-mini-reasoning', ['*Q4_K_M*']),
    ('unsloth/GLM-4.7-Flash-GGUF', 'models/glm-4.7-flash', ['*UD-Q4_K_XL*']),
]
for repo, local, patterns in models:
    if not os.path.exists(local):
        print(f'Downloading {repo}...')
        snapshot_download(repo_id=repo, local_dir=local, allow_patterns=patterns)
    else:
        print(f'{local} already exists.')
print('All models downloaded.')
"

echo "[5/5] Setup complete!"
echo ""
echo "Next steps:"
echo "  ./start_models.sh          # Start 3 llama-servers"
echo "  python -m arc_collab_env.web.app  # Launch web UI on :7860"
