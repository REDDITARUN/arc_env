# ARC Collective: Multi-Agent Collaborative ARC-AGI Solver

> OpenEnv RL environment where 3 specialist LLM agents collaborate to solve ARC-AGI abstract reasoning puzzles.

**Problem Statement 1: Multi-Agent Interactions** | **Fleet AI Sub-Theme: Scalable Oversight**

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│              ARC Collective Environment                  │
│         (OpenEnv 0.2.1 on HF Spaces)                   │
│                                                         │
│  Phases: perceive → discuss → plan → execute → verify   │
│  Tools:  describe_grid, propose_rule, vote, challenge,  │
│          code, test_on_train, submit, ask, request_code  │
│  Rewards: 9 signals (task, partial, code, collab, etc.) │
└─────────────────────────────────────────────────────────┘
         ▲               ▲               ▲
    ┌────┴────┐    ┌────┴────┐    ┌────┴────┐
    │ VIS     │    │ RSN     │    │ COD     │
    │ Qwen3   │    │ Phi-4   │    │ GLM-4.7 │
    │ VL-4B   │    │ mini    │    │ Flash   │
    └─────────┘    └─────────┘    └─────────┘
     Vision         Reasoning       Coding
```

## Models (All Unsloth GGUFs via llama-server)

| Agent | Model | Role | VRAM |
|-------|-------|------|------|
| **VIS** | `unsloth/Qwen3-VL-4B-Thinking-GGUF:Q4_K_M` | Visual pattern recognition | ~4GB |
| **RSN** | `unsloth/Phi-4-mini-reasoning-GGUF:Q4_K_M` | Logical deduction & rule formulation | ~4GB |
| **COD** | `unsloth/GLM-4.7-Flash-GGUF:UD-Q4_K_XL` | Python implementation & testing | ~18GB |

Total: ~26GB on H100 80GB (leaves 54GB for KV cache).

## Collaboration Flow (arc-judge inspired)

1. **Perceive** — All 3 agents form **independent opinions in parallel** (Round 1). Training examples only, test hidden.
2. **Discuss** — Sequential rounds. Test input revealed. Agents propose rules, vote, challenge. 2/3 consensus advances.
3. **Plan** — Agreed rule passed forward. Coder gets implementation instructions.
4. **Execute** — Coder writes Python, runs `test_on_train` against ALL training examples.
5. **Verify** — Team reviews output. Submit if correct (3 attempts max).

## Reward Structure (9 signals)

| Signal | Value | When |
|--------|-------|------|
| `task_correct` | +10.0 | Exact grid match |
| `partial_match` | 0-8.0 | Cell accuracy on wrong submit |
| `dimensions_correct` | +1.0 | Grid dims match |
| `code_executes` | +0.5 | No runtime error |
| `valid_grid_produced` | +0.5 | Code outputs a grid |
| `collaboration_bonus` | 0.1-0.6 | Cross-agent references, consensus |
| `efficiency_bonus` | 0-2.0 | Fewer steps = higher |
| `wrong_submission` | -2.0 | Each wrong submit |
| `redundant` | -0.3 | Repeated content |

## Quick Start

### 1. Setup

```bash
# Clone with ARC-AGI data
git clone --recursive https://github.com/REDDITARUN/arc_env.git
cd arc_env

# Run setup (installs deps, builds llama.cpp, downloads models)
chmod +x setup.sh
./setup.sh
```

### 2. Start Model Servers

```bash
./start_models.sh
# Starts 3 llama-servers on ports 8001, 8002, 8003
```

### 3. Run Web UI

```bash
python -m arc_collab_env.web.app
# Open http://localhost:7860
```

### 4. Run Without Models (Local Demo)

```bash
python -m arc_collab_env.demo.interactive_local --task_id 007bbfb7
```

## Project Structure

```
arc_collab_env/
├── models.py                    # Action, Observation, State types
├── client.py                    # OpenEnv WebSocket/HTTP client
├── openenv.yaml                 # OpenEnv manifest
├── pyproject.toml               # Dependencies
├── server/
│   ├── arc_collab_environment.py  # Main env (phases, tools, rewards)
│   ├── app.py                     # OpenEnv FastAPI server
│   ├── task_loader.py             # ARC-AGI 1 loader (decoded + encoded)
│   ├── grid_utils.py              # Grid parse/render/compare
│   ├── code_executor.py           # Sandboxed Python execution
│   ├── rewards.py                 # 9-signal reward computer
│   ├── prompts.py                 # Agent system prompts + collaboration protocol
│   └── Dockerfile                 # For HF Spaces deployment
├── web/
│   └── app.py                     # Gradio web UI (streaming, neon theme)
├── training/
│   ├── reward_funcs.py            # TRL-compatible reward functions
│   └── train_grpo_colab.py        # GRPO/GSPO training with Unsloth
└── demo/
    ├── run_demo.py                # 3 real models collaborating
    └── interactive_local.py       # Scripted demo (no models needed)
```

## Training (GRPO with Unsloth + TRL)

```bash
# Start env server
uvicorn arc_collab_env.server.app:app --port 8000

# Run training
python -m arc_collab_env.training.train_grpo_colab
```

## Deploy to HuggingFace Spaces

```bash
pip install openenv-core
openenv push --repo-id YOUR_USERNAME/arc-collab-env
```

## Built With

- [OpenEnv](https://github.com/meta-pytorch/OpenEnv) v0.2.1
- [Unsloth](https://unsloth.ai) Dynamic GGUFs
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for inference
- [Gradio](https://gradio.app) for web UI
- [TRL](https://github.com/huggingface/trl) + Unsloth for GRPO training
