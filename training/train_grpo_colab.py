"""
ARC Collective — GRPO Training Script with Unsloth + TRL
=========================================================

Minimal training script showing reward improvement when training
a model to be a better collaborator in the multi-agent ARC environment.

For Colab: use Qwen3-1.7B with LoRA (fits in free T4).
For H100: can use Phi-4-mini-reasoning (3.8B) or larger.

Requirements:
    pip install unsloth trl openenv-core datasets

Run:
    python train_grpo_colab.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict

# ── Config ────────────────────────────────────────────────────────────────
MODEL_NAME = os.environ.get("TRAIN_MODEL", "unsloth/Qwen3-1.7B")
ARC_ENV_URL = os.environ.get("ARC_ENV_URL", "http://localhost:8000")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "arc-collab-grpo")
NUM_EPISODES = int(os.environ.get("NUM_EPISODES", "200"))
MAX_TURNS = int(os.environ.get("MAX_TURNS", "12"))


# ── System prompt for the trainable agent ─────────────────────────────────
SYSTEM_PROMPT = """You are an AI agent participating in a collaborative team solving ARC-AGI puzzles.
You work with a Visual Analyst and a Code Engineer. Your role is to:
1. Analyze the patterns described by the Visual Analyst
2. Formulate precise transformation rules
3. Guide the Code Engineer to implement the correct solution
4. Review results and suggest corrections

When you see training examples (input → output grids), reason step by step about:
- What objects/patterns exist in the input
- How they change in the output
- What the general rule is

Be concise, precise, and collaborative. Build on your teammates' observations."""


def build_user_prompt(conversation: list[dict], phase: str) -> str:
    """Build a prompt from conversation history for the trainable agent."""
    lines = []
    for msg in conversation[-15:]:
        agent = msg.get("agent", "env")
        content = msg["content"]
        lines.append(f"[{agent.upper()}]: {content}")

    history = "\n".join(lines)

    phase_instr = {
        "perceive": "Describe the key patterns you notice in the training examples.",
        "discuss": "Based on observations so far, propose the transformation rule.",
        "plan": "Create a step-by-step plan to implement the transformation.",
        "execute": "Guide the coder or review the code output.",
        "verify": "Review the result. Say SUBMIT if correct, or explain what's wrong.",
    }.get(phase, "Continue the collaboration.")

    return (
        f"Current phase: {phase.upper()}\n"
        f"Conversation:\n{history}\n\n"
        f"Your task: {phase_instr}\n"
        "Respond concisely."
    )


def rollout_once(trainer, env, tokenizer, task_prompt, max_turns=MAX_TURNS):
    """Run one episode of multi-agent collaboration.

    The trainable model plays the 'reasoner' role.
    Vision and coder agents are simulated with simple heuristics
    (in production these would be real models).
    """
    from arc_collab_env.models import ArcCollabAction
    from trl.experimental.openenv import generate_rollout_completions

    result = env.reset()
    obs = result.observation

    prompt_ids_all = []
    completion_ids_all = []
    logprobs_all = []

    task_correct = 0.0
    partial_match = 0.0
    code_quality = 0.0
    collab_score = 0.0

    for turn in range(max_turns):
        if result.done:
            break

        phase = obs.phase
        active = obs.active_agent

        if active == "reasoner":
            # The trainable model generates a response
            user_prompt = build_user_prompt(obs.conversation, phase)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            prompt_text = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )

            rollout = generate_rollout_completions(trainer, [prompt_text])[0]
            prompt_ids_all.extend(rollout["prompt_ids"])
            completion_ids_all.extend(rollout["completion_ids"])
            logprobs_all.extend(rollout["logprobs"])

            text = rollout.get("text") or tokenizer.decode(
                rollout["completion_ids"], skip_special_tokens=True
            )

            if "SUBMIT" in text.upper() and phase == "verify":
                action_type = "submit"
            else:
                action_type = "discuss"

            action = ArcCollabAction(
                agent_id="reasoner",
                action_type=action_type,
                content=text,
            )

        elif active == "vision":
            # Simulated vision agent (heuristic)
            action = ArcCollabAction(
                agent_id="vision",
                action_type="discuss",
                content=_simulated_vision(obs),
            )

        elif active == "coder":
            # Simulated coder agent (heuristic)
            action = ArcCollabAction(
                agent_id="coder",
                action_type="code" if phase == "execute" else "discuss",
                content=_simulated_coder(obs),
            )

        else:
            action = ArcCollabAction(
                agent_id=active,
                action_type="discuss",
                content="I'm analyzing the patterns.",
            )

        result = env.step(action)
        obs = result.observation
        reward = result.reward or 0.0

        meta = obs.metadata or {}
        rb = meta.get("reward_breakdown", {})
        task_correct = max(task_correct, rb.get("task_correct", 0.0))
        partial_match = max(partial_match, rb.get("partial_match", 0.0))
        code_quality += rb.get("code_executes", 0.0) + rb.get("valid_grid_produced", 0.0)
        collab_score += rb.get("collaboration_bonus", 0.0)

    return {
        "prompt_ids": prompt_ids_all,
        "completion_ids": completion_ids_all,
        "logprobs": logprobs_all,
        "task_correct": task_correct,
        "partial_match": partial_match,
        "code_quality": code_quality,
        "collaboration": collab_score,
        "efficiency": 2.0 * (1.0 - turn / max_turns) if task_correct > 0 else 0.0,
    }


def _simulated_vision(obs) -> str:
    """Simple heuristic vision agent for training."""
    return (
        "Looking at the training examples, I see patterns involving "
        "grid transformations. The input grids contain distinct colored "
        "regions that map to specific output patterns. "
        "Let me describe the spatial relationships I observe."
    )


def _simulated_coder(obs) -> str:
    """Simple heuristic coder agent for training."""
    if obs.phase == "execute":
        return (
            "import numpy as np\n\n"
            "def transform(input_grid):\n"
            "    grid = np.array(input_grid)\n"
            "    # Apply transformation based on team's analysis\n"
            "    return grid.tolist()\n\n"
            "# Get test input from task\n"
            "test_input = [[0]]\n"
            "result = transform(test_input)\n"
        )
    return "I'll implement the transformation once we agree on the rule."


def rollout_func(prompts, trainer=None):
    """GRPO rollout function for TRL GRPOTrainer."""
    from arc_collab_env.client import ArcCollabEnv

    env = ArcCollabEnv(base_url=ARC_ENV_URL)
    tokenizer = trainer.processing_class

    all_prompt_ids = []
    all_completion_ids = []
    all_logprobs = []
    all_task_correct = []
    all_partial = []
    all_code = []
    all_collab = []
    all_efficiency = []

    for prompt_text in prompts:
        episode = rollout_once(trainer, env, tokenizer, prompt_text)

        all_prompt_ids.append(episode["prompt_ids"])
        all_completion_ids.append(episode["completion_ids"])
        all_logprobs.append(episode["logprobs"])
        all_task_correct.append(episode["task_correct"])
        all_partial.append(episode["partial_match"])
        all_code.append(episode["code_quality"])
        all_collab.append(episode["collaboration"])
        all_efficiency.append(episode["efficiency"])

    env.close()

    return {
        "prompt_ids": all_prompt_ids,
        "completion_ids": all_completion_ids,
        "logprobs": all_logprobs,
        "task_correct": all_task_correct,
        "partial_match": all_partial,
        "code_quality": all_code,
        "collaboration": all_collab,
        "efficiency": all_efficiency,
    }


def main():
    """Full training loop."""
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from .reward_funcs import (
        reward_task_correct,
        reward_partial_match,
        reward_code_quality,
        reward_collaboration,
        reward_efficiency,
    )

    # Optional: use Unsloth for 2x faster training
    try:
        from unsloth import PatchFastRL
        PatchFastRL("unsloth/Qwen3-1.7B", max_lora_rank=32)
        print("[Unsloth] Fast RL patched successfully")
    except ImportError:
        print("[Unsloth] Not installed, using standard training")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = Dataset.from_dict({
        "prompt": ["Solve this ARC-AGI puzzle collaboratively."] * NUM_EPISODES
    })

    config = GRPOConfig(
        num_train_epochs=1,
        learning_rate=5e-6,
        gradient_accumulation_steps=16,
        per_device_train_batch_size=1,
        warmup_steps=10,
        num_generations=2,
        max_completion_length=512,
        max_prompt_length=2048,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.15,
        output_dir=OUTPUT_DIR,
        logging_steps=1,
        save_steps=25,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # GSPO: sequence-level importance sampling for stability
        importance_sampling_level="sequence",
    )

    trainer = GRPOTrainer(
        model=MODEL_NAME,
        processing_class=tokenizer,
        reward_funcs=[
            reward_task_correct,
            reward_partial_match,
            reward_code_quality,
            reward_collaboration,
            reward_efficiency,
        ],
        train_dataset=dataset,
        args=config,
        rollout_func=rollout_func,
    )

    print(f"\n{'='*60}")
    print("  ARC Collective — GRPO Training")
    print(f"  Model: {MODEL_NAME}")
    print(f"  Episodes: {NUM_EPISODES}")
    print(f"  Environment: {ARC_ENV_URL}")
    print(f"{'='*60}\n")

    trainer_stats = trainer.train()

    print(f"\nTraining complete in {trainer_stats.metrics['train_runtime']:.0f}s")
    trainer.save_model(OUTPUT_DIR)
    print(f"Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
