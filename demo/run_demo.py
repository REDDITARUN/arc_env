"""Demo: Run 3 specialist models collaborating on an ARC-AGI task.

This shows the full multi-agent pipeline:
  vision (Qwen3.5-9B)  → perceive patterns
  reasoner (Phi-4-mini) → deduce the transformation rule
  coder (Qwen2.5-Coder) → write Python to produce the answer

Usage (local server already running):
    python -m arc_collab_env.demo.run_demo --task_id 007bbfb7

Usage (HF Spaces):
    python -m arc_collab_env.demo.run_demo --base_url https://YOUR-SPACE.hf.space --task_id 007bbfb7
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from arc_collab_env.client import ArcCollabEnv
from arc_collab_env.models import ArcCollabAction

try:
    from openai import OpenAI
except ImportError:
    print("pip install openai  # required for the demo")
    sys.exit(1)


# ── Agent configs ────────────────────────────────────────────────────────
AGENT_CONFIGS: dict[str, dict[str, Any]] = {
    "vision": {
        "model": os.environ.get("VISION_MODEL", "Qwen/Qwen3-8B"),
        "base_url": os.environ.get("VISION_BASE_URL", "http://localhost:8001/v1"),
        "api_key": os.environ.get("VISION_API_KEY", "EMPTY"),
        "system_prompt": (
            "You are the Visual Analyst on a team solving ARC-AGI puzzles. "
            "Your expertise is spotting spatial patterns: symmetries, tiling, "
            "color zones, object boundaries, rotations, reflections, and scaling. "
            "Study the training grids carefully and describe what you observe. "
            "Be precise — refer to rows, columns, and colors by name."
        ),
    },
    "reasoner": {
        "model": os.environ.get("REASONER_MODEL", "microsoft/Phi-4-mini-reasoning"),
        "base_url": os.environ.get("REASONER_BASE_URL", "http://localhost:8002/v1"),
        "api_key": os.environ.get("REASONER_API_KEY", "EMPTY"),
        "system_prompt": (
            "You are the Logical Reasoner on a team solving ARC-AGI puzzles. "
            "Your expertise is deductive reasoning, hypothesis formation, "
            "and mathematical pattern analysis. Build on the visual analyst's "
            "observations to formulate the exact transformation rule. "
            "Be rigorous — verify your rule against ALL training examples."
        ),
    },
    "coder": {
        "model": os.environ.get("CODER_MODEL", "Qwen/Qwen2.5-Coder-14B-Instruct"),
        "base_url": os.environ.get("CODER_BASE_URL", "http://localhost:8003/v1"),
        "api_key": os.environ.get("CODER_API_KEY", "EMPTY"),
        "system_prompt": (
            "You are the Code Engineer on a team solving ARC-AGI puzzles. "
            "Your job is to translate the team's agreed transformation rule "
            "into clean Python code. The code should:\n"
            "1. Define a function transform(input_grid) that returns the output grid.\n"
            "2. Apply it to the test input.\n"
            "3. Store the result in a variable called `result`.\n"
            "Use numpy if helpful. Output ONLY the code — no explanations."
        ),
    },
}


def create_llm_client(agent_id: str) -> OpenAI:
    cfg = AGENT_CONFIGS[agent_id]
    return OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"])


def call_agent(agent_id: str, conversation: list[dict], phase: str) -> str:
    """Call an LLM agent given the conversation so far."""
    cfg = AGENT_CONFIGS[agent_id]
    client = create_llm_client(agent_id)

    messages = [{"role": "system", "content": cfg["system_prompt"]}]

    # Build conversation context for the agent
    for msg in conversation[-20:]:  # last 20 messages for context window
        role = "assistant" if msg.get("agent") == agent_id else "user"
        content = f"[{msg.get('agent', 'env').upper()}] {msg['content']}"
        messages.append({"role": role, "content": content})

    phase_instruction = _phase_instruction(agent_id, phase)
    if phase_instruction:
        messages.append({"role": "user", "content": phase_instruction})

    response = client.chat.completions.create(
        model=cfg["model"],
        messages=messages,
        max_tokens=4096,
        temperature=0.7,
    )
    return response.choices[0].message.content or ""


def _phase_instruction(agent_id: str, phase: str) -> str:
    instructions = {
        ("vision", "perceive"): (
            "Describe the patterns you see in the training input/output pairs. "
            "Focus on spatial structure, color usage, and transformations."
        ),
        ("reasoner", "discuss"): (
            "Based on the visual analysis, propose a hypothesis for the "
            "transformation rule. Be specific and verify against each training example."
        ),
        ("coder", "execute"): (
            "Write Python code to implement the transformation rule. "
            "Define transform(input_grid) and assign the test result to `result`. "
            "Wrap your code in ```python ... ```"
        ),
        ("vision", "verify"): (
            "Review the code output. Does it match the expected pattern? "
            "If not, explain what looks wrong."
        ),
        ("reasoner", "verify"): (
            "Verify the produced grid against the transformation rule. "
            "If it's correct, say 'SUBMIT'. If not, explain the issue."
        ),
    }
    return instructions.get((agent_id, phase), "Continue the collaboration.")


# ── Main demo loop ───────────────────────────────────────────────────────

def run_demo(base_url: str, task_id: str | None = None):
    """Run a full multi-agent episode on one ARC task."""
    env = ArcCollabEnv(base_url=base_url)

    reset_kwargs = {}
    if task_id:
        reset_kwargs["task_id"] = task_id

    result = env.reset(**reset_kwargs)
    obs = result.observation

    print(f"\n{'='*60}")
    print(f"  ARC Collective — Task: {obs.task_id}")
    print(f"{'='*60}\n")

    step = 0
    while not result.done:
        agent_id = obs.active_agent
        phase = obs.phase

        print(f"[Step {step+1}] Phase: {phase.upper()} | Agent: {agent_id.upper()}")

        # Call the appropriate LLM
        response_text = call_agent(agent_id, obs.conversation, phase)
        print(f"  → {response_text[:200]}{'...' if len(response_text) > 200 else ''}")

        # Determine action type
        if phase == "execute" and agent_id == "coder":
            action_type = "code"
            # Extract code from markdown blocks if present
            import re
            code_match = re.search(r"```(?:python)?\s*\n([\s\S]*?)```", response_text)
            content = code_match.group(1) if code_match else response_text
        elif "SUBMIT" in response_text.upper() and phase == "verify":
            action_type = "submit"
            content = response_text
        else:
            action_type = "discuss"
            content = response_text

        action = ArcCollabAction(
            agent_id=agent_id,
            action_type=action_type,
            content=content,
        )

        result = env.step(action)
        obs = result.observation
        reward = result.reward or 0.0

        if reward != 0:
            print(f"  💰 Reward: {reward:+.2f}")

        step += 1

    # Final summary
    meta = obs.metadata or {}
    print(f"\n{'='*60}")
    print(f"  Episode finished after {step} steps")
    print(f"  Solved: {meta.get('solved', False)}")
    print(f"  Cumulative reward: {meta.get('cumulative_reward', 0):.2f}")
    print(f"{'='*60}\n")

    env.close()


def main():
    parser = argparse.ArgumentParser(description="ARC Collective Demo")
    parser.add_argument(
        "--base_url",
        default="http://localhost:8000",
        help="ARC Collective environment server URL",
    )
    parser.add_argument("--task_id", default=None, help="Specific ARC task ID")
    args = parser.parse_args()
    run_demo(args.base_url, args.task_id)


if __name__ == "__main__":
    main()
