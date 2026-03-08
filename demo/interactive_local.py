#!/usr/bin/env python3
"""Interactive local demo — see the full multi-agent collaboration WITHOUT any server or LLMs.

Uses the environment directly with scripted agent behaviors that simulate
realistic collaboration patterns: discussion, debate, voting, coding, testing.

Usage:
    python -m arc_collab_env.demo.interactive_local
    python -m arc_collab_env.demo.interactive_local --task_id 007bbfb7
"""

from __future__ import annotations

import argparse
import json
import sys

from arc_collab_env.models import ArcCollabAction, AGENT_TOOLS
from arc_collab_env.server.arc_collab_environment import ArcCollabEnvironment


# ANSI colors for agents
COLORS = {
    "vision": "\033[96m",     # cyan
    "reasoner": "\033[93m",   # yellow
    "coder": "\033[92m",      # green
    "environment": "\033[90m",# gray
}
RESET = "\033[0m"
BOLD = "\033[1m"


def colored(agent: str, text: str) -> str:
    c = COLORS.get(agent, "")
    return f"{c}{text}{RESET}"


def print_step_header(step: int, phase: str, agent: str, tool: str):
    print(f"\n{BOLD}{'─'*70}{RESET}")
    print(f"{BOLD}Step {step:>2} │ Phase: {phase.upper():>10} │ Agent: {colored(agent, agent.upper()):>20} │ Tool: {tool}{RESET}")
    print(f"{BOLD}{'─'*70}{RESET}")


def print_msg(agent: str, content: str, indent: int = 4):
    prefix = colored(agent, f"[{agent.upper()}]")
    lines = content.split("\n")
    print(f"{' '*indent}{prefix} {lines[0]}")
    for line in lines[1:6]:
        print(f"{' '*(indent+len(agent)+3)}{line}")
    if len(lines) > 6:
        print(f"{' '*(indent+len(agent)+3)}... ({len(lines)-6} more lines)")


def print_reward(reward: float, breakdown: dict):
    if reward == 0:
        return
    parts = [f"{k}: {v:+.1f}" for k, v in breakdown.items() if v != 0 and k != "total"]
    detail = ", ".join(parts) if parts else ""
    sign = "+" if reward > 0 else ""
    color = "\033[92m" if reward > 0 else "\033[91m"
    print(f"    {color}Reward: {sign}{reward:.2f}{RESET}  [{detail}]")


# ── Scripted agent behaviors ─────────────────────────────────────────────
# These simulate realistic agent conversations for a specific task pattern.
# In the real system, these would be actual LLM calls.

def get_scripted_action(
    obs, step: int, task_data: dict
) -> ArcCollabAction:
    """Generate a scripted action based on phase and suggested agent."""
    agent = obs.active_agent
    phase = obs.phase

    # ── PERCEIVE ──
    if phase == "perceive":
        if agent == "vision" and step <= 2:
            train = task_data["train"]
            inp = train[0]["input"]
            out = train[0]["output"]
            return ArcCollabAction(
                agent_id="vision",
                action_type="describe_grid",
                content=(
                    f"Looking at Training Example 1:\n"
                    f"- Input is a {len(inp)}x{len(inp[0])} grid\n"
                    f"- Output is a {len(out)}x{len(out[0])} grid\n"
                    f"- The output is {len(out)//len(inp)}x larger in each dimension\n"
                    f"- I see that non-black cells in the input correspond to copies of the "
                    f"entire input pattern in the output, while black cells map to all-black blocks\n"
                    f"- This is consistent across all {len(train)} training examples"
                ),
            )
        elif agent == "reasoner":
            return ArcCollabAction(
                agent_id="reasoner",
                action_type="ask",
                content="Can you confirm: is each cell in the input replaced by either the full input grid or an all-zeros block?",
                target_agent="vision",
            )
        else:
            return ArcCollabAction(
                agent_id=agent,
                action_type="discuss",
                content="The pattern seems clear from the visual analysis. Let's formalize it.",
            )

    # ── DISCUSS ──
    if phase == "discuss":
        if agent == "reasoner" and not obs.proposed_rules:
            return ArcCollabAction(
                agent_id="reasoner",
                action_type="propose_rule",
                content=(
                    "Self-tiling rule: For each cell (r,c) in the NxN input grid, "
                    "if grid[r][c] != 0, place the entire input grid at position "
                    "(r*N, c*N) in the output. If grid[r][c] == 0, place an NxN "
                    "block of zeros. Output size = N*N x N*N."
                ),
            )
        elif agent == "vision" and obs.proposed_rules:
            return ArcCollabAction(
                agent_id="vision",
                action_type="vote",
                content=f"I agree with {obs.proposed_rules[-1]['id']} - the self-tiling pattern matches all examples I analyzed.",
            )
        elif agent == "coder":
            if obs.proposed_rules:
                return ArcCollabAction(
                    agent_id="coder",
                    action_type="vote",
                    content=f"Voting for {obs.proposed_rules[-1]['id']}. I can implement this transformation clearly.",
                )
            return ArcCollabAction(
                agent_id="coder",
                action_type="discuss",
                content="Waiting for a formal rule proposal to vote on.",
            )
        else:
            return ArcCollabAction(
                agent_id=agent,
                action_type="discuss",
                content="The self-tiling hypothesis looks solid. Let's verify with code.",
            )

    # ── PLAN ──
    if phase == "plan":
        if agent == "reasoner":
            return ArcCollabAction(
                agent_id="reasoner",
                action_type="request_code",
                content=(
                    "Please implement: for each cell (r,c) in the input, "
                    "if cell != 0, copy the entire input grid to output[r*N:(r+1)*N, c*N:(c+1)*N]. "
                    "Otherwise fill with zeros. Use numpy. Test on ALL training examples first."
                ),
            )
        else:
            return ArcCollabAction(
                agent_id=agent,
                action_type="discuss",
                content="Plan is clear. Coder should implement and test.",
            )

    # ── EXECUTE ──
    if phase == "execute":
        if agent == "coder":
            test_input = json.dumps(task_data["test"][0]["input"])
            if not obs.test_results:
                return ArcCollabAction(
                    agent_id="coder",
                    action_type="test_on_train",
                    content=(
                        "import numpy as np\n\n"
                        "def transform(input_grid):\n"
                        "    grid = np.array(input_grid)\n"
                        "    n = grid.shape[0]\n"
                        "    output = np.zeros((n * n, n * n), dtype=int)\n"
                        "    for r in range(n):\n"
                        "        for c in range(n):\n"
                        "            if grid[r, c] != 0:\n"
                        "                output[r*n:(r+1)*n, c*n:(c+1)*n] = grid\n"
                        "    return output.tolist()\n"
                    ),
                )
            else:
                return ArcCollabAction(
                    agent_id="coder",
                    action_type="code",
                    content=(
                        "import numpy as np\n\n"
                        "def transform(input_grid):\n"
                        "    grid = np.array(input_grid)\n"
                        "    n = grid.shape[0]\n"
                        "    output = np.zeros((n * n, n * n), dtype=int)\n"
                        "    for r in range(n):\n"
                        "        for c in range(n):\n"
                        "            if grid[r, c] != 0:\n"
                        "                output[r*n:(r+1)*n, c*n:(c+1)*n] = grid\n"
                        "    return output.tolist()\n\n"
                        f"test_input = {test_input}\n"
                        "result = transform(test_input)\n"
                        "print(f'Output: {len(result)}x{len(result[0])}')\n"
                    ),
                )
        else:
            return ArcCollabAction(
                agent_id=agent,
                action_type="discuss",
                content="The code looks correct based on our rule. Let's verify the output.",
            )

    # ── VERIFY ──
    if phase == "verify":
        if agent == "vision":
            return ArcCollabAction(
                agent_id="vision",
                action_type="discuss",
                content="The output grid dimensions look correct (9x9 from 3x3 input). The pattern of filled vs empty blocks matches the self-tiling rule.",
            )
        elif agent == "reasoner":
            return ArcCollabAction(
                agent_id="reasoner",
                action_type="submit",
                content="The grid passes visual inspection and all training examples matched. SUBMIT.",
            )
        else:
            return ArcCollabAction(
                agent_id="coder",
                action_type="submit",
                content="Submitting the result grid.",
            )

    # Fallback
    return ArcCollabAction(
        agent_id=agent,
        action_type="discuss",
        content="Continuing analysis.",
    )


def run_interactive(task_id: str | None = None):
    env = ArcCollabEnvironment()
    kwargs = {"task_id": task_id} if task_id else {}
    obs = env.reset(**kwargs)
    task_data = env._task

    print(f"\n{'='*70}")
    print(f"  {'ARC COLLECTIVE':^66}")
    print(f"  {'Multi-Agent Collaborative ARC-AGI Solver':^66}")
    print(f"{'='*70}")
    print(f"\n  Task: {obs.task_id}")
    print(f"  Training examples: {len(task_data['train'])}")
    print(f"  Test inputs: {len(task_data['test'])}")
    print(f"  Input size: {len(task_data['test'][0]['input'])}x{len(task_data['test'][0]['input'][0])}")
    print(f"\n  Agents: {colored('vision', 'VISION')} | {colored('reasoner', 'REASONER')} | {colored('coder', 'CODER')}")
    print(f"  Phases: perceive -> discuss -> plan -> execute -> verify")
    print()

    step = 0
    last_phase = ""
    done = False

    while not done:
        if obs.phase != last_phase:
            last_phase = obs.phase

        action = get_scripted_action(obs, step, task_data)
        print_step_header(step + 1, obs.phase, action.agent_id, action.action_type)

        # Show the action
        print_msg(action.agent_id, action.content)

        obs_result = env.step(action)
        reward = obs_result.reward or 0.0

        # Show environment responses (new messages since our action)
        new_msgs = obs_result.conversation[len(obs.conversation):]
        for msg in new_msgs:
            if msg["agent"] == "environment":
                print_msg("environment", msg["content"])

        # Show reward
        breakdown = obs_result.metadata.get("reward_breakdown", {})
        print_reward(reward, breakdown)

        # Show state updates
        if obs_result.votes and obs_result.votes != obs.votes:
            print(f"    \033[95mVotes: {obs_result.votes}\033[0m")
        if obs_result.proposed_rules and len(obs_result.proposed_rules) > len(obs.proposed_rules):
            new_rule = obs_result.proposed_rules[-1]
            print(f"    \033[95mNew Rule {new_rule['id']}: {new_rule['description'][:80]}...\033[0m")

        obs = obs_result
        done = obs.done
        step += 1

    # ── Summary ──
    meta = obs.metadata or {}
    solved = meta.get("solved", False)
    cum_reward = meta.get("cumulative_reward", 0)

    print(f"\n{'='*70}")
    print(f"  EPISODE COMPLETE")
    print(f"{'='*70}")
    print(f"  Steps:      {step}")
    print(f"  Solved:     {'YES' if solved else 'NO'}")
    print(f"  Reward:     {cum_reward:.2f}")
    print(f"  Attempts:   {env.state.attempts_used}/{env.state.max_attempts}")
    print(f"  Consensus:  {'YES' if meta.get('consensus_reached') else 'NO'}")
    if meta.get("active_hypothesis"):
        print(f"  Hypothesis: {meta['active_hypothesis']}")
    print(f"{'='*70}\n")

    # Show the final state
    print(f"  State: {json.dumps(env.state.model_dump(), indent=4)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_id", default="007bbfb7")
    args = parser.parse_args()
    run_interactive(args.task_id)


if __name__ == "__main__":
    main()
