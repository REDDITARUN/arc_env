"""ARC Collective Environment — multi-agent collaborative ARC-AGI solver.

Three specialist agents (vision, reasoner, coder) work through structured
phases to solve ARC-AGI puzzles, with real tool access, voting mechanics,
challenges, and consensus detection.

Phases:
    perceive  → Vision agent describes patterns; others ask questions.
    discuss   → All agents propose hypotheses, debate, challenge, vote.
    plan      → Consensus on the rule; reasoner requests code.
    execute   → Coder writes Python; can test on training; others review.
    verify    → Team reviews output; can loop back to execute or submit.
"""

from __future__ import annotations

import json
import re
import uuid
from collections import Counter
from typing import Any, Optional

from openenv.core.env_server.interfaces import Environment

from ..models import (
    AGENT_ROLES,
    AGENT_TOOLS,
    PHASES,
    ArcCollabAction,
    ArcCollabObservation,
    ArcCollabState,
)
from .code_executor import ArcCodeExecutor
from .grid_utils import (
    compare_grids,
    grid_to_text,
    parse_grid_from_text,
    render_grid_image_base64,
)
from .rewards import RewardBreakdown, RewardComputer
from .task_loader import (
    decode_grid,
    encode_grid,
    format_task_for_agents,
    load_task,
    list_task_ids,
    pick_random_task,
)


PHASE_MAX_STEPS = {
    "perceive": 5,
    "discuss": 8,
    "plan": 4,
    "execute": 10,
    "verify": 5,
}

PHASE_ORDER = list(PHASES)


class ArcCollabEnvironment(Environment):
    """OpenEnv Environment for multi-agent ARC-AGI collaboration."""

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self) -> None:
        super().__init__()
        self._state = ArcCollabState()
        self._task: dict[str, Any] = {}
        self._task_description: str = ""
        self._task_images: list[str] = []
        self._expected_outputs: list[list[list[int]]] = []
        self._conversation: list[dict] = []
        self._executor = ArcCodeExecutor()
        self._reward_computer = RewardComputer()
        self._current_answer: Optional[list[list[int]]] = None
        self._last_code_output: str = ""

        # Collaboration state
        self._proposed_rules: list[dict] = []  # {id, agent, description, votes_for}
        self._votes: dict[str, str] = {}       # agent_id -> rule_id they voted for
        self._challenges: list[dict] = []
        self._test_results: list[dict] = []

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> ArcCollabObservation:
        task_id = kwargs.get("task_id")
        data_dir = kwargs.get("data_dir")

        if task_id:
            self._task = load_task(task_id, data_dir)
        else:
            task_id, self._task = pick_random_task(data_dir, seed=seed)

        self._expected_outputs = [pair["output"] for pair in self._task["test"]]
        self._task_description = format_task_for_agents(self._task, task_id)

        # Render grid images for vision agent
        self._task_images = []
        for pair in self._task["train"]:
            self._task_images.append(render_grid_image_base64(pair["input"]))
            self._task_images.append(render_grid_image_base64(pair["output"]))
        for pair in self._task["test"]:
            self._task_images.append(render_grid_image_base64(pair["input"]))

        self._conversation = []
        self._executor.reset()
        self._reward_computer.reset()
        self._current_answer = None
        self._last_code_output = ""
        self._proposed_rules = []
        self._votes = {}
        self._challenges = []
        self._test_results = []

        self._state = ArcCollabState(
            episode_id=episode_id or str(uuid.uuid4()),
            step_count=0,
            task_id=task_id,
            phase="perceive",
            phase_step=0,
            total_steps=0,
            max_steps=50,
            attempts_used=0,
            max_attempts=3,
            solved=False,
            cumulative_reward=0.0,
            consensus_reached=False,
            active_hypothesis="",
        )

        # System message with task and collaboration instructions
        self._conversation.append({
            "role": "system",
            "agent": "environment",
            "phase": "perceive",
            "content": self._build_system_message(task_id),
        })

        return self._make_observation(done=False, reward=0.0)

    def step(
        self,
        action: ArcCollabAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> ArcCollabObservation:
        if self._state.solved or self._state.total_steps >= self._state.max_steps:
            return self._make_observation(done=True, reward=0.0)

        self._state.step_count += 1
        self._state.total_steps += 1
        self._state.phase_step += 1

        # Validate agent and tool access
        tool_error = self._validate_action(action)
        if tool_error:
            self._add_msg("environment", f"[ERROR] {tool_error}")
            return self._make_observation(done=False, reward=-0.1)

        # Dispatch to tool handler
        rb = self._handle_action(action)
        self._state.cumulative_reward += rb.total

        # Smart phase transitions
        self._maybe_advance_phase()

        done = (
            self._state.solved
            or self._state.total_steps >= self._state.max_steps
            or self._state.attempts_used >= self._state.max_attempts
        )

        return self._make_observation(done=done, reward=rb.total, breakdown=rb)

    @property
    def state(self) -> ArcCollabState:
        return self._state

    # ------------------------------------------------------------------
    # Tool handlers
    # ------------------------------------------------------------------

    def _handle_action(self, action: ArcCollabAction) -> RewardBreakdown:
        """Dispatch action to the appropriate tool handler."""
        handler = {
            "discuss": self._tool_discuss,
            "describe_grid": self._tool_describe_grid,
            "ask": self._tool_ask,
            "vote": self._tool_vote,
            "challenge": self._tool_challenge,
            "propose_rule": self._tool_propose_rule,
            "verify_rule": self._tool_verify_rule,
            "request_code": self._tool_request_code,
            "code": self._tool_code,
            "test_on_train": self._tool_test_on_train,
            "submit": self._tool_submit,
        }.get(action.action_type, self._tool_discuss)

        return handler(action)

    def _tool_discuss(self, action: ArcCollabAction) -> RewardBreakdown:
        """Share observations, reasoning, or feedback with the team."""
        self._add_msg(action.agent_id, action.content)
        return self._base_reward(action)

    def _tool_describe_grid(self, action: ArcCollabAction) -> RewardBreakdown:
        """Vision agent provides structured grid description."""
        self._add_msg(action.agent_id, f"[GRID ANALYSIS]\n{action.content}")
        rb = self._base_reward(action)
        # Bonus for structured analysis (mentions rows, columns, colors)
        keywords = ["row", "col", "pattern", "symmetr", "rotat", "tile", "color",
                     "black", "blue", "red", "green", "yellow", "gray", "magenta",
                     "orange", "cyan", "maroon", "block", "region", "border"]
        hits = sum(1 for k in keywords if k in action.content.lower())
        if hits >= 3:
            rb.collaboration_bonus += 0.3
        return rb

    def _tool_ask(self, action: ArcCollabAction) -> RewardBreakdown:
        """Ask a directed question to a specific agent."""
        target = action.target_agent or "team"
        self._add_msg(
            action.agent_id,
            f"[QUESTION TO {target.upper()}] {action.content}",
        )
        rb = self._base_reward(action)
        if action.target_agent in AGENT_ROLES:
            rb.collaboration_bonus += 0.2
        return rb

    def _tool_vote(self, action: ArcCollabAction) -> RewardBreakdown:
        """Vote for a proposed rule. Content should reference a rule ID or description."""
        # Try to match a rule
        rule_id = self._match_rule(action.content)
        if rule_id:
            self._votes[action.agent_id] = rule_id
            self._add_msg(
                action.agent_id,
                f"[VOTE for Rule {rule_id}] {action.content}",
            )
            # Check consensus: 2/3 agents agree
            vote_counts = Counter(self._votes.values())
            if vote_counts and vote_counts.most_common(1)[0][1] >= 2:
                winning_rule = vote_counts.most_common(1)[0][0]
                self._state.consensus_reached = True
                self._state.active_hypothesis = winning_rule
                rule_desc = next(
                    (r["description"] for r in self._proposed_rules if r["id"] == winning_rule),
                    "unknown",
                )
                self._add_msg(
                    "environment",
                    f"[CONSENSUS REACHED] 2/3 agents agree on Rule {winning_rule}: "
                    f"{rule_desc[:200]}",
                )
        else:
            self._add_msg(action.agent_id, f"[VOTE] {action.content}")
            self._votes[action.agent_id] = action.content[:50]

        rb = self._base_reward(action)
        if self._state.consensus_reached:
            rb.collaboration_bonus += 0.5
        return rb

    def _tool_challenge(self, action: ArcCollabAction) -> RewardBreakdown:
        """Challenge another agent's claim with a counter-argument."""
        target = action.target_agent or "previous"
        self._challenges.append({
            "challenger": action.agent_id,
            "target": target,
            "content": action.content,
        })
        self._add_msg(
            action.agent_id,
            f"[CHALLENGE to {target.upper()}] {action.content}",
        )
        rb = self._base_reward(action)
        # Productive disagreement bonus if it's specific
        if len(action.content) > 50:
            rb.collaboration_bonus += 0.3
        return rb

    def _tool_propose_rule(self, action: ArcCollabAction) -> RewardBreakdown:
        """Propose a formal transformation rule hypothesis."""
        rule_id = f"R{len(self._proposed_rules) + 1}"
        self._proposed_rules.append({
            "id": rule_id,
            "agent": action.agent_id,
            "description": action.content,
            "votes_for": [],
        })
        self._add_msg(
            action.agent_id,
            f"[PROPOSED RULE {rule_id}] {action.content}",
        )
        # Auto-vote for own rule
        self._votes[action.agent_id] = rule_id

        rb = self._base_reward(action)
        rb.collaboration_bonus += 0.2
        return rb

    def _tool_verify_rule(self, action: ArcCollabAction) -> RewardBreakdown:
        """Request the environment to check a rule description against training pairs.

        The environment responds with which training examples the described
        approach seems consistent with (basic heuristic check).
        """
        self._add_msg(action.agent_id, f"[VERIFY RULE] {action.content}")

        n_train = len(self._task.get("train", []))
        self._add_msg(
            "environment",
            f"[VERIFICATION] Rule noted. There are {n_train} training examples. "
            f"Use 'test_on_train' tool with code to programmatically verify "
            f"your rule against all training examples.",
        )
        return self._base_reward(action)

    def _tool_request_code(self, action: ArcCollabAction) -> RewardBreakdown:
        """Reasoner requests the coder to implement something specific."""
        self._add_msg(
            action.agent_id,
            f"[REQUEST TO CODER] {action.content}",
        )
        rb = self._base_reward(action)
        rb.collaboration_bonus += 0.2
        return rb

    def _tool_code(self, action: ArcCollabAction) -> RewardBreakdown:
        """Execute Python code in the sandbox. Variable `result` = output grid."""
        result = self._executor.run(action.content)

        self._last_code_output = result.stdout
        if result.stderr:
            self._last_code_output += f"\n[STDERR]: {result.stderr}"

        code_produced_grid = False
        if result.result_grid is not None:
            self._current_answer = result.result_grid
            code_produced_grid = True
            h, w = len(result.result_grid), len(result.result_grid[0])
            self._last_code_output += f"\n[GRID PRODUCED ({h}x{w})]:\n"
            self._last_code_output += grid_to_text(result.result_grid)

        self._add_msg(action.agent_id, f"[CODE]\n```python\n{action.content}\n```")
        self._add_msg("environment", f"[CODE OUTPUT]\n{self._last_code_output}")

        rb = self._reward_computer.compute(
            action_type="code",
            agent_id=action.agent_id,
            content=action.content,
            code_exit_code=result.exit_code,
            code_produced_grid=code_produced_grid,
        )
        return rb

    def _tool_test_on_train(self, action: ArcCollabAction) -> RewardBreakdown:
        """Run code against ALL training examples and report accuracy.

        The code must define `transform(input_grid) -> output_grid`.
        """
        # Inject training data and run transform on each pair
        test_code = action.content + "\n\n"
        test_code += "_train_results = []\n"
        for i, pair in enumerate(self._task.get("train", [])):
            inp_json = json.dumps(pair["input"])
            out_json = json.dumps(pair["output"])
            test_code += (
                f"try:\n"
                f"    _pred_{i} = transform({inp_json})\n"
                f"    _match_{i} = _pred_{i} == {out_json}\n"
                f"    _train_results.append({{'example': {i+1}, 'correct': _match_{i}}})\n"
                f"    if not _match_{i}:\n"
                f"        _train_results[-1]['predicted_shape'] = "
                f"(len(_pred_{i}), len(_pred_{i}[0]) if _pred_{i} else 0)\n"
                f"        _train_results[-1]['expected_shape'] = "
                f"({len(pair['output'])}, {len(pair['output'][0])})\n"
                f"except Exception as e:\n"
                f"    _train_results.append({{'example': {i+1}, 'error': str(e)}})\n"
            )
        test_code += "result_summary = _train_results\n"
        test_code += "print('Training verification:', _train_results)\n"

        exec_result = self._executor.run(test_code)
        output = exec_result.stdout
        if exec_result.stderr:
            output += f"\n[STDERR]: {exec_result.stderr}"

        # Parse results
        n_correct = 0
        n_total = len(self._task.get("train", []))
        if "result_summary" in self._executor._namespace:
            summary = self._executor._namespace["result_summary"]
            n_correct = sum(1 for r in summary if r.get("correct"))
            self._test_results = summary

        self._add_msg(action.agent_id, f"[TEST ON TRAINING]\n```python\n{action.content}\n```")
        self._add_msg(
            "environment",
            f"[TRAINING VERIFICATION] {n_correct}/{n_total} examples correct.\n{output}",
        )

        rb = self._reward_computer.compute(
            action_type="code",
            agent_id=action.agent_id,
            content=action.content,
            code_exit_code=exec_result.exit_code,
            code_produced_grid=False,
        )
        # Bonus proportional to training accuracy
        if n_total > 0:
            train_acc = n_correct / n_total
            rb.partial_match = train_acc * 3.0  # up to +3.0 for all training correct
        return rb

    def _tool_submit(self, action: ArcCollabAction) -> RewardBreakdown:
        """Submit the final grid answer."""
        grid = parse_grid_from_text(action.content)
        if grid is None and self._current_answer is not None:
            grid = self._current_answer

        self._state.attempts_used += 1
        submitted_grid = grid

        if grid is not None and self._expected_outputs:
            comparison = compare_grids(grid, self._expected_outputs[0])
            if comparison["exact_match"]:
                self._state.solved = True

        grid_text = grid_to_text(grid) if grid else "[Invalid grid]"
        self._add_msg(
            action.agent_id,
            f"[SUBMIT attempt {self._state.attempts_used}/{self._state.max_attempts}]\n{grid_text}",
        )

        if self._state.solved:
            self._add_msg("environment", "CORRECT! The submitted grid matches the expected output.")
        elif grid is not None and self._expected_outputs:
            comp = compare_grids(grid, self._expected_outputs[0])
            self._add_msg(
                "environment",
                f"INCORRECT. Dimensions match: {comp['dimensions_match']}, "
                f"Cell accuracy: {comp['cell_accuracy']:.1%}. "
                f"Attempts remaining: {self._state.max_attempts - self._state.attempts_used}. "
                f"Go back to execute phase to fix the code.",
            )
            # Loop back to execute on failure
            if self._state.attempts_used < self._state.max_attempts:
                self._state.phase = "execute"
                self._state.phase_step = 0
                self._add_msg("environment", "=== Returning to EXECUTE phase for correction ===")

        return self._reward_computer.compute(
            action_type="submit",
            agent_id=action.agent_id,
            content=action.content,
            expected_output=self._expected_outputs[0] if self._expected_outputs else None,
            submitted_grid=submitted_grid,
        )

    # ------------------------------------------------------------------
    # Phase management
    # ------------------------------------------------------------------

    def _maybe_advance_phase(self) -> None:
        """Smart phase transitions based on step budget + consensus."""
        phase = self._state.phase
        step = self._state.phase_step
        limit = PHASE_MAX_STEPS.get(phase, 5)

        advance = False
        next_phase = None

        # Budget exhausted
        if step >= limit:
            advance = True

        # Early consensus in discuss → skip to plan
        if phase == "discuss" and self._state.consensus_reached and step >= 3:
            advance = True
            next_phase = "plan"

        # Plan phase: if consensus already reached, move to execute quickly
        if phase == "plan" and self._state.consensus_reached and step >= 2:
            advance = True
            next_phase = "execute"

        if advance:
            idx = PHASE_ORDER.index(phase)
            if next_phase is None:
                if idx < len(PHASE_ORDER) - 1:
                    next_phase = PHASE_ORDER[idx + 1]
                else:
                    next_phase = "execute"

            self._state.phase = next_phase
            self._state.phase_step = 0
            self._add_msg("environment", f"=== Phase transition -> {next_phase.upper()} ===")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate_action(self, action: ArcCollabAction) -> Optional[str]:
        """Check that the agent exists and has access to the requested tool."""
        if action.agent_id not in AGENT_ROLES:
            return f"Unknown agent '{action.agent_id}'. Must be one of {AGENT_ROLES}."
        allowed = AGENT_TOOLS.get(action.agent_id, [])
        if action.action_type not in allowed:
            return (
                f"Agent '{action.agent_id}' cannot use tool '{action.action_type}'. "
                f"Available tools: {allowed}"
            )
        return None

    def _base_reward(self, action: ArcCollabAction) -> RewardBreakdown:
        """Compute collaboration-only reward for non-code, non-submit actions."""
        return self._reward_computer.compute(
            action_type=action.action_type,
            agent_id=action.agent_id,
            content=action.content,
        )

    def _add_msg(self, agent: str, content: str) -> None:
        self._conversation.append({
            "role": agent if agent != "environment" else "system",
            "agent": agent,
            "phase": self._state.phase,
            "content": content,
        })

    def _match_rule(self, text: str) -> Optional[str]:
        """Try to match vote text to an existing proposed rule."""
        for rule in self._proposed_rules:
            if rule["id"].lower() in text.lower():
                return rule["id"]
            if rule["description"][:40].lower() in text.lower():
                return rule["id"]
        if self._proposed_rules:
            return self._proposed_rules[-1]["id"]
        return None

    def _get_suggested_agent(self) -> str:
        phase = self._state.phase
        step = self._state.phase_step

        if phase == "perceive":
            return ["vision", "vision", "reasoner", "vision", "coder"][
                step % 5
            ]
        elif phase == "discuss":
            return ["reasoner", "vision", "coder", "reasoner", "vision", "coder", "reasoner", "coder"][
                step % 8
            ]
        elif phase == "plan":
            return ["reasoner", "vision", "coder", "reasoner"][step % 4]
        elif phase == "execute":
            return ["coder", "reasoner", "coder", "coder", "reasoner",
                     "coder", "coder", "vision", "coder", "coder"][step % 10]
        else:  # verify
            return ["vision", "reasoner", "coder", "reasoner", "coder"][step % 5]

    def _build_system_message(self, task_id: str) -> str:
        return (
            f"=== ARC Collective: Task {task_id} ===\n\n"
            "Three specialist agents collaborate to solve this ARC-AGI puzzle.\n\n"
            "TEAM:\n"
            "  vision   — Visual pattern recognition (grids, symmetry, colors)\n"
            "  reasoner — Logical deduction and rule formulation\n"
            "  coder    — Python implementation and testing\n\n"
            "PHASES: perceive -> discuss -> plan -> execute -> verify\n\n"
            "TOOLS PER AGENT:\n"
            "  vision:   discuss, describe_grid, ask, vote, challenge\n"
            "  reasoner: discuss, propose_rule, ask, vote, challenge, verify_rule, request_code, submit\n"
            "  coder:    discuss, code, ask, vote, test_on_train, submit\n\n"
            "RULES:\n"
            "  - Use 'propose_rule' to formally propose transformation hypotheses\n"
            "  - Use 'vote' to build consensus (2/3 = consensus)\n"
            "  - Use 'challenge' to productively disagree\n"
            "  - Use 'test_on_train' to verify code against ALL training examples\n"
            "  - Use 'submit' only when confident — 3 attempts maximum\n\n"
            f"{self._task_description}"
        )

    def _make_observation(
        self,
        done: bool,
        reward: float,
        breakdown: Optional[RewardBreakdown] = None,
    ) -> ArcCollabObservation:
        active = self._get_suggested_agent()
        available = AGENT_TOOLS.get(active, [])
        vote_tally = dict(Counter(self._votes.values())) if self._votes else {}

        return ArcCollabObservation(
            phase=self._state.phase,
            active_agent=active,
            conversation=list(self._conversation),
            task_description=self._task_description,
            task_images=self._task_images,
            code_output=self._last_code_output,
            current_answer=self._current_answer,
            attempts_left=self._state.max_attempts - self._state.attempts_used,
            task_id=self._state.task_id,
            available_tools=available,
            votes=vote_tally,
            proposed_rules=[
                {"id": r["id"], "agent": r["agent"], "description": r["description"][:200]}
                for r in self._proposed_rules
            ],
            test_results=self._test_results[-3:],
            done=done,
            reward=reward,
            metadata={
                "reward_breakdown": (
                    {
                        "task_correct": breakdown.task_correct,
                        "partial_match": breakdown.partial_match,
                        "dimensions_correct": breakdown.dimensions_correct,
                        "code_executes": breakdown.code_executes,
                        "valid_grid_produced": breakdown.valid_grid_produced,
                        "collaboration_bonus": breakdown.collaboration_bonus,
                        "efficiency_bonus": breakdown.efficiency_bonus,
                        "wrong_submission_penalty": breakdown.wrong_submission_penalty,
                        "redundant_penalty": breakdown.redundant_penalty,
                        "total": breakdown.total,
                    }
                    if breakdown
                    else {}
                ),
                "cumulative_reward": self._state.cumulative_reward,
                "solved": self._state.solved,
                "consensus_reached": self._state.consensus_reached,
                "active_hypothesis": self._state.active_hypothesis,
            },
        )
