"""Multi-signal reward computation for the ARC Collective environment.

Tracks:
  - Task correctness (exact match, partial, dimensions)
  - Code quality (executes, produces valid grid)
  - Collaboration depth (cross-agent references, debate, consensus)
  - Efficiency (fewer steps = higher bonus)
  - Penalties (redundancy, wrong submissions)
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from .grid_utils import compare_grids


@dataclass
class RewardBreakdown:
    """Itemized reward for a single step."""
    task_correct: float = 0.0        # +10 for exact match
    partial_match: float = 0.0       # 0-8 for cell accuracy
    dimensions_correct: float = 0.0  # +1 for correct grid dims
    code_executes: float = 0.0       # +0.5 for no errors
    valid_grid_produced: float = 0.0 # +0.5 for producing a grid
    collaboration_bonus: float = 0.0 # 0-1 for teamwork signals
    efficiency_bonus: float = 0.0    # 0-2 for speed
    wrong_submission_penalty: float = 0.0  # -2 per wrong submit
    redundant_penalty: float = 0.0   # -0.3 for repeated content

    @property
    def total(self) -> float:
        return (
            self.task_correct
            + self.partial_match
            + self.dimensions_correct
            + self.code_executes
            + self.valid_grid_produced
            + self.collaboration_bonus
            + self.efficiency_bonus
            + self.wrong_submission_penalty
            + self.redundant_penalty
        )


class RewardComputer:
    """Stateful reward computer for one episode."""

    def __init__(self, max_steps: int = 50) -> None:
        self.max_steps = max_steps
        self._seen_messages: set[str] = set()
        self._agents_who_spoke: set[str] = set()
        self._last_agent_content: dict[str, str] = {}
        self._code_run_count: int = 0
        self._submission_count: int = 0
        self._step_count: int = 0
        self._cross_references: int = 0

    def reset(self) -> None:
        self._seen_messages.clear()
        self._agents_who_spoke.clear()
        self._last_agent_content.clear()
        self._code_run_count = 0
        self._submission_count = 0
        self._step_count = 0
        self._cross_references = 0

    def compute(
        self,
        action_type: str,
        agent_id: str,
        content: str,
        expected_output: Optional[list[list[int]]] = None,
        submitted_grid: Optional[list[list[int]]] = None,
        code_exit_code: Optional[int] = None,
        code_produced_grid: bool = False,
    ) -> RewardBreakdown:
        self._step_count += 1
        r = RewardBreakdown()

        # --- Redundancy check ---
        content_sig = f"{agent_id}:{content[:200]}"
        if content_sig in self._seen_messages:
            r.redundant_penalty = -0.3
        else:
            self._seen_messages.add(content_sig)

        # --- Collaboration depth ---
        self._agents_who_spoke.add(agent_id)

        # Cross-reference: does this agent mention another agent's content?
        other_agents = [a for a in self._last_agent_content if a != agent_id]
        for other in other_agents:
            other_content = self._last_agent_content[other]
            # Check if current agent references keywords from other agent's message
            other_words = set(re.findall(r"\b\w{4,}\b", other_content.lower()))
            current_words = set(re.findall(r"\b\w{4,}\b", content.lower()))
            overlap = other_words & current_words
            # Filter out common stop-words-ish things
            meaningful = {w for w in overlap if len(w) > 4}
            if len(meaningful) >= 3:
                self._cross_references += 1
                r.collaboration_bonus += 0.2

        # Multi-agent participation
        if len(self._agents_who_spoke) >= 2 and r.redundant_penalty == 0:
            r.collaboration_bonus += 0.1

        self._last_agent_content[agent_id] = content

        # --- Code execution ---
        if action_type == "code":
            self._code_run_count += 1
            if code_exit_code is not None and code_exit_code == 0:
                r.code_executes = 0.5
            if code_produced_grid:
                r.valid_grid_produced = 0.5

        # --- Submission ---
        if action_type == "submit" and submitted_grid is not None and expected_output is not None:
            self._submission_count += 1
            comparison = compare_grids(submitted_grid, expected_output)

            if comparison["exact_match"]:
                r.task_correct = 10.0
                frac = self._step_count / self.max_steps
                r.efficiency_bonus = max(0.0, 2.0 * (1.0 - frac))
            else:
                if comparison["dimensions_match"]:
                    r.dimensions_correct = 1.0
                    r.partial_match = comparison["cell_accuracy"] * 8.0
                r.wrong_submission_penalty = -2.0

        return r
