"""Reward functions for TRL GRPOTrainer integration.

These functions match TRL's reward_func signature:
    def reward_fn(completions, **kwargs) -> list[float]

The rollout function passes per-episode metadata as kwargs,
which these functions extract.
"""

from __future__ import annotations


def reward_task_correct(completions, **kwargs) -> list[float]:
    """Binary: did the agent produce a correct final grid?"""
    rewards = kwargs.get("task_correct")
    if rewards is None:
        return [0.0 for _ in completions]
    return [float(r) for r in rewards]


def reward_partial_match(completions, **kwargs) -> list[float]:
    """Proportional: % cells correct in the submitted grid."""
    rewards = kwargs.get("partial_match")
    if rewards is None:
        return [0.0 for _ in completions]
    return [float(r) for r in rewards]


def reward_code_quality(completions, **kwargs) -> list[float]:
    """Did the code execute without errors + produce a valid grid?"""
    rewards = kwargs.get("code_quality")
    if rewards is None:
        return [0.0 for _ in completions]
    return [float(r) for r in rewards]


def reward_collaboration(completions, **kwargs) -> list[float]:
    """Did the agent contribute meaningfully to the collaboration?"""
    rewards = kwargs.get("collaboration")
    if rewards is None:
        return [0.0 for _ in completions]
    return [float(r) for r in rewards]


def reward_efficiency(completions, **kwargs) -> list[float]:
    """Bonus for solving in fewer steps."""
    rewards = kwargs.get("efficiency")
    if rewards is None:
        return [0.0 for _ in completions]
    return [float(r) for r in rewards]
