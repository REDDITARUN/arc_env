"""Client-side wrapper for the ARC Collective environment server."""

from __future__ import annotations

from openenv.core.client_types import StepResult
from openenv.core.env_client import EnvClient

from .models import ArcCollabAction, ArcCollabObservation, ArcCollabState


class ArcCollabEnv(EnvClient[ArcCollabAction, ArcCollabObservation, ArcCollabState]):

    def _step_payload(self, action: ArcCollabAction) -> dict:
        return {
            "agent_id": action.agent_id,
            "action_type": action.action_type,
            "content": action.content,
            "target_agent": action.target_agent,
        }

    def _parse_result(self, payload: dict) -> StepResult[ArcCollabObservation]:
        obs_data = payload.get("observation", payload)
        obs = ArcCollabObservation(**obs_data)
        return StepResult(
            observation=obs,
            reward=payload.get("reward"),
            done=bool(payload.get("done", False)),
        )

    def _parse_state(self, payload: dict) -> ArcCollabState:
        return ArcCollabState(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
            task_id=payload.get("task_id", ""),
            phase=payload.get("phase", "perceive"),
            phase_step=payload.get("phase_step", 0),
            total_steps=payload.get("total_steps", 0),
            max_steps=payload.get("max_steps", 40),
            attempts_used=payload.get("attempts_used", 0),
            max_attempts=payload.get("max_attempts", 3),
            solved=payload.get("solved", False),
            cumulative_reward=payload.get("cumulative_reward", 0.0),
        )
