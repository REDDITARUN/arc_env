"""Action, Observation, and State types for the ARC Collective multi-agent environment."""

from __future__ import annotations

from typing import Optional

from openenv.core.env_server.interfaces import Action, Observation, State


PHASES = ("perceive", "discuss", "plan", "execute", "verify")
AGENT_ROLES = ("vision", "reasoner", "coder")

# Each agent has access to different tools depending on their role.
# The environment validates tool access per agent.
AGENT_TOOLS = {
    "vision": [
        "discuss",       # Share observations with the team
        "describe_grid", # Structured grid pattern description
        "ask",           # Ask a directed question to another agent
        "vote",          # Vote for a hypothesis (with reason)
        "challenge",     # Challenge another agent's claim
    ],
    "reasoner": [
        "discuss",        # Share reasoning with the team
        "propose_rule",   # Propose a formal transformation rule
        "ask",            # Ask a directed question
        "vote",           # Vote for a hypothesis
        "challenge",      # Challenge another agent's claim
        "verify_rule",    # Request environment to check rule against training examples
        "request_code",   # Ask coder to implement something specific
        "submit",         # Submit the final grid answer
    ],
    "coder": [
        "discuss",        # Share thoughts with the team
        "code",           # Write and execute Python code (sandboxed)
        "ask",            # Ask a directed question
        "vote",           # Vote for a hypothesis
        "test_on_train",  # Run code against training examples to verify
        "submit",         # Submit the final grid answer
    ],
}


class ArcCollabAction(Action):
    """A single action from one agent in the collaborative ARC-solving session.

    Attributes:
        agent_id: Which agent is acting ("vision", "reasoner", "coder").
        action_type: The tool being used (validated against AGENT_TOOLS).
        content: The message text, code string, or JSON grid.
        target_agent: For "ask" / "challenge" — which agent to address.
    """

    agent_id: str
    action_type: str
    content: str
    target_agent: str = ""


class ArcCollabObservation(Observation):
    """What an agent sees after taking an action.

    Inherits `done`, `reward`, and `metadata` from Observation.
    """

    phase: str = "perceive"
    active_agent: str = "vision"
    conversation: list[dict] = []
    task_description: str = ""
    task_images: list[str] = []         # base64 PNG images of grids
    code_output: str = ""
    current_answer: Optional[list[list[int]]] = None
    attempts_left: int = 3
    task_id: str = ""
    available_tools: list[str] = []     # tools the active agent can use
    votes: dict = {}                    # current vote tally
    proposed_rules: list[dict] = []     # accumulated rule proposals
    test_results: list[dict] = []       # results of test_on_train runs


class ArcCollabState(State):
    """Persistent state for one episode of multi-agent ARC solving."""

    task_id: str = ""
    phase: str = "perceive"
    phase_step: int = 0
    total_steps: int = 0
    max_steps: int = 50
    attempts_used: int = 0
    max_attempts: int = 3
    solved: bool = False
    cumulative_reward: float = 0.0
    consensus_reached: bool = False
    active_hypothesis: str = ""
