"""Load ARC-AGI 1 tasks and format them for the multi-agent environment."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any


DEFAULT_DATA_DIR = os.environ.get(
    "ARC_DATA_DIR",
    str(Path(__file__).resolve().parents[2] / "ARC-AGI" / "data"),
)

COLOR_MAP: dict[int, str] = {
    0: "black",
    1: "blue",
    2: "red",
    3: "green",
    4: "yellow",
    5: "gray",
    6: "magenta",
    7: "orange",
    8: "cyan",
    9: "maroon",
}


def load_task(task_id: str, data_dir: str | None = None) -> dict[str, Any]:
    """Load a single ARC-AGI 1 task by ID, searching training/ then evaluation/."""
    data_dir = data_dir or DEFAULT_DATA_DIR
    base = Path(data_dir)
    for subset in ("training", "evaluation"):
        path = base / subset / f"{task_id}.json"
        if path.exists():
            with open(path) as f:
                return json.load(f)
    raise FileNotFoundError(f"Task {task_id} not found in {data_dir}")


def list_task_ids(data_dir: str | None = None, subset: str = "training") -> list[str]:
    """List all task IDs in a subset."""
    data_dir = data_dir or DEFAULT_DATA_DIR
    subset_dir = Path(data_dir) / subset
    if not subset_dir.exists():
        raise FileNotFoundError(f"Subset directory not found: {subset_dir}")
    return sorted(p.stem for p in subset_dir.glob("*.json"))


def pick_random_task(
    data_dir: str | None = None,
    subset: str = "training",
    seed: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Pick a random task, return (task_id, task_data)."""
    ids = list_task_ids(data_dir, subset)
    rng = random.Random(seed)
    task_id = rng.choice(ids)
    return task_id, load_task(task_id, data_dir)


def decode_grid(grid: list[list[int]]) -> str:
    """Convert a 2-D integer grid to a color-name string."""
    return "\n".join(
        " ".join(COLOR_MAP.get(c, f"?{c}") for c in row) for row in grid
    )


def encode_grid(grid: list[list[int]]) -> str:
    """Format a 2-D integer grid as raw numbers."""
    return "\n".join(" ".join(str(c) for c in row) for row in grid)


def format_training_only(task: dict[str, Any], task_id: str) -> str:
    """Training examples only — NO test input. For Stage 1 (understanding)."""
    lines: list[str] = [f"=== ARC-AGI Task: {task_id} ===\n"]
    for i, pair in enumerate(task["train"]):
        inp, out = pair["input"], pair["output"]
        lines.append(f"--- Training Example {i + 1} ---")
        lines.append(f"DECODED INPUT ({len(inp)}x{len(inp[0])}) [color names]:")
        lines.append(decode_grid(inp))
        lines.append(f"ENCODED INPUT ({len(inp)}x{len(inp[0])}) [numbers]:")
        lines.append(encode_grid(inp))
        lines.append(f"DECODED OUTPUT ({len(out)}x{len(out[0])}) [color names]:")
        lines.append(decode_grid(out))
        lines.append(f"ENCODED OUTPUT ({len(out)}x{len(out[0])}) [numbers]:")
        lines.append(encode_grid(out))
        lines.append("")
    lines.append("Goal: Figure out the TRANSFORMATION RULE that converts each input into its output.")
    return "\n".join(lines)


def format_test_input(task: dict[str, Any]) -> str:
    """Test input only — for Stage 2+ when test is revealed."""
    lines: list[str] = []
    for i, pair in enumerate(task["test"]):
        inp = pair["input"]
        lines.append(f"--- TEST INPUT {i + 1} ({len(inp)}x{len(inp[0])}) ---")
        lines.append(f"DECODED [color names]:")
        lines.append(decode_grid(inp))
        lines.append(f"ENCODED [numbers]:")
        lines.append(encode_grid(inp))
    return "\n".join(lines)


def format_task_for_agents(task: dict[str, Any], task_id: str) -> str:
    """Full task: training + test. Kept for backward compat."""
    return format_training_only(task, task_id) + "\n\n" + format_test_input(task)
