"""Grid utilities: parsing, rendering, comparison for ARC grids."""

from __future__ import annotations

import io
import re
import base64
from typing import Optional

# ARC standard palette (index → hex color)
ARC_PALETTE: dict[int, str] = {
    0: "#000000",  # black
    1: "#0074D9",  # blue
    2: "#FF4136",  # red
    3: "#2ECC40",  # green
    4: "#FFDC00",  # yellow
    5: "#AAAAAA",  # gray
    6: "#F012BE",  # magenta
    7: "#FF851B",  # orange
    8: "#7FDBFF",  # cyan
    9: "#870C25",  # maroon
}


def parse_grid_from_text(text: str) -> Optional[list[list[int]]]:
    """Try to extract a 2-D integer grid from free-form text.

    Looks for a ```grid ... ``` block first, then falls back to
    any block of digit rows separated by newlines.
    """
    # Try ```grid ... ``` block
    m = re.search(r"```(?:grid)?\s*\n([\s\S]*?)```", text)
    if m:
        return _parse_rows(m.group(1))

    # Try to find rows of numbers
    lines = text.strip().split("\n")
    number_lines = []
    for line in lines:
        stripped = line.strip()
        if re.match(r"^[\d\s,\[\]]+$", stripped) and any(c.isdigit() for c in stripped):
            number_lines.append(stripped)
        elif number_lines:
            break  # stop at first non-number line after we started

    if number_lines:
        return _parse_rows("\n".join(number_lines))
    return None


def _parse_rows(raw: str) -> Optional[list[list[int]]]:
    """Parse rows of integers from raw text."""
    grid: list[list[int]] = []
    for line in raw.strip().split("\n"):
        line = line.strip().strip("[]")
        if not line:
            continue
        nums = re.findall(r"\d+", line)
        if nums:
            grid.append([int(n) for n in nums])
    if not grid:
        return None
    # Validate: all rows same length
    width = len(grid[0])
    if all(len(row) == width for row in grid):
        return grid
    return None


def grid_to_text(grid: list[list[int]]) -> str:
    """Format a grid as a clean numeric text block."""
    return "\n".join(" ".join(str(c) for c in row) for row in grid)


def compare_grids(
    predicted: list[list[int]], expected: list[list[int]]
) -> dict:
    """Compare two grids and return match statistics.

    Returns dict with: exact_match, dimensions_match, total_cells,
    correct_cells, cell_accuracy.
    """
    dims_match = (
        len(predicted) == len(expected)
        and all(len(r) == len(e) for r, e in zip(predicted, expected))
    )

    if not dims_match:
        return {
            "exact_match": False,
            "dimensions_match": False,
            "total_cells": sum(len(r) for r in expected),
            "correct_cells": 0,
            "cell_accuracy": 0.0,
        }

    total = 0
    correct = 0
    for row_p, row_e in zip(predicted, expected):
        for cp, ce in zip(row_p, row_e):
            total += 1
            if cp == ce:
                correct += 1

    return {
        "exact_match": predicted == expected,
        "dimensions_match": True,
        "total_cells": total,
        "correct_cells": correct,
        "cell_accuracy": correct / total if total > 0 else 0.0,
    }


def render_grid_ascii(grid: list[list[int]], width: int = 2) -> str:
    """Render a grid as a compact ASCII art block with cell values."""
    lines = []
    for row in grid:
        lines.append(" ".join(str(c).rjust(width) for c in row))
    return "\n".join(lines)


def render_grid_image_base64(grid: list[list[int]], cell_size: int = 30) -> str:
    """Render a grid to a base64-encoded PNG image.

    Returns empty string if matplotlib is not available.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib.colors import to_rgba
    except ImportError:
        return ""

    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    fig_w = cols * cell_size / 72
    fig_h = rows * cell_size / 72

    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")

    for r in range(rows):
        for c in range(cols):
            color = ARC_PALETTE.get(grid[r][c], "#FFFFFF")
            rect = patches.Rectangle(
                (c, r), 1, 1, linewidth=0.5, edgecolor="#333333", facecolor=color
            )
            ax.add_patch(rect)

    plt.tight_layout(pad=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=72, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
