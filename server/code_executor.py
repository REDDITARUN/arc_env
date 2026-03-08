"""Sandboxed Python code executor for the ARC Collective environment.

Executes agent-written code in a restricted namespace with numpy available,
capturing stdout/stderr and extracting the `result` variable as the output grid.
"""

from __future__ import annotations

import io
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import dataclass, field
from typing import Any, Optional


FORBIDDEN_PATTERNS = (
    "import os",
    "import subprocess",
    "import shutil",
    "__import__",
    "eval(",
    "exec(",
    "open(",
    "import socket",
    "import http",
)

MAX_OUTPUT_LEN = 4096
TIMEOUT_PLACEHOLDER = "[Code execution: timeout/resource limit would apply in production]"


@dataclass
class CodeResult:
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    result_grid: Optional[list[list[int]]] = None


class ArcCodeExecutor:
    """Execute Python code in a sandboxed namespace.

    The namespace is persistent within an episode so agents can build on
    previous code.  The variable ``result`` is treated as the output grid.
    """

    def __init__(self) -> None:
        self._namespace: dict[str, Any] = {}
        self._setup_namespace()

    def _setup_namespace(self) -> None:
        try:
            import numpy as np
            self._namespace["np"] = np
            self._namespace["numpy"] = np
        except ImportError:
            pass
        import copy, json, math, itertools, collections
        self._namespace.update({
            "copy": copy,
            "json": json,
            "math": math,
            "itertools": itertools,
            "collections": collections,
            "deepcopy": copy.deepcopy,
        })

    def reset(self) -> None:
        self._namespace.clear()
        self._setup_namespace()

    def run(self, code: str) -> CodeResult:
        for pattern in FORBIDDEN_PATTERNS:
            if pattern in code:
                return CodeResult(
                    stderr=f"Blocked: '{pattern}' is not allowed.",
                    exit_code=1,
                )

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()

        try:
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                exec(code, self._namespace)
        except Exception:
            stderr_buf.write(traceback.format_exc())
            return CodeResult(
                stdout=stdout_buf.getvalue()[:MAX_OUTPUT_LEN],
                stderr=stderr_buf.getvalue()[:MAX_OUTPUT_LEN],
                exit_code=1,
            )

        result_grid = None
        if "result" in self._namespace:
            raw = self._namespace["result"]
            result_grid = _coerce_to_grid(raw)

        return CodeResult(
            stdout=stdout_buf.getvalue()[:MAX_OUTPUT_LEN],
            stderr=stderr_buf.getvalue()[:MAX_OUTPUT_LEN],
            exit_code=0,
            result_grid=result_grid,
        )


def _coerce_to_grid(raw: Any) -> Optional[list[list[int]]]:
    """Try to convert arbitrary Python object to list[list[int]]."""
    try:
        import numpy as np
        if isinstance(raw, np.ndarray):
            raw = raw.tolist()
    except ImportError:
        pass

    if not isinstance(raw, (list, tuple)):
        return None
    grid = []
    for row in raw:
        if not isinstance(row, (list, tuple)):
            return None
        grid.append([int(v) for v in row])
    if not grid:
        return None
    width = len(grid[0])
    if not all(len(r) == width for r in grid):
        return None
    return grid
