"""Python <-> C99 numerical and action parity verification for .prnc v1 models."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np

from principia.runtime.prnc import NumpyPrincipiaRuntime


def find_c99_cli(repo_root: str | Path | None = None) -> Path | None:
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    candidates = [
        root / "runtime" / "c99" / "principia_cli.exe",
        root / "runtime" / "c99" / "principia_cli",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def verify_python_c99_parity(
    prnc_path: str | Path,
    inputs: np.ndarray,
    cli_path: str | Path | None = None,
    atol: float = 2e-4,
) -> dict[str, Any]:
    """Run identical input sequence through NumpyPrincipiaRuntime and C99 principia_cli and compare logits."""
    cli = Path(cli_path) if cli_path else find_c99_cli()
    if cli is None or not cli.exists():
        raise FileNotFoundError("Compiled C99 principia_cli not found")

    rt = NumpyPrincipiaRuntime.from_file(prnc_path)
    h, th = rt.init_state()
    py_logits = []
    py_actions = []
    for step_x in inputs:
        lg, h, th = rt.step(step_x, h, th)
        py_logits.append(lg.copy())
        py_actions.append(int(np.argmax(lg)))

    stdin_text = "\n".join(" ".join(f"{float(v):.8g}" for v in row) for row in inputs) + "\n"
    env = os.environ.copy()
    if os.name == "nt":
        msys_bin = r"C:\msys64\ucrt64\bin"
        if Path(msys_bin).exists():
            env["PATH"] = msys_bin + os.pathsep + env.get("PATH", "")

    proc = subprocess.run(
        [str(cli), str(prnc_path)],
        input=stdin_text,
        text=True,
        capture_output=True,
        check=True,
        env=env,
    )
    lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(lines) == len(inputs), f"Expected {len(inputs)} output lines, got {len(lines)}"

    c_logits = []
    c_actions = []
    for ln in lines:
        parts = ln.split()
        c_actions.append(int(parts[0]))
        c_logits.append(np.array([float(v) for v in parts[1:]], dtype=np.float32))

    py_arr = np.stack(py_logits, axis=0)
    c_arr = np.stack(c_logits, axis=0)
    diffs = np.abs(py_arr - c_arr)
    max_diff = float(np.max(diffs))
    mean_diff = float(np.mean(diffs))
    action_matches = sum(int(a == b) for a, b in zip(py_actions, c_actions))

    return {
        "steps": len(inputs),
        "action_matches": action_matches,
        "action_parity": action_matches / max(1, len(inputs)),
        "max_abs_logit_diff": max_diff,
        "mean_abs_logit_diff": mean_diff,
        "passed": (action_matches == len(inputs)) and (max_diff <= atol),
    }
