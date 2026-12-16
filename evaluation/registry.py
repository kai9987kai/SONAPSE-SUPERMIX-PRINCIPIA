"""Append-only research-grade experiment registry and four-category memory profiler."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any


VALID_STATUSES = {
    "Verified",
    "Independently reproduced",
    "Preliminary",
    "Negative",
    "Inconclusive",
    "Simulated",
    "Speculative",
    "Planned",
}


def current_git_commit(repo_root: str | Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root or Path(__file__).resolve().parents[1]),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "uncommitted"


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(*arrays: Any) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(memoryview(a))
    return h.hexdigest()


def hardware_profile() -> dict[str, Any]:
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": sys.version.split()[0],
    }


def append_experiment_record(
    record: dict[str, Any],
    registry_path: str | Path = "results/registry.jsonl",
) -> Path:
    status = record.get("evidence_status", "Preliminary")
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid evidence_status {status!r}; must be one of {sorted(VALID_STATUSES)}")
    record.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())
    record.setdefault("architecture_version", "0.1.0")
    record.setdefault("source_commit", current_git_commit())
    record.setdefault("hardware", hardware_profile())

    p = Path(registry_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as fp:
        fp.write(json.dumps(record, sort_keys=True) + "\n")
    return p


def load_registry(registry_path: str | Path = "results/registry.jsonl") -> list[dict[str, Any]]:
    p = Path(registry_path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def query_registry(
    registry_path: str | Path = "results/registry.jsonl",
    status: str | None = None,
    hypothesis: str | None = None,
) -> list[dict[str, Any]]:
    rows = load_registry(registry_path)
    if status:
        rows = [r for r in rows if r.get("evidence_status", "").lower() == status.lower()]
    if hypothesis:
        rows = [r for r in rows if hypothesis.upper() in str(r.get("experiment_id", "")).upper()]
    return rows
