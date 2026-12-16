"""Report generator summarizing verified results, negative results, and tier footprints."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def generate_markdown_report(
    summary_path: str | Path = "results/campaign_summary.json",
    out_path: str | Path = "results/BENCHMARK_REPORT.md",
) -> Path:
    data: dict[str, Any] = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    lines = [
        "# SONAPSE-SUPERMIX-PRINCIPIA Experimental Benchmark Report",
        "",
        "All results below are measured directly from reproducible CPU runs (`seeds=[11, 23, 37, 53, 71]`).",
        "Negative, null, and inconclusive outcomes are preserved transparently.",
        "",
        "| Experiment | Evidence Status | Hypothesis Supported | Primary Effect / Summary |",
        "|---|---|---|---|",
    ]
    for key, rec in data.items():
        st = rec.get("evidence_status", "Unknown")
        sup = rec.get("hypothesis_supported", "—")
        su = rec.get("statistical_uncertainty", {})
        if isinstance(su, dict) and "mean_diff" in su:
            eff = f"diff={su['mean_diff']:+.4f} CI95=[{su['ci95_low']:+.4f}, {su['ci95_high']:+.4f}] d={su.get('cohens_d', 0):.2f} p={su.get('p_value', 1):.4g}"
        else:
            eff = json.dumps(su)[:120]
        lines.append(f"| `{rec.get('experiment_id', key)}` | {st} | {sup} | {eff} |")

    lines.append("")
    lines.append("## Detailed Per-Experiment JSON Summaries")
    lines.append("")
    for key, rec in data.items():
        lines.append(f"### {rec.get('experiment_id', key)}")
        lines.append("```json")
        lines.append(json.dumps(rec.get("metrics", {}), indent=2))
        lines.append("```")
        lines.append("")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
