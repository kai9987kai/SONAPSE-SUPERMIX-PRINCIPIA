"""Tests for index.html offline workbench and benchmark report generator."""
import json
from pathlib import Path
from benchmarks.suite import generate_markdown_report


def test_workbench_html_self_contained():
    html_path = Path("index.html")
    assert html_path.exists()
    txt = html_path.read_text(encoding="utf-8")
    # Ensure zero external CDN dependencies (offline-capable)
    assert "http://" not in txt and "https://" not in txt
    for elem_id in ("cvConnectome", "cvPhase", "cvLatent", "cvTelos", "cvGrid", "prncFile", "evFile"):
        assert elem_id in txt


def test_benchmark_report_generator(tmp_path: Path):
    sample = {
        "H1": {
            "experiment_id": "H1_test",
            "evidence_status": "Preliminary",
            "hypothesis_supported": True,
            "metrics": {"acc": 0.9},
            "statistical_uncertainty": {"mean_diff": 0.05, "ci95_low": 0.01, "ci95_high": 0.09, "cohens_d": 1.2, "p_value": 0.01},
        }
    }
    in_p = tmp_path / "summary.json"
    out_p = tmp_path / "report.md"
    in_p.write_text(json.dumps(sample), encoding="utf-8")
    generate_markdown_report(in_p, out_p)
    assert "H1_test" in out_p.read_text(encoding="utf-8")
