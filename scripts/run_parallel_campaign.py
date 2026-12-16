"""Run H1-H8 in parallel CPU worker processes (1 Torch thread per worker) for fast laptop execution."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import torch

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _run_one(hyp: str, seeds: list[int]) -> tuple[str, dict]:
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    torch.set_num_threads(1)
    from experiments.run_campaign import (
        run_h1_resonance_perturbation,
        run_h2_oscillators,
        run_h3_attractor_recall,
        run_h4_telos_calibration,
        run_h5_homeostasis_recovery,
        run_h6_epistemic_objectives,
        run_h7_geometry_comparison,
        run_h8_continual_plasticity,
    )
    fn_map = {
        "H1": run_h1_resonance_perturbation,
        "H2": run_h2_oscillators,
        "H3": run_h3_attractor_recall,
        "H4": run_h4_telos_calibration,
        "H5": run_h5_homeostasis_recovery,
        "H6": run_h6_epistemic_objectives,
        "H7": run_h7_geometry_comparison,
        "H8": run_h8_continual_plasticity,
    }
    return hyp, fn_map[hyp](seeds)


def main() -> None:
    t0 = time.perf_counter()
    seeds = [11, 23, 37, 53, 71]
    hyps = ["H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8"]
    results = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for hyp, rec in ex.map(_run_one, hyps, [seeds] * len(hyps)):
            results[hyp] = rec
            print(f"[{hyp}] status={rec['evidence_status']} supported={rec.get('hypothesis_supported')}", flush=True)
    # Deduplicate/write clean ordered registry from main process
    reg_p = Path("results/registry.jsonl")
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    reg_p.write_text("", encoding="utf-8")
    from evaluation.registry import append_experiment_record
    for hyp in hyps:
        append_experiment_record(results[hyp], reg_p)
    Path("results/h1_h8_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"All H1-H8 finished in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
