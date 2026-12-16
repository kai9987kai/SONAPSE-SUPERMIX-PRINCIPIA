"""5-seed controlled evaluation of v0.2 architectural innovations (H3_v2, H4_v2, H5_v2)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _run_h3_v2(seeds: list[int]) -> dict:
    torch.set_num_threads(1)
    from evaluation.stats import paired_comparison, summarize_seeds
    from principia.config import PrincipiaConfig
    from principia.architecture import PrincipiaAgent
    from principia.environments.cognitive_tasks import generate_corrupted_recall_dataset
    from training.trainer import evaluate_sequence_classifier, train_sequence_classifier

    X_tr, y_tr, _ = generate_corrupted_recall_dataset(420, n_patterns=12, dim=24, corruption_p=0.30, seed=501)
    X_te, y_te, _ = generate_corrupted_recall_dataset(240, n_patterns=12, dim=24, corruption_p=0.30, seed=602)

    v2_acc, noatt_acc = [], []
    for s in seeds:
        c_v2 = PrincipiaConfig(
            tier="RESEARCH", input_dim=24, hidden_dim=32, output_dim=12, seed=s,
            use_resonance=False, use_oscillators=False, use_attractors=True,
            attractor_slots=24, attractor_steps=2, attractor_blend=0.25, attractor_mode="post_integration",
            use_recursion=False, use_self_model=False, use_homeostasis=True, use_epistemic=False,
        )
        m_v2 = PrincipiaAgent(c_v2)
        train_sequence_classifier(m_v2, X_tr, y_tr, epochs=22, seed=s)
        v2_acc.append(evaluate_sequence_classifier(m_v2, X_te, y_te)["accuracy"])

        c_no = PrincipiaConfig(
            tier="RESEARCH", input_dim=24, hidden_dim=32, output_dim=12, seed=s,
            use_resonance=False, use_oscillators=False, use_attractors=False,
            use_recursion=False, use_self_model=False, use_homeostasis=True, use_epistemic=False,
        )
        m_no = PrincipiaAgent(c_no)
        train_sequence_classifier(m_no, X_tr, y_tr, epochs=22, seed=s)
        noatt_acc.append(evaluate_sequence_classifier(m_no, X_te, y_te)["accuracy"])

    cmp = paired_comparison(v2_acc, noatt_acc)
    supported = cmp["mean_diff"] >= 0.05 and cmp["ci95_low"] > 0.0
    status = "Verified" if supported else ("Negative" if cmp["mean_diff"] < -0.02 else "Inconclusive")
    return {
        "experiment_id": "H3_v2_post_integration_attractor",
        "seeds": seeds,
        "metrics": {"post_integration_attractor": summarize_seeds(v2_acc), "no_attractor": summarize_seeds(noatt_acc)},
        "statistical_uncertainty": cmp,
        "evidence_status": status,
        "hypothesis_supported": supported,
        "reproduction_command": "python -u scripts/run_v02_evolution.py",
    }


def _run_h4_v2(seeds: list[int]) -> dict:
    torch.set_num_threads(1)
    from evaluation.stats import binary_auroc, paired_comparison, summarize_seeds
    from principia.config import PrincipiaConfig
    from principia.architecture import PrincipiaAgent
    from principia.epistemic.reasoner import expected_calibration_error
    from principia.environments.cognitive_tasks import generate_delayed_cue_dataset
    from training.trainer import evaluate_sequence_classifier, train_sequence_classifier

    X_tr, y_tr = generate_delayed_cue_dataset(320, seq_len=10, input_dim=12, seed=701)
    X_te, y_te = generate_delayed_cue_dataset(220, seq_len=10, input_dim=12, seed=802)

    tel_ece, base_ece, tel_auc, base_auc = [], [], [], []
    for s in seeds:
        c_tel = PrincipiaConfig(
            tier="RESEARCH", input_dim=12, hidden_dim=32, output_dim=4, seed=s,
            use_resonance=False, use_oscillators=False, use_attractors=False,
            use_recursion=True, max_recursion_depth=2, use_self_model=True,
            self_model_decoupled=True, use_homeostasis=True, use_epistemic=False,
        )
        m_tel = PrincipiaAgent(c_tel)
        train_sequence_classifier(m_tel, X_tr, y_tr, epochs=20, seed=s)
        ev_t = evaluate_sequence_classifier(m_tel, X_te, y_te)
        cor_t = (ev_t["preds"] == y_te).astype(np.int64)
        tel_ece.append(expected_calibration_error(ev_t["confidences"], cor_t))
        tel_auc.append(binary_auroc(ev_t["confidences"], cor_t))

        c_base = PrincipiaConfig(
            tier="RESEARCH", input_dim=12, hidden_dim=32, output_dim=4, seed=s,
            use_resonance=False, use_oscillators=False, use_attractors=False,
            use_recursion=False, use_self_model=False, use_homeostasis=False, use_epistemic=False,
        )
        m_base = PrincipiaAgent(c_base)
        train_sequence_classifier(m_base, X_tr, y_tr, epochs=20, seed=s)
        ev_b = evaluate_sequence_classifier(m_base, X_te, y_te)
        cor_b = (ev_b["preds"] == y_te).astype(np.int64)
        base_ece.append(expected_calibration_error(ev_b["confidences"], cor_b))
        base_auc.append(binary_auroc(ev_b["confidences"], cor_b))

    cmp_ece = paired_comparison(base_ece, tel_ece)
    cmp_auc = paired_comparison(tel_auc, base_auc)
    rel_drop = cmp_ece["mean_diff"] / max(1e-6, float(np.mean(base_ece)))
    supported = (rel_drop >= 0.20 and cmp_ece["ci95_low"] > 0) or (cmp_auc["mean_diff"] >= 0.04 and cmp_auc["ci95_low"] > 0)
    status = "Verified" if supported else ("Negative" if (cmp_ece["mean_diff"] < 0 and cmp_auc["mean_diff"] < 0) else "Inconclusive")
    return {
        "experiment_id": "H4_v2_decoupled_calibrated_telos",
        "seeds": seeds,
        "metrics": {
            "telos_v2_ece": summarize_seeds(tel_ece),
            "baseline_ece": summarize_seeds(base_ece),
            "telos_v2_auroc": summarize_seeds(tel_auc),
            "baseline_auroc": summarize_seeds(base_auc),
            "relative_ece_reduction": rel_drop,
        },
        "statistical_uncertainty": {"ece_reduction": cmp_ece, "auroc_gain": cmp_auc},
        "evidence_status": status,
        "hypothesis_supported": supported,
        "reproduction_command": "python -u scripts/run_v02_evolution.py",
    }


def _run_h5_v2(seeds: list[int]) -> dict:
    torch.set_num_threads(1)
    from evaluation.stats import paired_comparison, summarize_seeds
    from principia.config import PrincipiaConfig
    from principia.architecture import PrincipiaAgent
    from principia.environments.cognitive_tasks import generate_delayed_cue_dataset
    from training.trainer import evaluate_sequence_classifier, train_sequence_classifier

    X_tr, y_tr = generate_delayed_cue_dataset(300, seq_len=8, input_dim=12, seed=901)
    X_te, y_te = generate_delayed_cue_dataset(200, seq_len=8, input_dim=12, seed=952)

    hom_rec, nohom_rec = [], []
    for s in seeds:
        for flag, bucket in ((True, hom_rec), (False, nohom_rec)):
            cfg = PrincipiaConfig(
                tier="RESEARCH", input_dim=12, hidden_dim=32, output_dim=4, seed=s,
                use_resonance=True, use_oscillators=False, use_attractors=False,
                use_recursion=False, use_self_model=False, use_homeostasis=flag, use_epistemic=False,
            )
            m = PrincipiaAgent(cfg)
            train_sequence_classifier(m, X_tr, y_tr, epochs=18, seed=s, homeo_weight=0.05 if flag else 0.0)
            if flag and m.homeostasis is not None:
                with torch.no_grad():
                    _, info = m.forward_sequence(torch.from_numpy(X_tr[:64]))
                    m.homeostasis.capture_healthy_baseline(info["final_state"].h, m.connectome)
            m.connectome.lesion_edges(0.35, seed=s)
            m.connectome.lesion_neurons(list(range(0, 32, 7)))
            if flag and m.homeostasis is not None:
                with torch.no_grad():
                    _, info = m.forward_sequence(torch.from_numpy(X_tr[:64]))
                    for _ in range(4):
                        m.homeostasis.apply_norm_preserving_recovery(info["final_state"].h, m.connectome, rate=0.35)
            bucket.append(evaluate_sequence_classifier(m, X_te, y_te)["accuracy"])

    cmp = paired_comparison(hom_rec, nohom_rec)
    supported = cmp["mean_diff"] >= 0.05 and cmp["ci95_low"] > 0.0
    status = "Verified" if supported else ("Negative" if cmp["mean_diff"] < -0.02 else "Inconclusive")
    return {
        "experiment_id": "H5_v2_norm_preserving_recovery",
        "seeds": seeds,
        "metrics": {
            "norm_preserving_post_damage": summarize_seeds(hom_rec),
            "unregulated_post_damage": summarize_seeds(nohom_rec),
        },
        "statistical_uncertainty": cmp,
        "evidence_status": status,
        "hypothesis_supported": supported,
        "reproduction_command": "python -u scripts/run_v02_evolution.py",
    }


def _dispatch(name: str, seeds: list[int]) -> tuple[str, dict]:
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    return name, {"H3_v2": _run_h3_v2, "H4_v2": _run_h4_v2, "H5_v2": _run_h5_v2}[name](seeds)


def main() -> None:
    t0 = time.perf_counter()
    seeds = [11, 23, 37, 53, 71]
    from evaluation.registry import append_experiment_record

    summary = json.loads(Path("results/campaign_summary.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(max_workers=3) as ex:
        for k, rec in ex.map(_dispatch, ["H3_v2", "H4_v2", "H5_v2"], [seeds] * 3):
            append_experiment_record(rec)
            summary[k] = rec
            print(f"[{k}] status={rec['evidence_status']} supported={rec['hypothesis_supported']} metrics={rec['metrics']}", flush=True)

    Path("results/campaign_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    from benchmarks.suite import generate_markdown_report
    generate_markdown_report()
    print(f"v0.2 experiments finished in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
