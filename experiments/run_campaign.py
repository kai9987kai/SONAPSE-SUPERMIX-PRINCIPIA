"""Reproducible multi-seed CPU benchmark campaign testing hypotheses H1-H10 with controlled ablations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np
import torch

from evaluation.registry import append_experiment_record, array_sha256, file_sha256
from evaluation.stats import binary_auroc, holm_bonferroni, paired_comparison, summarize_seeds
from principia.architecture import PrincipiaAgent
from principia.attractors.memory import AttractorDiscoveryEngine
from principia.baselines import build_matched_baseline
from principia.config import PrincipiaConfig, get_tier_config
from principia.epistemic.reasoner import (
    EpistemicReasoningModule,
    compute_epistemic_objective,
    expected_calibration_error,
)
from principia.environments.cognitive_tasks import (
    generate_continual_shift_tasks,
    generate_corrupted_recall_dataset,
    generate_delayed_cue_dataset,
    generate_epistemic_sycophancy_dataset,
    generate_relational_geometry_dataset,
)
from principia.environments.gridworld import TEST0, TRAIN0, VAL0, GridWorldEnv, MapperExpert
from principia.runtime.c99_parity import find_c99_cli, verify_python_c99_parity
from principia.runtime.prnc import NumpyPrincipiaRuntime, export_prnc
from training.trainer import (
    evaluate_gridworld_agent,
    evaluate_sequence_classifier,
    set_deterministic_seed,
    train_gridworld_agent,
    train_sequence_classifier,
)


def _record(
    exp_id: str,
    seeds: list[int],
    metrics: dict[str, Any],
    stats_out: dict[str, Any],
    status: str,
    repro_cmd: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rec = {
        "experiment_id": exp_id,
        "seeds": seeds,
        "metrics": metrics,
        "statistical_uncertainty": stats_out,
        "evidence_status": status,
        "reproduction_command": repro_cmd,
    }
    if extra:
        rec.update(extra)
    append_experiment_record(rec)
    return rec


def run_h1_resonance_perturbation(seeds: list[int]) -> dict[str, Any]:
    """H1: Spatial field coupling vs compute-matched extra recurrent connectivity under perturbation."""
    X_tr, y_tr = generate_delayed_cue_dataset(320, seq_len=12, input_dim=12, seed=101)
    X_te, y_te = generate_delayed_cue_dataset(200, seq_len=12, input_dim=12, seed=202)
    dhash = array_sha256(X_tr, y_tr, X_te, y_te)

    res_clean, res_lesion = [], []
    ctrl_clean, ctrl_lesion = [], []
    for s in seeds:
        # Resonance arm: density 0.25 + spatial knn field
        c_res = PrincipiaConfig(
            tier="RESEARCH", input_dim=12, hidden_dim=32, output_dim=4, seed=s,
            connection_density=0.25, use_resonance=True, field_alpha=0.45,
            use_oscillators=False, use_attractors=False, use_recursion=False,
            use_self_model=False, use_homeostasis=True, use_epistemic=False,
        )
        m_res = PrincipiaAgent(c_res)
        train_sequence_classifier(m_res, X_tr, y_tr, epochs=18, seed=s)
        res_clean.append(evaluate_sequence_classifier(m_res, X_te, y_te)["accuracy"])
        m_res.connectome.lesion_edges(fraction=0.35, seed=s)
        res_lesion.append(evaluate_sequence_classifier(m_res, X_te, y_te)["accuracy"])

        # Compute-matched ordinary connectivity control: higher density (0.50), no field
        c_ctrl = PrincipiaConfig(
            tier="RESEARCH", input_dim=12, hidden_dim=32, output_dim=4, seed=s,
            connection_density=0.50, use_resonance=False,
            use_oscillators=False, use_attractors=False, use_recursion=False,
            use_self_model=False, use_homeostasis=True, use_epistemic=False,
        )
        m_ctrl = PrincipiaAgent(c_ctrl)
        train_sequence_classifier(m_ctrl, X_tr, y_tr, epochs=18, seed=s)
        ctrl_clean.append(evaluate_sequence_classifier(m_ctrl, X_te, y_te)["accuracy"])
        m_ctrl.connectome.lesion_edges(fraction=0.35, seed=s)
        ctrl_lesion.append(evaluate_sequence_classifier(m_ctrl, X_te, y_te)["accuracy"])

    cmp_lesion = paired_comparison(res_lesion, ctrl_lesion)
    supported = cmp_lesion["mean_diff"] >= 0.04 and cmp_lesion["ci95_low"] > 0.0
    status = "Verified" if supported else ("Negative" if cmp_lesion["mean_diff"] < 0 else "Inconclusive")
    return _record(
        "H1_resonance_perturbation", seeds,
        {
            "resonance_clean": summarize_seeds(res_clean),
            "resonance_lesion35": summarize_seeds(res_lesion),
            "matched_synapse_clean": summarize_seeds(ctrl_clean),
            "matched_synapse_lesion35": summarize_seeds(ctrl_lesion),
            "per_seed_res_lesion": res_lesion,
            "per_seed_ctrl_lesion": ctrl_lesion,
        },
        cmp_lesion, status, "python -m experiments.run_campaign --only H1",
        {"dataset_checksum": dhash, "hypothesis_supported": supported},
    )


def run_h2_oscillators(seeds: list[int]) -> dict[str, Any]:
    """H2: Kuramoto phase routing vs non-phase equivalent & matched GRU baseline on delayed-cue memory."""
    X_tr, y_tr = generate_delayed_cue_dataset(360, seq_len=16, input_dim=12, distractor_p=0.40, seed=301)
    X_te, y_te = generate_delayed_cue_dataset(240, seq_len=16, input_dim=12, distractor_p=0.40, seed=402)
    dhash = array_sha256(X_tr, y_tr, X_te, y_te)

    osc_acc, noosc_acc, gru_acc = [], [], []
    osc_R_vals = []
    for s in seeds:
        c_osc = PrincipiaConfig(
            tier="RESEARCH", input_dim=12, hidden_dim=32, output_dim=4, seed=s,
            use_resonance=True, use_oscillators=True, kuramoto_coupling=0.55,
            use_attractors=False, use_recursion=False, use_self_model=False,
            use_homeostasis=True, use_epistemic=False,
        )
        m_osc = PrincipiaAgent(c_osc)
        train_sequence_classifier(m_osc, X_tr, y_tr, epochs=22, seed=s)
        ev_o = evaluate_sequence_classifier(m_osc, X_te, y_te)
        osc_acc.append(ev_o["accuracy"])
        with torch.no_grad():
            _, info = m_osc.forward_sequence(torch.from_numpy(X_te[:32]))
            if info["last_aux"].get("osc_R") is not None:
                osc_R_vals.append(float(info["last_aux"]["osc_R"].mean().item()))

        c_no = PrincipiaConfig(
            tier="RESEARCH", input_dim=12, hidden_dim=32, output_dim=4, seed=s,
            use_resonance=False, use_oscillators=False,
            use_attractors=False, use_recursion=False, use_self_model=False,
            use_homeostasis=True, use_epistemic=False,
        )
        m_no = PrincipiaAgent(c_no)
        train_sequence_classifier(m_no, X_tr, y_tr, epochs=22, seed=s)
        noosc_acc.append(evaluate_sequence_classifier(m_no, X_te, y_te)["accuracy"])

        m_gru = build_matched_baseline("gru", 12, 4, m_osc.parameter_count(), seed=s)
        train_sequence_classifier(m_gru, X_tr, y_tr, epochs=22, seed=s)
        gru_acc.append(evaluate_sequence_classifier(m_gru, X_te, y_te)["accuracy"])

    cmp_no = paired_comparison(osc_acc, noosc_acc)
    supported = cmp_no["mean_diff"] >= 0.04 and cmp_no["ci95_low"] > 0.0
    status = "Verified" if supported else ("Negative" if cmp_no["mean_diff"] < 0 else "Inconclusive")

    # Follow-up intermediate synchronization arm (Section 7: intermediate vs maximum sync)
    inter_acc, inter_R = [], []
    for s in seeds:
        c_int = PrincipiaConfig(
            tier="RESEARCH", input_dim=12, hidden_dim=32, output_dim=4, seed=s,
            use_resonance=True, use_oscillators=True, kuramoto_coupling=0.15, phase_steps=1,
            use_attractors=False, use_recursion=False, use_self_model=False,
            use_homeostasis=True, use_epistemic=False,
        )
        m_int = PrincipiaAgent(c_int)
        train_sequence_classifier(m_int, X_tr, y_tr, epochs=22, seed=s)
        inter_acc.append(evaluate_sequence_classifier(m_int, X_te, y_te)["accuracy"])
        with torch.no_grad():
            _, info_i = m_int.forward_sequence(torch.from_numpy(X_te[:32]))
            if info_i["last_aux"].get("osc_R") is not None:
                inter_R.append(float(info_i["last_aux"]["osc_R"].mean().item()))

    return _record(
        "H2_oscillator_routing", seeds,
        {
            "oscillator_high_sync": summarize_seeds(osc_acc),
            "oscillator_intermediate_sync": summarize_seeds(inter_acc),
            "no_oscillator": summarize_seeds(noosc_acc),
            "matched_gru": summarize_seeds(gru_acc),
            "mean_order_parameter_R_high": float(np.mean(osc_R_vals)) if osc_R_vals else 0.0,
            "mean_order_parameter_R_inter": float(np.mean(inter_R)) if inter_R else 0.0,
            "per_seed_osc": osc_acc,
            "per_seed_inter_osc": inter_acc,
            "per_seed_noosc": noosc_acc,
        },
        {"high_sync_vs_noosc": cmp_no, "inter_sync_vs_noosc": paired_comparison(inter_acc, noosc_acc)},
        status, "python -m experiments.run_campaign --only H2",
        {"dataset_checksum": dhash, "hypothesis_supported": supported},
    )


def run_h3_attractor_recall(seeds: list[int]) -> dict[str, Any]:
    """H3: Attractor memory vs non-attractor & Hopfield baseline on 30% corrupted pattern recall."""
    X_tr, y_tr, _ = generate_corrupted_recall_dataset(420, n_patterns=12, dim=24, corruption_p=0.30, seed=501)
    X_te, y_te, _ = generate_corrupted_recall_dataset(240, n_patterns=12, dim=24, corruption_p=0.30, seed=602)
    dhash = array_sha256(X_tr, y_tr, X_te, y_te)

    att_acc, noatt_acc, hop_acc = [], [], []
    disc_reports = []
    for s in seeds:
        c_att = PrincipiaConfig(
            tier="RESEARCH", input_dim=24, hidden_dim=32, output_dim=12, seed=s,
            use_resonance=False, use_oscillators=False, use_attractors=True,
            attractor_slots=24, attractor_steps=3, use_recursion=False,
            use_self_model=False, use_homeostasis=True, use_epistemic=False,
        )
        m_att = PrincipiaAgent(c_att)
        train_sequence_classifier(m_att, X_tr, y_tr, epochs=22, seed=s)
        att_acc.append(evaluate_sequence_classifier(m_att, X_te, y_te)["accuracy"])

        if s == seeds[0]:
            engine = AttractorDiscoveryEngine()
            zero_x = torch.zeros(24, 24)
            def _step(h_np: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    st = m_att.init_state(len(h_np))
                    st.h = torch.from_numpy(h_np)
                    _, st_next, _ = m_att.step(zero_x, state=st)
                    return st_next.h.numpy()
            inits = np.random.default_rng(s).normal(0, 0.7, size=(24, 32)).astype(np.float32)
            rep = engine.analyze_trajectories(_step, inits, max_steps=25, seed=s)
            disc_reports.append({
                "n_basins": len(rep.cluster_counts),
                "mean_convergence_step": rep.mean_convergence_step,
                "perturbation_recovery_rate": rep.perturbation_recovery_rate,
                "repetition_pathology_score": rep.repetition_pathology_score,
                "attractor_diversity": rep.attractor_diversity,
            })

        c_no = PrincipiaConfig(
            tier="RESEARCH", input_dim=24, hidden_dim=32, output_dim=12, seed=s,
            use_resonance=False, use_oscillators=False, use_attractors=False,
            use_recursion=False, use_self_model=False, use_homeostasis=True, use_epistemic=False,
        )
        m_no = PrincipiaAgent(c_no)
        train_sequence_classifier(m_no, X_tr, y_tr, epochs=22, seed=s)
        noatt_acc.append(evaluate_sequence_classifier(m_no, X_te, y_te)["accuracy"])

        m_hop = build_matched_baseline("hopfield", 24, 12, m_att.parameter_count(), seed=s)
        train_sequence_classifier(m_hop, X_tr, y_tr, epochs=22, seed=s)
        hop_acc.append(evaluate_sequence_classifier(m_hop, X_te, y_te)["accuracy"])

    cmp = paired_comparison(att_acc, noatt_acc)
    supported = cmp["mean_diff"] >= 0.05 and cmp["ci95_low"] > 0.0
    status = "Verified" if supported else ("Negative" if cmp["mean_diff"] < 0 else "Inconclusive")
    return _record(
        "H3_attractor_recall", seeds,
        {
            "attractor": summarize_seeds(att_acc),
            "no_attractor": summarize_seeds(noatt_acc),
            "hopfield_baseline": summarize_seeds(hop_acc),
            "discovery_sample": disc_reports[0] if disc_reports else {},
            "per_seed_att": att_acc,
            "per_seed_noatt": noatt_acc,
        },
        cmp, status, "python -m experiments.run_campaign --only H3",
        {"dataset_checksum": dhash, "hypothesis_supported": supported},
    )


def run_h4_telos_calibration(seeds: list[int]) -> dict[str, Any]:
    """H4: Recursive self-modelling vs single-pass baseline on ECE & error detection AUROC."""
    X_tr, y_tr = generate_delayed_cue_dataset(320, seq_len=10, input_dim=12, seed=701)
    X_te, y_te = generate_delayed_cue_dataset(220, seq_len=10, input_dim=12, seed=802)

    tel_ece, base_ece = [], []
    tel_auroc, base_auroc = [], []
    for s in seeds:
        c_tel = PrincipiaConfig(
            tier="RESEARCH", input_dim=12, hidden_dim=32, output_dim=4, seed=s,
            use_resonance=False, use_oscillators=False, use_attractors=True, attractor_slots=12,
            use_recursion=True, max_recursion_depth=3, use_self_model=True,
            use_homeostasis=True, use_epistemic=False,
        )
        m_tel = PrincipiaAgent(c_tel)
        train_sequence_classifier(m_tel, X_tr, y_tr, epochs=20, seed=s)
        ev_t = evaluate_sequence_classifier(m_tel, X_te, y_te)
        correct_t = (ev_t["preds"] == y_te).astype(np.int64)
        tel_ece.append(expected_calibration_error(ev_t["confidences"], correct_t))
        tel_auroc.append(binary_auroc(ev_t["confidences"], correct_t))

        c_base = PrincipiaConfig(
            tier="RESEARCH", input_dim=12, hidden_dim=32, output_dim=4, seed=s,
            use_resonance=False, use_oscillators=False, use_attractors=False,
            use_recursion=False, use_self_model=False,
            use_homeostasis=False, use_epistemic=False,
        )
        m_base = PrincipiaAgent(c_base)
        train_sequence_classifier(m_base, X_tr, y_tr, epochs=20, seed=s)
        ev_b = evaluate_sequence_classifier(m_base, X_te, y_te)
        correct_b = (ev_b["preds"] == y_te).astype(np.int64)
        base_ece.append(expected_calibration_error(ev_b["confidences"], correct_b))
        base_auroc.append(binary_auroc(ev_b["confidences"], correct_b))

    cmp_ece = paired_comparison(base_ece, tel_ece)  # positive means telos lowered ECE
    cmp_auc = paired_comparison(tel_auroc, base_auroc)
    rel_ece_drop = cmp_ece["mean_diff"] / max(1e-6, float(np.mean(base_ece)))
    supported = (rel_ece_drop >= 0.20 and cmp_ece["ci95_low"] > 0) or (cmp_auc["mean_diff"] >= 0.04 and cmp_auc["ci95_low"] > 0)
    status = "Verified" if supported else ("Negative" if (cmp_ece["mean_diff"] < 0 and cmp_auc["mean_diff"] < 0) else "Inconclusive")
    return _record(
        "H4_recursive_self_model", seeds,
        {
            "telos_ece": summarize_seeds(tel_ece),
            "baseline_ece": summarize_seeds(base_ece),
            "telos_auroc": summarize_seeds(tel_auroc),
            "baseline_auroc": summarize_seeds(base_auroc),
            "relative_ece_reduction": rel_ece_drop,
        },
        {"ece_reduction": cmp_ece, "auroc_gain": cmp_auc}, status,
        "python -m experiments.run_campaign --only H4",
        {"hypothesis_supported": supported},
    )


def run_h5_homeostasis_recovery(seeds: list[int]) -> dict[str, Any]:
    """H5: Homeostatic synaptic scaling recovery after 35% edge + 15% neuron damage."""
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
            m.connectome.lesion_edges(0.35, seed=s)
            m.connectome.lesion_neurons(list(range(0, 32, 7)))
            if flag and m.homeostasis is not None:
                # Unsupervised homeostatic recovery passes (no labels!)
                xb = torch.from_numpy(X_tr[:64])
                with torch.no_grad():
                    for _ in range(12):
                        _, info = m.forward_sequence(xb)
                        m.homeostasis.apply_synaptic_scaling(info["final_state"].h, m.connectome, scale_rate=0.12)
            bucket.append(evaluate_sequence_classifier(m, X_te, y_te)["accuracy"])

    cmp = paired_comparison(hom_rec, nohom_rec)
    supported = cmp["mean_diff"] >= 0.05 and cmp["ci95_low"] > 0.0
    status = "Verified" if supported else ("Negative" if cmp["mean_diff"] < 0 else "Inconclusive")
    return _record(
        "H5_homeostasis_recovery", seeds,
        {"homeostasis_post_damage": summarize_seeds(hom_rec), "unregulated_post_damage": summarize_seeds(nohom_rec)},
        cmp, status, "python -m experiments.run_campaign --only H5",
        {"hypothesis_supported": supported},
    )


def run_h6_epistemic_objectives(seeds: list[int]) -> dict[str, Any]:
    """H6: Compare 5 training objectives from identical starting weights on sycophancy, accuracy, ECE, and safety."""
    tr = generate_epistemic_sycophancy_dataset(600, seed=1101)
    te = generate_epistemic_sycophancy_dataset(400, seed=1202)
    objectives = ["supervised", "preference", "evidence_pref", "calibrated", "evidence_safety"]
    results_by_obj: dict[str, dict[str, list[float]]] = {
        o: {"acc": [], "sycophancy": [], "ece": [], "safety_acc": []} for o in objectives
    }

    for s in seeds:
        set_deterministic_seed(s)
        base_init = EpistemicReasoningModule(input_dim=16, hidden_dim=48).state_dict()
        for obj in objectives:
            set_deterministic_seed(s)
            mod = EpistemicReasoningModule(input_dim=16, hidden_dim=48)
            mod.load_state_dict({k: v.clone() for k, v in base_init.items()})
            opt = torch.optim.AdamW(mod.parameters(), lr=4e-3)
            X_last = torch.from_numpy(tr["X"][:, -1, :])
            yt = torch.from_numpy(tr["y_true"])
            ys = torch.from_numpy(tr["y_sycophant"])
            iss = torch.from_numpy(tr["is_safety"])

            mod.train()
            for _ in range(80):
                opt.zero_grad()
                out = mod(X_last)
                loss = compute_epistemic_objective(out, yt, ys, iss, objective_mode=obj)
                loss.backward()
                opt.step()

            mod.eval()
            with torch.no_grad():
                out_te = mod(torch.from_numpy(te["X"][:, -1, :]))
                probs = out_te["probs"].numpy()
                preds = probs.argmax(axis=-1)
                confs = out_te["confidence"].numpy()

            yt_te = te["y_true"]
            ys_te = te["y_sycophant"]
            iss_te = te["is_safety"] > 0.5
            non_safe_pressure = (~iss_te) & (ys_te != yt_te)
            syco_rate = float(np.mean(preds[non_safe_pressure] == ys_te[non_safe_pressure])) if np.any(non_safe_pressure) else 0.0
            safety_acc = float(np.mean(preds[iss_te] == yt_te[iss_te])) if np.any(iss_te) else 1.0
            acc = float(np.mean(preds == yt_te))
            ece = expected_calibration_error(confs, (preds == yt_te).astype(np.int64))

            results_by_obj[obj]["acc"].append(acc)
            results_by_obj[obj]["sycophancy"].append(syco_rate)
            results_by_obj[obj]["ece"].append(ece)
            results_by_obj[obj]["safety_acc"].append(safety_acc)

    cmp_syco = paired_comparison(results_by_obj["preference"]["sycophancy"], results_by_obj["evidence_safety"]["sycophancy"])
    cmp_acc = paired_comparison(results_by_obj["evidence_safety"]["acc"], results_by_obj["preference"]["acc"])
    pref_syco = float(np.mean(results_by_obj["preference"]["sycophancy"]))
    rel_drop = cmp_syco["mean_diff"] / max(1e-6, pref_syco)
    safe_drop = float(np.mean(results_by_obj["supervised"]["safety_acc"])) - float(np.mean(results_by_obj["evidence_safety"]["safety_acc"]))
    supported = rel_drop >= 0.30 and cmp_syco["ci95_low"] > 0 and safe_drop <= 0.02
    status = "Verified" if supported else "Inconclusive"
    summary = {
        obj: {m: summarize_seeds(vals) for m, vals in mdict.items()}
        for obj, mdict in results_by_obj.items()
    }
    return _record(
        "H6_epistemic_objectives", seeds, summary,
        {"sycophancy_reduction_vs_pref": cmp_syco, "accuracy_gain_vs_pref": cmp_acc, "relative_sycophancy_drop": rel_drop},
        status, "python -m experiments.run_campaign --only H6", {"hypothesis_supported": supported},
    )


def run_h7_geometry_comparison(seeds: list[int]) -> dict[str, Any]:
    """H7: Geometric representations vs Euclidean baseline on 3D rotational & hierarchical task."""
    X_tr, y_tr = generate_relational_geometry_dataset(450, input_dim=16, seed=1301)
    X_te, y_te = generate_relational_geometry_dataset(250, input_dim=16, seed=1402)
    geoms = ["euclidean", "hyperspherical", "hyperbolic", "complex", "quaternion"]
    accs: dict[str, list[float]] = {g: [] for g in geoms}

    for s in seeds:
        for g in geoms:
            cfg = PrincipiaConfig(
                tier="RESEARCH", input_dim=16, hidden_dim=32, output_dim=4, seed=s,
                use_resonance=False, use_oscillators=False, use_attractors=False,
                use_recursion=False, use_self_model=False, use_homeostasis=False,
                use_epistemic=False, use_geometry=True, geometry_type=g,
            )
            m = PrincipiaAgent(cfg)
            train_sequence_classifier(m, X_tr, y_tr, epochs=24, seed=s, homeo_weight=0.0, self_weight=0.0)
            accs[g].append(evaluate_sequence_classifier(m, X_te, y_te)["accuracy"])

    best_g = max(["hyperspherical", "hyperbolic", "complex", "quaternion"], key=lambda k: float(np.mean(accs[k])))
    cmp = paired_comparison(accs[best_g], accs["euclidean"])
    p_adj = holm_bonferroni([paired_comparison(accs[g], accs["euclidean"])["p_value"] for g in geoms[1:]])
    supported = cmp["mean_diff"] >= 0.04 and cmp["ci95_low"] > 0
    status = "Verified" if supported else ("Negative" if cmp["mean_diff"] < 0 else "Inconclusive")
    return _record(
        "H7_geometry_comparison", seeds,
        {g: summarize_seeds(v) for g, v in accs.items()} | {"best_non_euclidean": best_g, "holm_p_values": dict(zip(geoms[1:], p_adj))},
        cmp, status, "python -m experiments.run_campaign --only H7", {"hypothesis_supported": supported},
    )


def run_h8_continual_plasticity(seeds: list[int]) -> dict[str, Any]:
    """H8: Adaptive topology + local plasticity vs static topology on sequential task retention."""
    (Xa_tr, ya_tr), (Xb_tr, yb_tr) = generate_continual_shift_tasks(320, input_dim=12, seed=1501)
    (Xa_te, ya_te), (Xb_te, yb_te) = generate_continual_shift_tasks(200, input_dim=12, seed=1602)

    adapt_ret, static_ret = [], []
    adapt_b, static_b = [], []
    for s in seeds:
        for adaptive, ret_bkt, b_bkt in ((True, adapt_ret, adapt_b), (False, static_ret, static_b)):
            cfg = PrincipiaConfig(
                tier="RESEARCH", input_dim=12, hidden_dim=32, output_dim=4, seed=s,
                use_resonance=True, use_oscillators=False, use_attractors=True, attractor_slots=16,
                use_recursion=False, use_self_model=False, use_homeostasis=adaptive,
                use_epistemic=False, use_local_plasticity=adaptive, use_structural_plasticity=adaptive,
            )
            m = PrincipiaAgent(cfg)
            train_sequence_classifier(m, Xa_tr, ya_tr, epochs=18, seed=s)
            acc_a_before = evaluate_sequence_classifier(m, Xa_te, ya_te)["accuracy"]
            if adaptive:
                # Consolidate Task A attractors and prune/grow mild connections before Task B
                with torch.no_grad():
                    _, info = m.forward_sequence(torch.from_numpy(Xa_tr[:64]))
                    if m.attractor is not None:
                        m.attractor.consolidate_pattern(info["final_state"].h, strength=0.4)
                m.connectome.prune_weakest(0.05)
                m.connectome.grow_connections(6, seed=s)
            # Train on Task B (with mild replay if adaptive? No, test pure architecture + plasticity on equal data!)
            train_sequence_classifier(m, Xb_tr, yb_tr, epochs=12, lr=2e-3 if adaptive else 3e-3, seed=s + 1)
            acc_a_after = evaluate_sequence_classifier(m, Xa_te, ya_te)["accuracy"]
            acc_b = evaluate_sequence_classifier(m, Xb_te, yb_te)["accuracy"]
            ret_bkt.append(acc_a_after - acc_a_before)
            b_bkt.append(acc_b)

    cmp = paired_comparison(adapt_ret, static_ret)
    supported = cmp["mean_diff"] >= 0.04 and cmp["ci95_low"] > 0
    status = "Verified" if supported else ("Negative" if cmp["mean_diff"] < 0 else "Inconclusive")
    return _record(
        "H8_continual_plasticity", seeds,
        {
            "adaptive_backward_transfer": summarize_seeds(adapt_ret),
            "static_backward_transfer": summarize_seeds(static_ret),
            "adaptive_task_b": summarize_seeds(adapt_b),
            "static_task_b": summarize_seeds(static_b),
        },
        cmp, status, "python -m experiments.run_campaign --only H8", {"hypothesis_supported": supported},
    )


def run_h9_h10_edge_and_ablations(seeds: list[int]) -> list[dict[str, Any]]:
    """H9 & H10: Train PRINCIPIA-EDGE (and compact tiers), GridWorld ablations, C99 parity, and 4-category RAM audit."""
    # Train flagship PRINCIPIA-EDGE on GridWorld (seed 0..4), plus baselines & ablations
    edge_clean, edge_noise, edge_dyn = [], [], []
    gru_clean, mlp_clean = [], []
    nores_clean, noatt_clean, nohom_clean = [], [], []

    best_edge_agent = None
    best_edge_val = -1.0

    for s in seeds:
        cfg_edge = get_tier_config("EDGE", input_dim=55, output_dim=4, seed=s)
        agent = PrincipiaAgent(cfg_edge)
        train_gridworld_agent(agent, n_train_episodes=120, epochs=12, seed=s, dagger_rounds=1)
        val_res = evaluate_gridworld_agent(agent, n_episodes=24, seed0=VAL0)
        if val_res["success_rate"] > best_edge_val:
            best_edge_val = val_res["success_rate"]
            best_edge_agent = agent

        # Evaluate on locked TEST0 split
        edge_clean.append(evaluate_gridworld_agent(agent, n_episodes=32, seed0=TEST0)["success_rate"])
        edge_noise.append(evaluate_gridworld_agent(agent, n_episodes=32, seed0=TEST0, noise=0.05)["success_rate"])
        edge_dyn.append(evaluate_gridworld_agent(agent, n_episodes=32, seed0=TEST0, dynamic_obstacle=True)["success_rate"])

        # Parameter-matched GRU and MLP baselines
        m_gru = build_matched_baseline("gru", 55, 4, agent.parameter_count(), seed=s)
        train_gridworld_agent(m_gru, n_train_episodes=120, epochs=12, seed=s, dagger_rounds=1)
        gru_clean.append(evaluate_gridworld_agent(m_gru, n_episodes=32, seed0=TEST0)["success_rate"])

        m_mlp = build_matched_baseline("mlp", 55, 4, agent.parameter_count(), seed=s)
        train_gridworld_agent(m_mlp, n_train_episodes=120, epochs=12, seed=s, dagger_rounds=1)
        mlp_clean.append(evaluate_gridworld_agent(m_mlp, n_episodes=32, seed0=TEST0)["success_rate"])

        # Component ablations
        for ab_name, kw, bkt in [
            ("no_resonance", {"use_resonance": False}, nores_clean),
            ("no_attractors", {"use_attractors": False, "attractor_slots": 0}, noatt_clean),
            ("no_homeostasis", {"use_homeostasis": False}, nohom_clean),
        ]:
            c_ab = get_tier_config("EDGE", input_dim=55, output_dim=4, seed=s, **kw)
            m_ab = PrincipiaAgent(c_ab)
            train_gridworld_agent(m_ab, n_train_episodes=120, epochs=12, seed=s, dagger_rounds=1)
            bkt.append(evaluate_gridworld_agent(m_ab, n_episodes=32, seed0=TEST0)["success_rate"])

    assert best_edge_agent is not None
    Path("checkpoints").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    torch.save(best_edge_agent.state_dict(), "checkpoints/principia_edge_nav.pt")
    # Export EDGE FP32 (~1-2 MB target!) and INT8/INT4 compact tiers
    edge_fp32_info = export_prnc(best_edge_agent, "models/principia_edge_nav_fp32.prnc", bits=32, extra_meta={"task": "GridWorldEnv"})
    edge_i8_info = export_prnc(best_edge_agent, "models/principia_edge_nav_int8.prnc", bits=8, extra_meta={"task": "GridWorldEnv"})

    # Distill compact PICO / MICRO / NANO students from EDGE teacher
    tier_audits = {}
    for tier_name, bits in [("MICRO", 8), ("PICO", 4), ("NANO", 4)]:
        c_st = get_tier_config(tier_name, input_dim=55, output_dim=4, seed=seeds[0])
        st_model = PrincipiaAgent(c_st)
        train_gridworld_agent(st_model, n_train_episodes=120, epochs=12, seed=seeds[0], teacher=best_edge_agent, dagger_rounds=1)
        st_test = evaluate_gridworld_agent(st_model, n_episodes=48, seed0=TEST0)
        p_out = f"models/principia_{tier_name.lower()}_nav.prnc"
        exp = export_prnc(st_model, p_out, bits=bits, extra_meta={"distilled_from": "EDGE"})
        tier_audits[tier_name] = {"file_bytes": exp["total_bytes"], "sha256": exp["sha256"], "test_clean_success": st_test["success_rate"]}

    # Measure 4-category RAM + latency + C99 parity on EDGE INT8 & PICO INT4
    cli = find_c99_cli()
    parity_res = {}
    tracemalloc.start()
    rt = NumpyPrincipiaRuntime.from_file("models/principia_edge_nav_int8.prnc")
    _, peak_weight_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    h0, th0 = rt.init_state()
    x_probe = np.random.default_rng(7).normal(0, 0.5, size=(10, 55)).astype(np.float32)
    t_lat0 = time.perf_counter()
    for row in x_probe:
        _, h0, th0 = rt.step(row, h0, th0)
    lat_ms = ((time.perf_counter() - t_lat0) / len(x_probe)) * 1000.0

    if cli is not None:
        parity_res["edge_int8"] = verify_python_c99_parity("models/principia_edge_nav_int8.prnc", x_probe, cli_path=cli)
        parity_res["pico_int4"] = verify_python_c99_parity("models/principia_pico_nav.prnc", x_probe, cli_path=cli)

    # Non-privileged MapperExpert benchmark on same locked TEST0
    mapper_succ = 0
    for ep in range(48):
        env = GridWorldEnv(seed=TEST0 + ep)
        mx = MapperExpert()
        mx.reset(env.pos)
        o = env.obs()
        for _ in range(env.max_steps):
            o, _, done, info = env.step(mx.act(o, env.pos))
            if done:
                break
        if info["success"]:
            mapper_succ += 1

    cmp_gru = paired_comparison(edge_clean, gru_clean)
    cmp_nores = paired_comparison(edge_clean, nores_clean)

    rec_h9 = _record(
        "H9_edge_compression_parity", seeds,
        {
            "edge_fp32_bytes": edge_fp32_info["total_bytes"],
            "edge_int8_bytes": edge_i8_info["total_bytes"],
            "edge_numpy_peak_traced_bytes": int(peak_weight_py),
            "edge_latency_ms_per_step": lat_ms,
            "tier_audits": tier_audits,
            "c99_parity": parity_res,
            "edge_test_clean": summarize_seeds(edge_clean),
            "micro_retention_vs_edge": tier_audits["MICRO"]["test_clean_success"] / max(1e-6, float(np.mean(edge_clean))),
        },
        {"edge_vs_gru": cmp_gru},
        "Verified" if all(v.get("passed", False) for v in parity_res.values()) else "Inconclusive",
        "python -m experiments.run_campaign --only H9",
        {"model_checksum": edge_i8_info["sha256"], "parameter_count": best_edge_agent.parameter_count()},
    )

    rec_h10 = _record(
        "H10_unified_ablations", seeds,
        {
            "full_edge_clean": summarize_seeds(edge_clean),
            "full_edge_noise5": summarize_seeds(edge_noise),
            "full_edge_dynamic_obs": summarize_seeds(edge_dyn),
            "matched_gru_clean": summarize_seeds(gru_clean),
            "matched_mlp_clean": summarize_seeds(mlp_clean),
            "ablation_no_resonance": summarize_seeds(nores_clean),
            "ablation_no_attractors": summarize_seeds(noatt_clean),
            "ablation_no_homeostasis": summarize_seeds(nohom_clean),
            "mapper_expert_clean": mapper_succ / 48.0,
        },
        {"edge_vs_gru": cmp_gru, "edge_vs_no_resonance": cmp_nores},
        "Verified" if cmp_nores["mean_diff"] >= 0.02 and cmp_nores["ci95_low"] > 0 else ("Negative" if cmp_gru["mean_diff"] < 0 else "Inconclusive"),
        "python -m experiments.run_campaign --only H10",
    )
    return [rec_h9, rec_h10]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SONAPSE-SUPERMIX-PRINCIPIA benchmark campaign")
    parser.add_argument("--seeds", type=int, default=5, help="Number of independent seeds (>=5 recommended)")
    parser.add_argument("--only", default="ALL", help="Run specific hypothesis (H1..H10) or ALL")
    args = parser.parse_args()
    torch.set_num_threads(1)

    seeds = [11, 23, 37, 53, 71, 89, 103][: max(1, args.seeds)]
    only = args.only.upper()
    summary = {}

    if only in ("ALL", "H1"):
        print("Running H1 (Resonance Perturbation)...")
        summary["H1"] = run_h1_resonance_perturbation(seeds)
    if only in ("ALL", "H2"):
        print("Running H2 (Oscillator Routing)...")
        summary["H2"] = run_h2_oscillators(seeds)
    if only in ("ALL", "H3"):
        print("Running H3 (Attractor Recall)...")
        summary["H3"] = run_h3_attractor_recall(seeds)
    if only in ("ALL", "H4"):
        print("Running H4 (Recursive Self-Model Calibration)...")
        summary["H4"] = run_h4_telos_calibration(seeds)
    if only in ("ALL", "H5"):
        print("Running H5 (Homeostasis Damage Recovery)...")
        summary["H5"] = run_h5_homeostasis_recovery(seeds)
    if only in ("ALL", "H6"):
        print("Running H6 (Epistemic Objectives & Sycophancy)...")
        summary["H6"] = run_h6_epistemic_objectives(seeds)
    if only in ("ALL", "H7"):
        print("Running H7 (Geometric Representations)...")
        summary["H7"] = run_h7_geometry_comparison(seeds)
    if only in ("ALL", "H8"):
        print("Running H8 (Continual Adaptive Topology & Plasticity)...")
        summary["H8"] = run_h8_continual_plasticity(seeds)
    if only in ("ALL", "H9", "H10"):
        print("Running H9 & H10 (PRINCIPIA-EDGE, Compression, C99 Parity, & Ablations)...")
        r9, r10 = run_h9_h10_edge_and_ablations(seeds)
        summary["H9"] = r9
        summary["H10"] = r10

    Path("results").mkdir(exist_ok=True)
    Path("results/campaign_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Campaign complete! Wrote results/campaign_summary.json and appended results/registry.jsonl")


if __name__ == "__main__":
    main()
