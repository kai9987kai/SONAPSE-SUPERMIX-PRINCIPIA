"""Parallel 4-worker CPU execution for H9 (PRINCIPIA-EDGE + distillation + C99 parity) and H10 (ablations)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any

import numpy as np
import torch

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _train_eval_arm(args: tuple[str, dict[str, Any], int, int, int]) -> dict[str, Any]:
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    torch.set_num_threads(1)
    arm_name, cfg_overrides, seed, n_ep, epochs = args

    from principia.architecture import PrincipiaAgent
    from principia.baselines import build_matched_baseline
    from principia.config import get_tier_config
    from principia.environments.gridworld import TEST0, VAL0
    from training.trainer import evaluate_gridworld_agent, train_gridworld_agent

    if arm_name in ("matched_gru", "matched_mlp"):
        ref_cfg = get_tier_config(cfg_overrides["ref_tier"], input_dim=55, output_dim=4, hidden_dim=cfg_overrides.get("hidden_dim", 64), seed=seed)
        ref_p = PrincipiaAgent(ref_cfg).parameter_count()
        kind = "gru" if arm_name == "matched_gru" else "mlp"
        model: torch.nn.Module = build_matched_baseline(kind, 55, 4, ref_p, seed=seed)
        train_gridworld_agent(model, n_train_episodes=n_ep, epochs=epochs, lr=4e-3, seed=seed, dagger_rounds=1)
        val_r = evaluate_gridworld_agent(model, n_episodes=32, seed0=VAL0)
        te_clean = evaluate_gridworld_agent(model, n_episodes=48, seed0=TEST0)
        te_noise = evaluate_gridworld_agent(model, n_episodes=48, seed0=TEST0, noise=0.05)
        return {
            "arm": arm_name, "seed": seed, "params": sum(p.numel() for p in model.parameters()),
            "val_clean": val_r["success_rate"],
            "test_clean": te_clean["success_rate"],
            "test_noise5": te_noise["success_rate"],
            "test_dyn": evaluate_gridworld_agent(model, n_episodes=48, seed0=TEST0, dynamic_obstacle=True)["success_rate"],
            "state_dict_path": None,
        }

    tier = cfg_overrides.pop("tier_name", "MICRO")
    cfg = get_tier_config(tier, input_dim=55, output_dim=4, seed=seed, **cfg_overrides)
    agent = PrincipiaAgent(cfg)
    train_gridworld_agent(agent, n_train_episodes=n_ep, epochs=epochs, lr=4e-3, seed=seed, dagger_rounds=1)
    val_r = evaluate_gridworld_agent(agent, n_episodes=32, seed0=VAL0)
    te_clean = evaluate_gridworld_agent(agent, n_episodes=48, seed0=TEST0)
    te_noise = evaluate_gridworld_agent(agent, n_episodes=48, seed0=TEST0, noise=0.05)
    te_dyn = evaluate_gridworld_agent(agent, n_episodes=48, seed0=TEST0, dynamic_obstacle=True)

    sd_path = None
    if arm_name == "edge_full":
        Path("checkpoints").mkdir(exist_ok=True)
        sd_path = f"checkpoints/edge_seed{seed}.pt"
        torch.save(agent.state_dict(), sd_path)

    return {
        "arm": arm_name, "seed": seed, "params": agent.parameter_count(),
        "val_clean": val_r["success_rate"],
        "test_clean": te_clean["success_rate"],
        "test_noise5": te_noise["success_rate"],
        "test_dyn": te_dyn["success_rate"],
        "state_dict_path": sd_path,
    }


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    seeds = [11, 23, 37, 53, 71]

    from evaluation.registry import append_experiment_record
    from evaluation.stats import paired_comparison, summarize_seeds
    from principia.architecture import PrincipiaAgent
    from principia.config import get_tier_config
    from principia.environments.gridworld import TEST0, GridWorldEnv, MapperExpert
    from principia.runtime.c99_parity import find_c99_cli, verify_python_c99_parity
    from principia.runtime.prnc import NumpyPrincipiaRuntime, export_prnc
    from training.trainer import evaluate_gridworld_agent, train_gridworld_agent

    # 1. Train 5-seed PRINCIPIA-EDGE (288 hidden) + MICRO controlled ablation matrix (64 hidden)
    jobs: list[tuple[str, dict[str, Any], int, int, int]] = []
    for s in seeds:
        jobs.append(("edge_full", {"tier_name": "EDGE"}, s, 96, 8))
        jobs.append(("micro_full", {"tier_name": "MICRO", "hidden_dim": 64, "field_accel": "dense"}, s, 96, 8))
        jobs.append(("no_resonance", {"tier_name": "MICRO", "hidden_dim": 64, "use_resonance": False}, s, 96, 8))
        jobs.append(("no_oscillators", {"tier_name": "MICRO", "hidden_dim": 64, "use_oscillators": False, "field_accel": "dense"}, s, 96, 8))
        jobs.append(("no_attractors", {"tier_name": "MICRO", "hidden_dim": 64, "use_attractors": False, "attractor_slots": 0, "field_accel": "dense"}, s, 96, 8))
        jobs.append(("no_homeostasis", {"tier_name": "MICRO", "hidden_dim": 64, "use_homeostasis": False, "field_accel": "dense"}, s, 96, 8))
        jobs.append(("matched_gru", {"ref_tier": "MICRO", "hidden_dim": 64}, s, 96, 8))
        jobs.append(("matched_mlp", {"ref_tier": "MICRO", "hidden_dim": 64}, s, 96, 8))

    print(f"Launching {len(jobs)} GridWorld trainings across 3 CPU workers...", flush=True)
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_train_eval_arm, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"  [{len(results)}/{len(jobs)}] arm={res['arm']} seed={res['seed']} test_clean={res['test_clean']:.3f}", flush=True)

    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_arm.setdefault(r["arm"], []).append(r)

    # Select best EDGE checkpoint by validation score
    best_edge = max(by_arm["edge_full"], key=lambda r: r["val_clean"])
    edge_cfg = get_tier_config("EDGE", input_dim=55, output_dim=4, seed=best_edge["seed"])
    edge_agent = PrincipiaAgent(edge_cfg)
    edge_agent.load_state_dict(torch.load(best_edge["state_dict_path"], map_location="cpu", weights_only=True))
    Path("checkpoints/principia_edge_nav.pt").write_bytes(Path(best_edge["state_dict_path"]).read_bytes())

    Path("models").mkdir(exist_ok=True)
    edge_fp32 = export_prnc(edge_agent, "models/principia_edge_nav_fp32.prnc", bits=32, extra_meta={"task": "GridWorldEnv"})
    edge_int8 = export_prnc(edge_agent, "models/principia_edge_nav_int8.prnc", bits=8, extra_meta={"task": "GridWorldEnv"})

    # Distill compact MICRO / PICO / NANO students from EDGE teacher
    tier_audits = {}
    for tier_name, bits in [("MICRO", 8), ("PICO", 4), ("NANO", 4)]:
        c_st = get_tier_config(tier_name, input_dim=55, output_dim=4, seed=seeds[0])
        st_m = PrincipiaAgent(c_st)
        train_gridworld_agent(st_m, n_train_episodes=140, epochs=12, lr=4e-3, seed=seeds[0], teacher=edge_agent, dagger_rounds=1)
        st_eval = evaluate_gridworld_agent(st_m, n_episodes=48, seed0=TEST0)
        exp = export_prnc(st_m, f"models/principia_{tier_name.lower()}_nav.prnc", bits=bits, extra_meta={"distilled_from": "EDGE"})
        tier_audits[tier_name] = {
            "file_bytes": exp["total_bytes"],
            "sha256": exp["sha256"],
            "test_clean_success": st_eval["success_rate"],
        }

    # Memory & latency & C99 parity audit
    tracemalloc.start()
    rt = NumpyPrincipiaRuntime.from_file("models/principia_edge_nav_int8.prnc")
    _, peak_load = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    h0, th0 = rt.init_state()
    x_probe = np.random.default_rng(7).normal(0, 0.5, size=(12, 55)).astype(np.float32)
    tl0 = time.perf_counter()
    for row in x_probe:
        _, h0, th0 = rt.step(row, h0, th0)
    lat_ms = ((time.perf_counter() - tl0) / len(x_probe)) * 1000.0

    cli = find_c99_cli()
    parity_res = {}
    if cli is not None:
        parity_res["edge_int8"] = verify_python_c99_parity("models/principia_edge_nav_int8.prnc", x_probe, cli_path=cli)
        parity_res["edge_fp32"] = verify_python_c99_parity("models/principia_edge_nav_fp32.prnc", x_probe, cli_path=cli)
        parity_res["pico_int4"] = verify_python_c99_parity("models/principia_pico_nav.prnc", x_probe, cli_path=cli)

    # Non-privileged MapperExpert reference score on TEST0
    mapper_succ = 0
    for ep in range(48):
        env = GridWorldEnv(seed=TEST0 + ep)
        mx = MapperExpert()
        mx.reset(env.pos)
        o = env.obs()
        for _ in range(env.max_steps):
            o, _, done, inf = env.step(mx.act(o, env.pos))
            if done:
                break
        if inf["success"]:
            mapper_succ += 1

    edge_clean = [r["test_clean"] for r in by_arm["edge_full"]]
    micro_clean = [r["test_clean"] for r in by_arm["micro_full"]]
    gru_clean = [r["test_clean"] for r in by_arm["matched_gru"]]
    nores_clean = [r["test_clean"] for r in by_arm["no_resonance"]]

    rec_h9 = {
        "experiment_id": "H9_edge_compression_parity",
        "seeds": seeds,
        "metrics": {
            "edge_fp32_bytes": edge_fp32["total_bytes"],
            "edge_int8_bytes": edge_int8["total_bytes"],
            "edge_numpy_peak_traced_bytes": int(peak_load),
            "edge_latency_ms_per_step": lat_ms,
            "tier_audits": tier_audits,
            "c99_parity": parity_res,
            "edge_test_clean": summarize_seeds(edge_clean),
            "edge_test_noise5": summarize_seeds([r["test_noise5"] for r in by_arm["edge_full"]]),
            "edge_test_dynamic": summarize_seeds([r["test_dyn"] for r in by_arm["edge_full"]]),
            "micro_retention_vs_edge": tier_audits["MICRO"]["test_clean_success"] / max(1e-6, float(np.mean(edge_clean))),
        },
        "statistical_uncertainty": {"edge_vs_micro": paired_comparison(edge_clean, micro_clean)},
        "evidence_status": "Verified" if parity_res and all(v["passed"] for v in parity_res.values()) else "Inconclusive",
        "hypothesis_supported": bool(parity_res and all(v["passed"] for v in parity_res.values()) and 1_000_000 <= edge_fp32["total_bytes"] <= 5_000_000),
        "model_checksum": edge_int8["sha256"],
        "parameter_count": edge_agent.parameter_count(),
        "reproduction_command": "python -u scripts/run_h9_h10_parallel.py",
    }

    cmp_gru = paired_comparison(micro_clean, gru_clean)
    cmp_nores = paired_comparison(micro_clean, nores_clean)
    rec_h10 = {
        "experiment_id": "H10_unified_ablations",
        "seeds": seeds,
        "metrics": {
            arm: {
                "test_clean": summarize_seeds([r["test_clean"] for r in rows]),
                "test_noise5": summarize_seeds([r["test_noise5"] for r in rows]),
                "test_dyn": summarize_seeds([r["test_dyn"] for r in rows]),
            }
            for arm, rows in by_arm.items()
        } | {"mapper_expert_clean": mapper_succ / 48.0},
        "statistical_uncertainty": {"micro_vs_gru": cmp_gru, "micro_vs_no_resonance": cmp_nores},
        "evidence_status": "Verified" if (cmp_nores["mean_diff"] >= 0.02 and cmp_nores["ci95_low"] > 0) else ("Negative" if cmp_gru["mean_diff"] < 0 else "Inconclusive"),
        "hypothesis_supported": bool(cmp_nores["mean_diff"] >= 0.02 and cmp_nores["ci95_low"] > 0),
        "reproduction_command": "python -u scripts/run_h9_h10_parallel.py",
    }

    append_experiment_record(rec_h9)
    append_experiment_record(rec_h10)

    # Merge into unified campaign_summary.json
    summary = {}
    h18 = Path("results/h1_h8_summary.json")
    if h18.exists():
        summary.update(json.loads(h18.read_text(encoding="utf-8")))
    summary["H9"] = rec_h9
    summary["H10"] = rec_h10
    Path("results/campaign_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"H9 & H10 finished in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
