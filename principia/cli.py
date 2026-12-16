"""CLI entrypoint for SONAPSE-SUPERMIX-PRINCIPIA."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluation.registry import query_registry
from principia.architecture import PrincipiaAgent
from principia.config import get_tier_config
from principia.runtime.c99_parity import find_c99_cli, verify_python_c99_parity
from principia.runtime.prnc import NumpyPrincipiaRuntime, export_prnc, load_prnc


def cmd_smoke() -> int:
    cfg = get_tier_config("PICO", input_dim=12, output_dim=4, seed=7)
    agent = PrincipiaAgent(cfg)
    x = torch.randn(2, 5, 12)
    logits, info = agent.forward_sequence(x)
    print(f"Smoke forward OK: logits={tuple(logits.shape)}, params={agent.parameter_count()}")

    tmp_prnc = Path("checkpoints/smoke_pico.prnc")
    exp = export_prnc(agent, tmp_prnc, bits=8, extra_meta={"purpose": "smoke"})
    print(f"Exported {tmp_prnc} ({exp['total_bytes']} B, sha256={exp['sha256'][:12]}...)")

    rt = NumpyPrincipiaRuntime.from_file(tmp_prnc)
    h, th = rt.init_state()
    out, _, _ = rt.step(np.zeros(12, dtype=np.float32), h, th)
    print(f"NumPy runtime OK: logits_shape={out.shape}")

    cli = find_c99_cli()
    if cli is not None:
        inputs = np.random.default_rng(7).normal(0, 0.5, size=(6, 12)).astype(np.float32)
        res = verify_python_c99_parity(tmp_prnc, inputs, cli_path=cli)
        print(f"C99 parity: {res}")
        if not res["passed"]:
            return 1
    else:
        print("C99 binary not built; skipping C99 parity check.")
    return 0


def cmd_inspect(path: str) -> int:
    cfg, tensors, header = load_prnc(path)
    print(json.dumps({"format": header.get("format"), "tier": cfg.tier, "tensors": {k: list(v.shape) for k, v in tensors.items()}}, indent=2))
    return 0


def cmd_evidence(status: str | None, hypothesis: str | None) -> int:
    rows = query_registry(status=status, hypothesis=hypothesis)
    print(f"Matched {len(rows)} experiment records:")
    for r in rows[-15:]:
        print(f"  - {r.get('experiment_id')} [{r.get('evidence_status')}] metrics={r.get('metrics')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="principia", description="SONAPSE-SUPERMIX-PRINCIPIA CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke", help="Run deterministic smoke test & C99 parity check")
    p_ins = sub.add_parser("inspect", help="Inspect and verify a .prnc model file")
    p_ins.add_argument("path")
    p_ev = sub.add_parser("evidence", help="Query append-only experiment registry")
    p_ev.add_argument("--status", default=None)
    p_ev.add_argument("--hypothesis", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "smoke":
        return cmd_smoke()
    if args.cmd == "inspect":
        return cmd_inspect(args.path)
    if args.cmd == "evidence":
        return cmd_evidence(args.status, args.hypothesis)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
