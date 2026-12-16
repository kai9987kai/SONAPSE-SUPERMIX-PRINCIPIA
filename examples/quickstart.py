"""Quickstart example demonstrating PRINCIPIA-EDGE forward inference, .prnc export, and NumPy/C99 parity."""
from pathlib import Path
import numpy as np
import torch

from principia.architecture import PrincipiaAgent
from principia.config import get_tier_config
from principia.runtime.c99_parity import find_c99_cli, verify_python_c99_parity
from principia.runtime.prnc import NumpyPrincipiaRuntime, export_prnc


def main() -> None:
    cfg = get_tier_config("PICO", input_dim=55, output_dim=4, seed=42)
    agent = PrincipiaAgent(cfg)
    x = torch.randn(1, 5, 55)
    logits, info = agent.forward_sequence(x)
    print("PyTorch forward logits:", logits.detach().numpy())
    print("Parameters:", agent.parameter_count())

    out_path = Path("checkpoints/example_pico.prnc")
    exp = export_prnc(agent, out_path, bits=8)
    print(f"Exported {out_path} ({exp['total_bytes']} bytes, sha256={exp['sha256'][:16]}...)")

    rt = NumpyPrincipiaRuntime.from_file(out_path)
    h, th = rt.init_state()
    out_np, _, _ = rt.step(np.zeros(55, dtype=np.float32), h, th)
    print("NumPy runtime logits:", out_np)

    cli = find_c99_cli()
    if cli:
        probe = np.random.default_rng(7).normal(0, 0.5, size=(5, 55)).astype(np.float32)
        parity = verify_python_c99_parity(out_path, probe, cli_path=cli)
        print("C99 parity:", parity)


if __name__ == "__main__":
    main()
