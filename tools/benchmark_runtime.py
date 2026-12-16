"""Benchmark four-category memory footprint and CPU inference latency for .prnc models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import tracemalloc

import numpy as np

from principia.runtime.prnc import NumpyPrincipiaRuntime


def profile_model(path: str | Path, steps: int = 200) -> dict[str, object]:
    p = Path(path)
    file_bytes = p.stat().st_size

    tracemalloc.start()
    rt = NumpyPrincipiaRuntime.from_file(p)
    cur_mem, peak_load = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    weight_bytes = sum(arr.nbytes for arr in rt.t.values())
    h, th = rt.init_state()
    state_bytes = h.nbytes + (th.nbytes if th is not None else 0) + rt.K.nbytes + rt.K_den.nbytes

    x = np.random.default_rng(0).normal(0, 0.25, size=(steps, rt.cfg.input_dim)).astype(np.float32)
    tracemalloc.start()
    t0 = time.perf_counter()
    for i in range(steps):
        _, h, th = rt.step(x[i], h, th)
    elapsed = time.perf_counter() - t0
    _, peak_step = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "model_path": str(p),
        "tier": rt.cfg.tier,
        "serialized_file_bytes": int(file_bytes),
        "resident_weight_bytes": int(weight_bytes),
        "persistent_state_and_kernel_bytes": int(state_bytes),
        "peak_python_traced_load_bytes": int(peak_load),
        "peak_python_traced_step_bytes": int(peak_step),
        "mean_step_latency_ms": (elapsed / max(1, steps)) * 1000.0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="Path to .prnc file")
    ap.add_argument("--steps", type=int, default=200)
    args = ap.parse_args()
    print(json.dumps(profile_model(args.model, args.steps), indent=2))
