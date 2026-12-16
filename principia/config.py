"""Unified configuration schemas and model-tier presets for PRINCIPIA."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class PrincipiaConfig:
    """Modular, ablatable configuration for SONAPSE-SUPERMIX-PRINCIPIA."""

    # Model identity & dimensions
    tier: str = "EDGE"
    input_dim: int = 55
    hidden_dim: int = 128
    output_dim: int = 4
    seed: int = 42

    # Subsystem ablation switches
    use_resonance: bool = True
    use_oscillators: bool = True
    use_attractors: bool = True
    use_recursion: bool = True
    use_self_model: bool = True
    use_homeostasis: bool = True
    use_epistemic: bool = True
    use_geometry: bool = False
    use_local_plasticity: bool = False
    use_structural_plasticity: bool = False

    # PRINCIPIA-CORE: Adaptive spatial connectome
    topology_family: str = "small_world"  # random_sparse, small_world, scale_free, modular, hierarchical, fractal, spatially_local, biological
    connection_density: float = 0.25
    excitatory_fraction: float = 0.8
    dt: float = 0.25
    tau_min: float = 0.8
    tau_max: float = 2.5
    max_delay: int = 3
    use_delays: bool = False
    activation: str = "tanh"  # tanh, gelu, silu, relu

    # PRINCIPIA-RESONANCE: Simulated neural fields
    field_alpha: float = 0.35
    field_kernel: str = "gaussian"  # exponential, gaussian, inverse_distance, directional, mexican_hat, learnable, multiscale
    field_range: float = 0.65
    field_accel: str = "knn"  # knn, spatial_hash, low_rank, dense
    field_knn: int = 16

    # PRINCIPIA-OSCILLATOR: Kuramoto synchronization
    kuramoto_coupling: float = 0.45
    freq_mean: float = 1.0
    freq_std: float = 0.25
    phase_steps: int = 2

    # PRINCIPIA-ATTRACTOR: Associative memory
    attractor_slots: int = 32
    attractor_beta: float = 4.0
    attractor_steps: int = 2
    attractor_blend: float = 0.25
    attractor_mode: str = "per_step"  # "per_step" (legacy) or "post_integration"

    # PRINCIPIA-TELOS: Bounded recursive self-modelling
    max_recursion_depth: int = 3
    recursion_halt_tol: float = 1e-3
    uncertainty_halt_threshold: float = 0.15
    self_model_decoupled: bool = False  # if True, self_model observes without perturbing GRUCell recurrence

    # PRINCIPIA-HOMEOSTASIS: Self-maintaining computation
    target_activity: float = 0.25
    adaptive_target: bool = True
    homeo_weight_decay: float = 1e-4
    homeo_loss_weight: float = 0.05
    ei_balance_strength: float = 0.1

    # PRINCIPIA-GEOMETRY: Geometric latent space
    geometry_type: str = "euclidean"  # euclidean, hyperspherical, hyperbolic, complex, quaternion
    hyperbolic_c: float = 1.0

    # PRINCIPIA-PLASTICITY
    local_lr: float = 0.005
    plasticity_rule: str = "three_factor"  # hebbian, oja, three_factor, stdp
    weight_clip: float = 3.0

    # Training & compression
    quant_bits: int = 0  # 0=fp32, 8=int8, 4=int4, 3=int3, 2=int2
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrincipiaConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "PrincipiaConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


TIER_PRESETS: dict[str, dict[str, Any]] = {
    "NANO": {
        "tier": "NANO",
        "hidden_dim": 16,
        "connection_density": 0.35,
        "use_resonance": False,
        "use_oscillators": False,
        "use_attractors": False,
        "use_recursion": False,
        "use_self_model": False,
        "attractor_slots": 0,
        "quant_bits": 4,
    },
    "PICO": {
        "tier": "PICO",
        "hidden_dim": 48,
        "connection_density": 0.30,
        "use_resonance": True,
        "use_oscillators": False,
        "use_attractors": True,
        "attractor_slots": 8,
        "use_recursion": True,
        "max_recursion_depth": 2,
        "use_self_model": False,
        "quant_bits": 4,
    },
    "MICRO": {
        "tier": "MICRO",
        "hidden_dim": 96,
        "connection_density": 0.25,
        "use_resonance": True,
        "use_oscillators": True,
        "use_attractors": True,
        "attractor_slots": 16,
        "use_recursion": True,
        "max_recursion_depth": 3,
        "use_self_model": True,
        "quant_bits": 4,
    },
    "EDGE": {
        "tier": "EDGE",
        "hidden_dim": 288,
        "connection_density": 0.25,
        "use_resonance": True,
        "field_accel": "dense",
        "use_oscillators": True,
        "kuramoto_coupling": 0.20,
        "phase_steps": 1,
        "use_attractors": True,
        "attractor_slots": 32,
        "use_recursion": True,
        "max_recursion_depth": 1,
        "use_self_model": True,
        "use_homeostasis": True,
        "use_epistemic": True,
        "quant_bits": 8,
    },
    "CORE": {
        "tier": "CORE",
        "hidden_dim": 384,
        "connection_density": 0.20,
        "use_resonance": True,
        "use_oscillators": True,
        "use_attractors": True,
        "attractor_slots": 64,
        "use_recursion": True,
        "max_recursion_depth": 4,
        "use_self_model": True,
        "use_homeostasis": True,
        "use_epistemic": True,
        "quant_bits": 8,
    },
    "RESEARCH": {
        "tier": "RESEARCH",
        "hidden_dim": 256,
        "connection_density": 0.25,
        "use_resonance": True,
        "use_oscillators": True,
        "use_attractors": True,
        "attractor_slots": 48,
        "use_recursion": True,
        "max_recursion_depth": 4,
        "use_self_model": True,
        "use_homeostasis": True,
        "use_epistemic": True,
        "use_geometry": True,
        "use_local_plasticity": True,
        "use_structural_plasticity": True,
        "quant_bits": 0,
    },
}


def get_tier_config(tier: str, **overrides: Any) -> PrincipiaConfig:
    key = tier.upper()
    if key not in TIER_PRESETS:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {sorted(TIER_PRESETS)}")
    cfg = dict(TIER_PRESETS[key])
    cfg.update(overrides)
    return PrincipiaConfig.from_dict(cfg)
