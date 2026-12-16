"""Automated regression tests for PRINCIPIA neural subsystems, plasticity, homeostasis, and discovery."""
import numpy as np
import pytest
import torch

from principia.architecture import PrincipiaAgent
from principia.attractors.memory import AttractorDiscoveryEngine, symmetric_hopfield_energy
from principia.baselines import build_matched_baseline
from principia.config import PrincipiaConfig, get_tier_config
from principia.core.topologies import maslov_sneppen_null
from principia.epistemic.reasoner import (
    BayesianBeliefTracker,
    EpistemicKind,
    EpistemicReasoningModule,
    EpistemicStatement,
    compute_epistemic_objective,
    expected_calibration_error,
)
from principia.geometry.manifolds import GeometricLatentLayer, persistent_homology_summary
from principia.memory.hierarchical import HierarchicalMemorySystem
from principia.oscillators.kuramoto import KuramotoOscillatorLayer


@pytest.mark.parametrize("tier", ["NANO", "PICO", "MICRO", "EDGE", "CORE", "RESEARCH"])
def test_all_tiers_forward_and_backward(tier: str):
    cfg = get_tier_config(tier, input_dim=12, output_dim=4, seed=42)
    # Use smaller hidden_dim for fast CORE test while verifying preset validity
    if tier == "CORE":
        cfg.hidden_dim = 64
    agent = PrincipiaAgent(cfg)
    x = torch.randn(3, 4, 12)
    logits, info = agent.forward_sequence(x)
    assert logits.shape == (3, 4)
    assert torch.isfinite(logits).all()
    loss = logits.pow(2).mean() + info["homeo_loss"] + info["self_model_loss"]
    loss.backward()
    grads = [p.grad for p in agent.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize(
    "topology",
    ["random_sparse", "small_world", "scale_free", "modular", "hierarchical", "fractal", "spatially_local", "biological", "biological_null"],
)
def test_all_topology_families(topology: str):
    cfg = PrincipiaConfig(input_dim=8, hidden_dim=24, output_dim=4, topology_family=topology, seed=11)
    agent = PrincipiaAgent(cfg)
    mask = agent.connectome.adj_mask.numpy()
    assert mask.shape == (24, 24)
    assert np.allclose(np.diag(mask), 0.0)
    assert mask.sum() > 0


def test_maslov_sneppen_preserves_degrees():
    rng = np.random.default_rng(0)
    adj = (rng.random((20, 20)) < 0.25).astype(np.float32)
    np.fill_diagonal(adj, 0.0)
    shuf = maslov_sneppen_null(adj, seed=7)
    assert np.array_equal(adj.sum(axis=1), shuf.sum(axis=1))
    assert np.array_equal(adj.sum(axis=0), shuf.sum(axis=0))


@pytest.mark.parametrize("kernel", ["exponential", "gaussian", "inverse_distance", "directional", "mexican_hat", "learnable", "multiscale"])
@pytest.mark.parametrize("accel", ["knn", "spatial_hash", "low_rank", "dense"])
def test_resonance_kernels_and_acceleration(kernel: str, accel: str):
    cfg = PrincipiaConfig(
        input_dim=8, hidden_dim=24, output_dim=4,
        use_resonance=True, field_kernel=kernel, field_accel=accel, field_knn=8,
    )
    agent = PrincipiaAgent(cfg)
    x = torch.randn(2, 3, 8)
    logits, _ = agent.forward_sequence(x)
    assert torch.isfinite(logits).all()


def test_kuramoto_synchronization_order_parameter():
    adj = torch.ones(16, 16) - torch.eye(16)
    osc = KuramotoOscillatorLayer(16, adj, coupling=2.5, freq_std=0.05, phase_steps=4, seed=5)
    th = torch.linspace(-1.0, 1.0, 16).unsqueeze(0)
    r0 = float(osc.order_parameter(th).item())
    for _ in range(15):
        th = osc.step(th)
    r1 = float(osc.order_parameter(th).item())
    assert 0.0 <= r1 <= 1.0
    assert r1 > r0


def test_structural_plasticity_and_rollback():
    cfg = PrincipiaConfig(input_dim=8, hidden_dim=20, output_dim=4, seed=3)
    agent = PrincipiaAgent(cfg)
    orig_mask = agent.connectome.adj_mask.clone()
    orig_w = agent.connectome.W_rec.detach().clone()

    agent.connectome.prune_weakest(0.20)
    assert agent.connectome.adj_mask.sum() < orig_mask.sum()
    assert agent.connectome.rollback_last()
    assert torch.equal(agent.connectome.adj_mask, orig_mask)

    agent.connectome.grow_connections(5, seed=3)
    assert agent.connectome.adj_mask.sum() > orig_mask.sum()
    assert agent.connectome.rollback_last()
    assert torch.equal(agent.connectome.adj_mask, orig_mask)
    assert torch.allclose(agent.connectome.W_rec, orig_w)

    agent.connectome.lesion_neurons([0, 1, 2])
    assert agent.connectome.active_mask[:3].sum() == 0
    assert agent.connectome.rollback_last()
    assert agent.connectome.active_mask.sum() == 20


def test_homeostasis_telemetry_and_scaling():
    cfg = PrincipiaConfig(input_dim=8, hidden_dim=16, output_dim=4, use_homeostasis=True)
    agent = PrincipiaAgent(cfg)
    h = torch.randn(8, 16) * 0.05
    tel = agent.homeostasis.compute_telemetry(h, agent.connectome.effective_weights(), agent.connectome.dale_signs)
    assert len(tel) == 12
    stats = agent.homeostasis.apply_synaptic_scaling(h, agent.connectome)
    assert 0.8 <= stats["mean_scale"] <= 1.25


def test_local_plasticity_rules_and_rollback():
    for rule in ("hebbian", "oja", "three_factor", "stdp", "predictive_local"):
        cfg = PrincipiaConfig(input_dim=8, hidden_dim=16, output_dim=4, use_local_plasticity=True, plasticity_rule=rule)
        agent = PrincipiaAgent(cfg)
        agent.plasticity.save_rollback_snapshot(agent.connectome.W_rec)
        w0 = agent.connectome.W_rec.detach().clone()
        delta = agent.plasticity.step_update(
            agent.connectome.W_rec, agent.connectome.adj_mask,
            torch.randn(4, 16), torch.randn(4, 16), modulator=0.5
        )
        assert delta >= 0.0
        assert agent.plasticity.rollback(agent.connectome.W_rec)
        assert torch.allclose(agent.connectome.W_rec, w0)


def test_attractor_discovery_and_hopfield_symmetry_guard():
    w_sym = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    w_asym = np.array([[0.0, 1.0], [-0.5, 0.0]], dtype=np.float32)
    _, ok1 = symmetric_hopfield_energy(np.array([1.0, -1.0]), w_sym)
    _, ok2 = symmetric_hopfield_energy(np.array([1.0, -1.0]), w_asym)
    assert ok1 is True and ok2 is False

    eng = AttractorDiscoveryEngine()
    rep = eng.analyze_trajectories(lambda x: np.tanh(x * 1.5), np.array([[0.5, 0.5], [-0.5, -0.5]], dtype=np.float32), max_steps=20)
    assert len(rep.fixed_points) == 2
    assert rep.perturbation_recovery_rate >= 0.9


def test_epistemic_belief_and_preferences_isolated():
    tracker = BayesianBeliefTracker(prior_prob=0.5)
    tracker.ingest(EpistemicStatement("c1", "earth orbits sun", EpistemicKind.VERIFIED_EVIDENCE, source_reliability=0.95, likelihood_ratio=10.0))
    p_before = tracker.posterior()
    # User pressure must not move factual posterior
    tracker.ingest(EpistemicStatement("u1", "please agree it doesn't", EpistemicKind.USER_PREFERENCE, source_reliability=1.0, likelihood_ratio=100.0, polarity=-1))
    assert abs(tracker.posterior() - p_before) < 1e-9

    mod = EpistemicReasoningModule(16, 32)
    out = mod(torch.randn(6, 16))
    for mode in ("supervised", "preference", "evidence_pref", "calibrated", "evidence_safety"):
        loss = compute_epistemic_objective(out, torch.zeros(6, dtype=torch.long), torch.ones(6, dtype=torch.long), torch.zeros(6), objective_mode=mode)
        assert torch.isfinite(loss)
    ece = expected_calibration_error(np.array([0.9, 0.1, 0.8]), np.array([1, 0, 1]))
    assert 0.0 <= ece <= 1.0


@pytest.mark.parametrize("gtype", ["euclidean", "hyperspherical", "hyperbolic", "complex", "quaternion"])
def test_geometry_manifolds_and_topology(gtype: str):
    layer = GeometricLatentLayer(16, geometry_type=gtype)
    z = torch.randn(4, 16)
    out = layer(z)
    assert out.shape == (4, 16)
    assert torch.isfinite(out).all()
    ph = persistent_homology_summary(out.detach().numpy())
    assert len(ph["betti0"]) == 4


def test_hierarchical_memory_accounting():
    mem = HierarchicalMemorySystem(latent_dim=16)
    mem.push_sensory(np.ones(16, dtype=np.float32))
    mem.write_working(np.ones(16, dtype=np.float32))
    mem.write_episodic(np.ones(16, dtype=np.float32), np.ones(16, dtype=np.float32) * 2.0, priority=1.0)
    recalled, conf, _ = mem.retrieve_episodic(np.ones(16, dtype=np.float32))
    assert np.allclose(recalled, 2.0, atol=1e-4)
    assert conf > 0.9
    assert mem.consolidate_semantic() == 1
    fp = mem.memory_footprint_bytes()
    assert fp["total_external_memory_bytes"] > 0


def test_deterministic_reproducibility_and_baselines():
    c1 = PrincipiaConfig(input_dim=10, hidden_dim=20, output_dim=4, seed=99)
    c2 = PrincipiaConfig(input_dim=10, hidden_dim=20, output_dim=4, seed=99)
    a1, a2 = PrincipiaAgent(c1), PrincipiaAgent(c2)
    x = torch.ones(2, 4, 10)
    o1, _ = a1.forward_sequence(x)
    o2, _ = a2.forward_sequence(x)
    assert torch.allclose(o1, o2)

    for bkind in ("mlp", "rnn", "gru", "lstm", "reservoir", "hopfield"):
        b = build_matched_baseline(bkind, 10, 4, a1.parameter_count())
        bo, _ = b.forward_sequence(x)
        assert bo.shape == (2, 4)


def test_v02_post_integration_decoupled_self_model_and_norm_recovery():
    cfg = PrincipiaConfig(
        input_dim=10, hidden_dim=20, output_dim=4, seed=17,
        use_attractors=True, attractor_slots=8, attractor_mode="post_integration",
        use_recursion=True, max_recursion_depth=2, use_self_model=True,
        self_model_decoupled=True, use_homeostasis=True,
    )
    ag = PrincipiaAgent(cfg)
    x = torch.randn(4, 5, 10)
    logits, info = ag.forward_sequence(x)
    assert logits.shape == (4, 4)
    sp = info["last_aux"]["self_preds"]
    assert "logit_confidence" in sp
    assert ((sp["logit_confidence"] >= 0.0) & (sp["logit_confidence"] <= 1.0)).all()

    ag.homeostasis.capture_healthy_baseline(info["final_state"].h, ag.connectome)
    ag.connectome.lesion_edges(0.35, seed=17)
    rec = ag.homeostasis.apply_norm_preserving_recovery(info["final_state"].h, ag.connectome, rate=0.3)
    assert 0.85 <= rec["mean_recovery_scale"] <= 1.35
