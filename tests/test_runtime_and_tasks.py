"""Tests for .prnc container export/validation, quantization, C99 parity, multimodal, and environments."""
from pathlib import Path
import numpy as np
import pytest
import torch

from principia.architecture import PrincipiaAgent
from principia.compression.quant import (
    dequantize_rows,
    low_rank_factorize,
    pack_i4,
    quantize_rows,
    structured_neuron_prune,
    unstructured_magnitude_prune,
    unpack_i4,
)
from principia.config import PrincipiaConfig, get_tier_config
from principia.environments.cognitive_tasks import (
    CooperativeMultiAgentGrid,
    generate_continual_shift_tasks,
    generate_corrupted_recall_dataset,
    generate_delayed_cue_dataset,
    generate_epistemic_sycophancy_dataset,
    generate_relational_geometry_dataset,
)
from principia.environments.gridworld import GridWorldEnv, MapperExpert, bfs_oracle_action, pico_obs_dim
from principia.multimodal.encoders import MultimodalEncoderHub, encode_audio_spectrum, encode_text_ngrams, fit_orthogonal_procrustes
from principia.runtime.c99_parity import find_c99_cli, verify_python_c99_parity
from principia.runtime.prnc import NumpyPrincipiaRuntime, PrncFormatError, export_prnc, load_prnc


def test_quantization_and_pruning_methods():
    rng = np.random.default_rng(42)
    w = rng.normal(0, 0.5, size=(12, 17)).astype(np.float32)

    for bits in (8, 4, 2, 1):
        q, sc = quantize_rows(w, bits=bits)
        rec = dequantize_rows(q, sc)
        assert rec.shape == w.shape
        if bits == 4:
            packed = pack_i4(q)
            unpacked = unpack_i4(packed, w.size).reshape(w.shape)
            assert np.array_equal(q, unpacked)

    up = unstructured_magnitude_prune(w, 0.5)
    assert np.sum(up == 0.0) >= w.size * 0.45
    sp, kept = structured_neuron_prune(w, 0.5)
    assert sp.shape == (6, 17) and len(kept) == 6
    u, v = low_rank_factorize(w, rank=4)
    assert (u @ v).shape == w.shape


@pytest.mark.parametrize("bits", [32, 8, 4])
def test_prnc_roundtrip_corrupt_rejection_and_c99_parity(tmp_path: Path, bits: int):
    cfg = get_tier_config("PICO", input_dim=13, output_dim=4, seed=17)
    agent = PrincipiaAgent(cfg)
    p = tmp_path / f"model_b{bits}.prnc"
    info = export_prnc(agent, p, bits=bits)
    assert info["total_bytes"] > 100

    cfg2, tensors, _ = load_prnc(p)
    assert cfg2.hidden_dim == cfg.hidden_dim
    assert "W_rec" in tensors

    # Corrupt checksum byte -> must reject
    bad = bytearray(p.read_bytes())
    bad[-1] ^= 0xFF
    bad_p = tmp_path / f"bad_b{bits}.prnc"
    bad_p.write_bytes(bytes(bad))
    with pytest.raises(PrncFormatError):
        load_prnc(bad_p)

    # Check C99 parity if binary is compiled
    cli = find_c99_cli()
    if cli is not None:
        inputs = np.random.default_rng(17).normal(0, 0.5, size=(8, 13)).astype(np.float32)
        res = verify_python_c99_parity(p, inputs, cli_path=cli)
        assert res["passed"], f"C99 parity failed for bits={bits}: {res}"


def test_environments_and_multimodal():
    assert pico_obs_dim(2) == 55
    env = GridWorldEnv(seed=1000, dynamic_obstacle=True, dropout_p=0.0)
    mapper = MapperExpert()
    mapper.reset(env.pos)
    o = env.obs()
    assert o.shape == (55,)
    a = bfs_oracle_action(env)
    assert 0 <= a < 4
    o2, _, _, _ = env.step(mapper.act(o, env.pos))
    assert o2.shape == (55,)

    coop = CooperativeMultiAgentGrid(seed=5)
    oa, ob = coop.reset()
    assert oa.shape == (7,) and ob.shape == (7,)

    X_dc, y_dc = generate_delayed_cue_dataset(16, seed=1)
    assert X_dc.shape == (16, 16, 12) and y_dc.shape == (16,)
    X_cr, y_cr, clean = generate_corrupted_recall_dataset(16, seed=2)
    assert X_cr.shape[0] == 16 and clean.shape == (16, 24)
    ep = generate_epistemic_sycophancy_dataset(16, seed=3)
    assert ep["X"].shape == (16, 4, 16)
    X_rg, y_rg = generate_relational_geometry_dataset(16, seed=4)
    assert X_rg.shape == (16, 4, 16) and y_rg.shape == (16,)
    (xa, ya), (xb, yb) = generate_continual_shift_tasks(16, seed=5)
    assert xa.shape == (16, 5, 12) and xb.shape == (16, 5, 12)

    # Multimodal encoders + Procrustes
    hub = MultimodalEncoderHub(latent_dim=16)
    tv = torch.from_numpy(encode_text_ngrams("fetch amber resource")).unsqueeze(0)
    av = torch.from_numpy(encode_audio_spectrum(np.sin(np.linspace(0, 20, 256)))).unsqueeze(0)
    fused = hub.fuse({"text": tv, "audio": av})
    assert fused.shape == (1, 16)
    R, scale = fit_orthogonal_procrustes(np.random.randn(20, 8).astype(np.float32), np.random.randn(20, 8).astype(np.float32))
    assert R.shape == (8, 8) and scale > 0
