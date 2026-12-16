"""3D spatial coordinates and topology generators for PRINCIPIA-CORE."""
from __future__ import annotations

import numpy as np


def generate_3d_coordinates(
    n_neurons: int,
    seed: int = 42,
    layout: str = "sphere",
    n_regions: int = 4,
) -> np.ndarray:
    """Generate deterministic 3D spatial coordinates in [-1, 1]^3."""
    rng = np.random.default_rng(seed)
    if layout == "grid":
        side = int(np.ceil(n_neurons ** (1.0 / 3.0)))
        pts = np.array(
            [
                [
                    (i / max(1, side - 1)) * 2.0 - 1.0,
                    (j / max(1, side - 1)) * 2.0 - 1.0,
                    (k / max(1, side - 1)) * 2.0 - 1.0,
                ]
                for i in range(side)
                for j in range(side)
                for k in range(side)
            ],
            dtype=np.float32,
        )
        return pts[:n_neurons]
    if layout == "modular":
        angles = np.linspace(0.0, 2.0 * np.pi, n_regions, endpoint=False)
        centers = np.stack(
            [0.65 * np.cos(angles), 0.65 * np.sin(angles), np.linspace(-0.4, 0.4, n_regions)],
            axis=1,
        )
        coords = np.zeros((n_neurons, 3), dtype=np.float32)
        for idx in range(n_neurons):
            reg = idx % n_regions
            coords[idx] = centers[reg] + rng.normal(0.0, 0.18, size=3)
        return np.clip(coords, -1.0, 1.0).astype(np.float32)

    # Default: uniform inside unit 3D ball
    dirs = rng.normal(0.0, 1.0, size=(n_neurons, 3))
    norms = np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8
    radii = rng.random((n_neurons, 1)) ** (1.0 / 3.0)
    return ((dirs / norms) * radii).astype(np.float32)


def _finalize_density(mask: np.ndarray, rng: np.random.Generator, target_density: float) -> np.ndarray:
    """Adjust non-diagonal binary adjacency mask to approach target_density cleanly."""
    n = mask.shape[0]
    np.fill_diagonal(mask, False)
    target_edges = max(1, int(round(target_density * n * (n - 1))))
    cur_edges = int(mask.sum())
    if cur_edges < target_edges:
        zeros = np.argwhere(~mask & ~np.eye(n, dtype=bool))
        if len(zeros) > 0:
            take = min(target_edges - cur_edges, len(zeros))
            sel = rng.choice(len(zeros), size=take, replace=False)
            mask[zeros[sel, 0], zeros[sel, 1]] = True
    elif cur_edges > target_edges:
        ones = np.argwhere(mask)
        take = min(cur_edges - target_edges, len(ones))
        sel = rng.choice(len(ones), size=take, replace=False)
        mask[ones[sel, 0], ones[sel, 1]] = False
    return mask.astype(np.float32)


def maslov_sneppen_null(adj: np.ndarray, seed: int = 42, swaps_per_edge: int = 4) -> np.ndarray:
    """Degree-preserving Maslov-Sneppen rewiring null control for directed binary masks."""
    rng = np.random.default_rng(seed)
    m = (adj > 0).copy()
    np.fill_diagonal(m, False)
    edges = np.argwhere(m)
    n_edges = len(edges)
    if n_edges < 2:
        return m.astype(np.float32)
    n_swaps = n_edges * swaps_per_edge
    for _ in range(n_swaps):
        i1, i2 = rng.integers(0, n_edges, size=2)
        if i1 == i2:
            continue
        u1, v1 = edges[i1]
        u2, v2 = edges[i2]
        if u1 == v2 or u2 == v1 or u1 == u2 or v1 == v2:
            continue
        if m[u1, v2] or m[u2, v1]:
            continue
        m[u1, v1] = False
        m[u2, v2] = False
        m[u1, v2] = True
        m[u2, v1] = True
        edges[i1] = [u1, v2]
        edges[i2] = [u2, v1]
    return m.astype(np.float32)


def load_biological_connectome_mask(
    n_neurons: int,
    csv_path: str | None = None,
    seed: int = 42,
    density: float = 0.25,
) -> tuple[np.ndarray, dict[str, str]]:
    """Load a biological connectome CSV edge list (src,dst) or synthesize an induced motif proxy.

    Documented provenance: when no external biological CSV is supplied, constructs a
    small-world rich-club proxy modeled on published C. elegans / Drosophila statistical
    motifs (Watts-Strogatz + hub core) and explicitly marks provenance as 'synthetic_motif_proxy'.
    """
    if csv_path:
        edges = np.loadtxt(csv_path, delimiter=",", dtype=np.int64, ndmin=2)
        max_id = int(edges.max()) + 1 if len(edges) > 0 else n_neurons
        mask = np.zeros((n_neurons, n_neurons), dtype=bool)
        for u, v in edges:
            uu, vv = int(u) % n_neurons, int(v) % n_neurons
            if uu != vv:
                mask[uu, vv] = True
        provenance = {
            "source": str(csv_path),
            "kind": "biological_csv_projected" if max_id != n_neurons else "biological_csv_exact",
        }
        return mask.astype(np.float32), provenance

    rng = np.random.default_rng(seed)
    # Hub-rich modular small-world proxy (explicitly labeled synthetic motif proxy)
    k_ring = max(2, int(round(density * n_neurons * 0.6)))
    mask = np.zeros((n_neurons, n_neurons), dtype=bool)
    for i in range(n_neurons):
        for offset in range(1, k_ring // 2 + 1):
            mask[i, (i + offset) % n_neurons] = True
            mask[i, (i - offset) % n_neurons] = True
    n_hubs = max(2, n_neurons // 8)
    hubs = rng.choice(n_neurons, size=n_hubs, replace=False)
    for h in hubs:
        targets = rng.choice(n_neurons, size=max(2, n_neurons // 3), replace=False)
        mask[h, targets] = True
        mask[targets, h] = True
    np.fill_diagonal(mask, False)
    return _finalize_density(mask, rng, density), {
        "source": "internal:motif_proxy_rich_club_small_world",
        "kind": "synthetic_motif_proxy",
    }


def build_topology_mask(
    family: str,
    n_neurons: int,
    density: float = 0.25,
    coords: np.ndarray | None = None,
    seed: int = 42,
    biological_csv: str | None = None,
) -> tuple[np.ndarray, dict[str, str]]:
    """Build directed sparse connectivity mask for one of 8 topology families."""
    rng = np.random.default_rng(seed)
    fam = family.lower()
    if coords is None:
        layout = "modular" if fam == "modular" else "sphere"
        coords = generate_3d_coordinates(n_neurons, seed=seed, layout=layout)

    if fam == "random_sparse":
        mask = rng.random((n_neurons, n_neurons)) < density
        return _finalize_density(mask, rng, density), {"family": fam}

    if fam == "small_world":
        k = max(2, int(round(density * n_neurons)))
        mask = np.zeros((n_neurons, n_neurons), dtype=bool)
        for i in range(n_neurons):
            for offset in range(1, k // 2 + 1):
                j1 = (i + offset) % n_neurons
                j2 = (i - offset) % n_neurons
                mask[i, j1] = True
                mask[i, j2] = True
        # Watts-Strogatz rewiring p=0.15
        rewire_p = 0.15
        ones = np.argwhere(mask)
        for u, v in ones:
            if rng.random() < rewire_p:
                cand = int(rng.integers(0, n_neurons))
                if cand != u and not mask[u, cand]:
                    mask[u, v] = False
                    mask[u, cand] = True
        return _finalize_density(mask, rng, density), {"family": fam, "rewire_p": "0.15"}

    if fam == "scale_free":
        m_attach = max(1, int(round(density * n_neurons / 2.0)))
        mask = np.zeros((n_neurons, n_neurons), dtype=bool)
        init_m = min(n_neurons, max(2, m_attach + 1))
        for i in range(init_m):
            for j in range(init_m):
                if i != j:
                    mask[i, j] = True
        deg = mask.sum(axis=0).astype(np.float64) + 1.0
        for new_node in range(init_m, n_neurons):
            probs = deg[:new_node] / deg[:new_node].sum()
            targets = rng.choice(new_node, size=min(m_attach, new_node), replace=False, p=probs)
            for t in targets:
                mask[new_node, t] = True
                mask[t, new_node] = True
                deg[t] += 1.0
                deg[new_node] += 1.0
        return _finalize_density(mask, rng, density), {"family": fam}

    if fam == "modular":
        n_mod = 4
        reg = np.arange(n_neurons) % n_mod
        same = reg[:, None] == reg[None, :]
        p_in = min(0.9, density * 2.8)
        p_out = max(0.01, density * 0.25)
        probs = np.where(same, p_in, p_out)
        mask = rng.random((n_neurons, n_neurons)) < probs
        return _finalize_density(mask, rng, density), {"family": fam, "modules": str(n_mod)}

    if fam == "hierarchical":
        n_tiers = 4
        tier = (np.arange(n_neurons) * n_tiers) // max(1, n_neurons)
        diff = tier[None, :] - tier[:, None]  # target - source
        probs = np.where(diff == 1, min(0.9, density * 2.5), np.where(diff == 0, density * 0.8, density * 0.25))
        mask = rng.random((n_neurons, n_neurons)) < probs
        return _finalize_density(mask, rng, density), {"family": fam, "tiers": str(n_tiers)}

    if fam == "fractal":
        # Self-similar dyadic block pattern
        base = np.array([[1.0, 0.45], [0.25, 1.0]], dtype=np.float64)
        mat = base
        while mat.shape[0] < n_neurons:
            mat = np.kron(mat, base)
        mat = mat[:n_neurons, :n_neurons]
        mat = mat / (mat.mean() + 1e-8) * density
        mask = rng.random((n_neurons, n_neurons)) < np.clip(mat, 0.0, 0.95)
        return _finalize_density(mask, rng, density), {"family": fam}

    if fam == "spatially_local":
        dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        sigma = float(np.quantile(dmat[dmat > 0], min(0.95, max(0.1, density)))) if n_neurons > 1 else 0.5
        probs = np.exp(-(dmat ** 2) / (2.0 * (sigma + 1e-4) ** 2))
        mask = rng.random((n_neurons, n_neurons)) < probs
        return _finalize_density(mask, rng, density), {"family": fam}

    if fam == "biological":
        return load_biological_connectome_mask(
            n_neurons=n_neurons,
            csv_path=biological_csv,
            seed=seed,
            density=density,
        )

    if fam == "biological_null":
        bio_mask, meta = load_biological_connectome_mask(
            n_neurons=n_neurons,
            csv_path=biological_csv,
            seed=seed,
            density=density,
        )
        null_mask = maslov_sneppen_null(bio_mask, seed=seed + 991)
        meta["null_control"] = "maslov_sneppen"
        return null_mask, meta

    raise ValueError(f"Unknown topology_family {family!r}")
