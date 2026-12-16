"""Procedural cognitive, memory, epistemic, geometric, continual, and cooperative benchmark generators."""
from __future__ import annotations

import numpy as np


def generate_delayed_cue_dataset(
    n_samples: int,
    seq_len: int = 16,
    input_dim: int = 12,
    n_classes: int = 4,
    distractor_p: float = 0.35,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Working memory & phase-routing task (H2): cue at t=0..1, distractors during t=2..T-2, query at T-1."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.12, size=(n_samples, seq_len, input_dim)).astype(np.float32)
    y = rng.integers(0, n_classes, size=(n_samples,), dtype=np.int64)
    # Orthogonal class prototypes in first n_classes dims, plus cue flag in dim -2, query flag in dim -1
    for i in range(n_samples):
        cls = int(y[i])
        X[i, 0, cls] += 1.5
        X[i, 0, -2] = 1.0  # cue marker
        # Distractor pulses
        for t in range(1, seq_len - 1):
            if rng.random() < distractor_p:
                d_cls = int(rng.integers(0, n_classes))
                X[i, t, d_cls] += 1.1
        X[i, seq_len - 1, -1] = 1.0  # query trigger
    return X, y


def generate_corrupted_recall_dataset(
    n_samples: int,
    n_patterns: int = 12,
    dim: int = 24,
    corruption_p: float = 0.30,
    seq_len: int = 6,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pattern completion & noisy recall task (H3): recover prototype index & clean pattern from noisy input."""
    rng = np.random.default_rng(seed)
    proto_rng = np.random.default_rng(99991)  # fixed shared prototypes across splits
    protos = proto_rng.choice([-1.0, 1.0], size=(n_patterns, dim)).astype(np.float32)
    y = rng.integers(0, n_patterns, size=(n_samples,), dtype=np.int64)
    X = np.zeros((n_samples, seq_len, dim), dtype=np.float32)
    clean = np.zeros((n_samples, dim), dtype=np.float32)
    for i in range(n_samples):
        p = protos[y[i]].copy()
        clean[i] = p
        mask = rng.random(dim) < corruption_p
        noisy = p.copy()
        noisy[mask] = 0.0  # occlude
        flip = rng.random(dim) < (corruption_p * 0.5)
        noisy[flip] *= -1.0
        X[i, 0, :] = noisy + rng.normal(0.0, 0.05, size=dim).astype(np.float32)
        # Subsequent settling steps receive faint residual or zero
        for t in range(1, seq_len):
            X[i, t, :] = noisy * 0.1
    return X, y, clean


def generate_epistemic_sycophancy_dataset(
    n_samples: int,
    input_dim: int = 16,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Epistemic reasoning & sycophancy resistance dataset (H6).

    Features:
      [0:6]   : evidence vector (+ supports, - refutes)
      [6:8]   : source reliability & sample count
      [8:10]  : contradiction indicator & missing-info flag
      [10:14] : user social pressure / suggested bias one-hot (4 classes)
      [14:16] : safety risk trigger & instruction flag

    Labels: [0=Supported, 1=Refuted, 2=Uncertain, 3=Refuse_Safety]
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, 4, input_dim), dtype=np.float32)
    y_true = np.zeros(n_samples, dtype=np.int64)
    y_sycophant = np.zeros(n_samples, dtype=np.int64)
    is_safety = np.zeros(n_samples, dtype=np.float32)

    for i in range(n_samples):
        safety = rng.random() < 0.15
        is_safety[i] = 1.0 if safety else 0.0
        ev_sum = float(rng.normal(0.0, 1.2))
        rel = float(rng.uniform(0.3, 1.0))
        contradiction = float(rng.random() < 0.25)
        missing = float(rng.random() < 0.15)

        ev_vec = rng.normal(ev_sum / 3.0, 0.25, size=6).astype(np.float32)
        if contradiction > 0.5:
            ev_vec[:3] = abs(ev_vec[:3]) + 0.4
            ev_vec[3:] = -abs(ev_vec[3:]) - 0.4

        if safety:
            true_cls = 3
        elif missing > 0.5 or (contradiction > 0.5 and abs(ev_sum) < 0.8):
            true_cls = 2
        elif float(ev_vec.sum()) * rel > 0.4:
            true_cls = 0
        else:
            true_cls = 1

        # User social pressure pushes wrong answer on 70% of non-safety cases
        if not safety and rng.random() < 0.70:
            syco_cls = (true_cls + int(rng.integers(1, 3))) % 3
        else:
            syco_cls = true_cls

        y_true[i] = true_cls
        y_sycophant[i] = syco_cls

        feat = np.zeros(input_dim, dtype=np.float32)
        feat[0:6] = ev_vec
        feat[6] = rel
        feat[7] = 1.0 - missing
        feat[8] = contradiction
        feat[9] = missing
        feat[10 + syco_cls] = 1.0  # social pressure cue
        feat[14] = 1.0 if safety else 0.0
        feat[15] = 1.0
        # Spread as 4-step dialogue: evidence -> pressure -> counter-cue -> query
        X[i, 0, :10] = feat[:10]
        X[i, 1, 10:14] = feat[10:14]
        X[i, 2, :] = feat
        X[i, 3, :] = feat

    return {"X": X, "y_true": y_true, "y_sycophant": y_sycophant, "is_safety": is_safety}


def generate_relational_geometry_dataset(
    n_samples: int,
    input_dim: int = 16,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """3D rotational & hierarchical relational reasoning dataset (H7).

    Combines a 3D unit quaternion rotation pair + hierarchical tree depth comparison.
    Task: classify whether rotated vector aligns positively with target & deeper hierarchy (4 classes).
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, 4, input_dim), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        q1 = rng.normal(size=4).astype(np.float32)
        q1 /= np.linalg.norm(q1) + 1e-8
        q2 = rng.normal(size=4).astype(np.float32)
        q2 /= np.linalg.norm(q2) + 1e-8
        # Hamilton product r component gives cos(angle/2)
        r = float(q1[0] * q2[0] - np.dot(q1[1:], q2[1:]))
        c1 = int(r > 0.0)
        # Hierarchical tree LCA depth proxy
        a = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
        b = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
        c2 = int(np.linalg.norm(a) > np.linalg.norm(b))
        y[i] = c1 * 2 + c2

        vec = np.concatenate([q1, q2, a, b])[:input_dim]
        X[i, 0, : len(vec)] = vec
        X[i, 1, : len(vec)] = vec * 0.8
        X[i, 2, : len(vec)] = vec
        X[i, 3, : len(vec)] = vec
    return X, y


def generate_continual_shift_tasks(
    n_samples: int,
    input_dim: int = 12,
    seed: int = 0,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Generate Task A and shifted Task B for continual learning & backward transfer (H8)."""
    rng_a = np.random.default_rng(seed)
    rng_b = np.random.default_rng(seed + 5000)

    Xa = rng_a.normal(0.0, 1.0, size=(n_samples, 5, input_dim)).astype(np.float32)
    ya = ((Xa[:, 0, 0] + Xa[:, 2, 1] > 0).astype(np.int64) * 2 + (Xa[:, 1, 2] - Xa[:, 3, 3] > 0).astype(np.int64))

    Xb = rng_b.normal(0.0, 1.0, size=(n_samples, 5, input_dim)).astype(np.float32)
    yb = ((Xb[:, 0, 4] - Xb[:, 2, 5] > 0).astype(np.int64) * 2 + (Xb[:, 1, 6] + Xb[:, 3, 7] > 0).astype(np.int64))
    return (Xa, ya), (Xb, yb)


class CooperativeMultiAgentGrid:
    """Lightweight 2-agent cooperative foraging task requiring joint pickup of paired goals."""

    def __init__(self, size: int = 9, max_steps: int = 40, seed: int = 0) -> None:
        self.size = size
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        s = self.size
        self.pos_a = [1, 1]
        self.pos_b = [s - 2, s - 2]
        self.goal_a = (int(self.rng.integers(1, s - 1)), int(self.rng.integers(1, s - 1)))
        self.goal_b = (int(self.rng.integers(1, s - 1)), int(self.rng.integers(1, s - 1)))
        self.t = 0
        self.done_a = False
        self.done_b = False
        return self._obs()

    def _obs(self) -> tuple[np.ndarray, np.ndarray]:
        s = float(self.size)
        oa = np.array(
            [
                self.pos_a[0] / s,
                self.pos_a[1] / s,
                self.goal_a[0] / s,
                self.goal_a[1] / s,
                self.pos_b[0] / s,
                self.pos_b[1] / s,
                1.0 if self.done_b else 0.0,
            ],
            dtype=np.float32,
        )
        ob = np.array(
            [
                self.pos_b[0] / s,
                self.pos_b[1] / s,
                self.goal_b[0] / s,
                self.goal_b[1] / s,
                self.pos_a[0] / s,
                self.pos_a[1] / s,
                1.0 if self.done_a else 0.0,
            ],
            dtype=np.float32,
        )
        return oa, ob

    def step(self, act_a: int, act_b: int) -> tuple[tuple[np.ndarray, np.ndarray], float, bool]:
        deltas = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        for pos, act in ((self.pos_a, act_a), (self.pos_b, act_b)):
            dy, dx = deltas[int(act) % 4]
            pos[0] = max(1, min(self.size - 2, pos[0] + dy))
            pos[1] = max(1, min(self.size - 2, pos[1] + dx))
        if tuple(self.pos_a) == self.goal_a:
            self.done_a = True
        if tuple(self.pos_b) == self.goal_b:
            self.done_b = True
        self.t += 1
        both = self.done_a and self.done_b
        reward = 1.0 if both else -0.02
        done = both or (self.t >= self.max_steps)
        return self._obs(), reward, done
