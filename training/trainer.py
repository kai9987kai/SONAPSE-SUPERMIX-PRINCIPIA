"""CPU-first training loops, DAgger behavioral cloning, QAT, and distillation helpers."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from principia.architecture import PrincipiaAgent
from principia.compression.quant import distillation_loss, fake_quant_ste
from principia.environments.gridworld import (
    GridWorldEnv,
    MapperExpert,
    TRAIN0,
    VAL0,
    bfs_oracle_action,
    pico_obs_dim,
)


def set_deterministic_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_sequence_classifier(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 3e-3,
    seed: int = 0,
    homeo_weight: float = 0.05,
    self_weight: float = 0.1,
    qat_bits: int = 0,
) -> dict[str, Any]:
    """Train either PrincipiaAgent or a baseline on (N, T, D) sequence classification."""
    set_deterministic_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(X_train)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    losses = []

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        ep_loss = 0.0
        steps = 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = torch.from_numpy(X_train[idx])
            yb = torch.from_numpy(y_train[idx])
            opt.zero_grad()

            # Optional QAT straight-through quantization of linear/connectome weights
            if qat_bits in (4, 8) and isinstance(model, PrincipiaAgent):
                orig_w = model.connectome.W_rec.data.clone()
                model.connectome.W_rec.data.copy_(fake_quant_ste(model.connectome.W_rec, bits=qat_bits))
                logits, info = model.forward_sequence(xb)
                model.connectome.W_rec.data.copy_(orig_w)
            else:
                logits, info = model.forward_sequence(xb)

            ce = torch.nn.functional.cross_entropy(logits, yb)
            loss = ce
            if isinstance(info, dict):
                if "homeo_loss" in info and homeo_weight > 0:
                    loss = loss + homeo_weight * info["homeo_loss"]
                if "self_model_loss" in info and self_weight > 0:
                    loss = loss + self_weight * info["self_model_loss"]
                if isinstance(model, PrincipiaAgent) and model.self_model is not None and info.get("last_aux", {}).get("self_preds") is not None:
                    preds = info["last_aux"]["self_preds"]
                    correct = (logits.detach().argmax(dim=-1) == yb).float()
                    conf_key = "logit_confidence" if "logit_confidence" in preds else "confidence"
                    loss = loss + 0.35 * torch.nn.functional.binary_cross_entropy(
                        preds[conf_key].clamp(1e-4, 1.0 - 1e-4), correct
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if isinstance(model, PrincipiaAgent) and model.plasticity is not None:
                h_final = info["final_state"].h
                h_prev = info["final_state"].h_prev if info["final_state"].h_prev is not None else h_final
                acc_batch = float((logits.detach().argmax(dim=-1) == yb).float().mean().item())
                model.plasticity.step_update(
                    model.connectome.W_rec,
                    model.connectome.adj_mask,
                    h_prev.detach(),
                    h_final.detach(),
                    modulator=acc_batch - 0.25,
                )

            ep_loss += float(ce.item())
            steps += 1
        losses.append(ep_loss / max(1, steps))

    return {"train_loss_history": losses, "train_seconds": time.perf_counter() - t0}


@torch.no_grad()
def evaluate_sequence_classifier(model: nn.Module, X_eval: np.ndarray, y_eval: np.ndarray) -> dict[str, Any]:
    model.eval()
    xb = torch.from_numpy(X_eval)
    logits, info = model.forward_sequence(xb)
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    preds = probs.argmax(axis=-1)
    acc = float(np.mean(preds == y_eval))

    if isinstance(model, PrincipiaAgent) and model.self_model is not None and info.get("last_aux", {}).get("self_preds") is not None:
        preds = info["last_aux"]["self_preds"]
        confs = (preds["logit_confidence"] if "logit_confidence" in preds else preds["confidence"]).cpu().numpy()
    elif isinstance(info, dict) and "confidence" in info:
        confs = info["confidence"].cpu().numpy()
    else:
        confs = probs.max(axis=-1)

    return {"accuracy": acc, "probs": probs, "preds": preds, "confidences": confs}


def collect_gridworld_trajectories(
    n_episodes: int = 160,
    seed0: int = TRAIN0,
    size: int = 13,
    n_res: int = 5,
    max_steps: int = 60,
    use_oracle: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate padded sequence episodes + expert actions from TRAIN seed range only."""
    obs_list = []
    act_list = []
    mapper = MapperExpert(size=size, view=2)
    for ep in range(n_episodes):
        env = GridWorldEnv(seed=seed0 + ep, size=size, n_res=n_res, max_steps=max_steps)
        mapper.reset(env.pos)
        ep_obs = []
        ep_act = []
        o = env.obs()
        for _ in range(max_steps):
            a = bfs_oracle_action(env) if use_oracle else mapper.act(o, env.pos)
            ep_obs.append(o)
            ep_act.append(a)
            o, _, done, _ = env.step(a)
            if done:
                break
        if len(ep_obs) < max_steps:
            pad_n = max_steps - len(ep_obs)
            ep_obs.extend([np.zeros_like(ep_obs[0])] * pad_n)
            ep_act.extend([-100] * pad_n)  # ignore_index for CE
        obs_list.append(np.stack(ep_obs, axis=0))
        act_list.append(np.array(ep_act, dtype=np.int64))
    return np.stack(obs_list, axis=0), np.stack(act_list, axis=0)


def train_gridworld_agent(
    model: nn.Module,
    n_train_episodes: int = 180,
    epochs: int = 18,
    lr: float = 3e-3,
    seed: int = 0,
    teacher: nn.Module | None = None,
    dagger_rounds: int = 1,
) -> dict[str, Any]:
    """Train a recurrent GridWorld policy via behavior cloning + optional DAgger + teacher KD."""
    set_deterministic_seed(seed)
    t0 = time.perf_counter()
    X, Y = collect_gridworld_trajectories(n_episodes=n_train_episodes, seed0=TRAIN0 + seed * 1000)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def run_bc(xdata: np.ndarray, ydata: np.ndarray, n_ep: int) -> list[float]:
        rng = np.random.default_rng(seed)
        hist = []
        model.train()
        for _ in range(n_ep):
            perm = rng.permutation(len(xdata))
            tot = 0.0
            cnt = 0
            for s in range(0, len(xdata), 64):
                idx = perm[s : s + 64]
                xb = torch.from_numpy(xdata[idx])
                yb = torch.from_numpy(ydata[idx])
                opt.zero_grad()
                logits, info = model.forward_sequence(xb, return_all_steps=True)
                ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), ignore_index=-100)
                loss = ce
                if teacher is not None:
                    with torch.no_grad():
                        t_logits, _ = teacher.forward_sequence(xb, return_all_steps=True)
                    valid = (yb.reshape(-1) != -100)
                    if valid.any():
                        loss = 0.6 * ce + 0.4 * distillation_loss(
                            logits.reshape(-1, logits.shape[-1])[valid],
                            t_logits.reshape(-1, t_logits.shape[-1])[valid],
                        )
                if isinstance(info, dict) and "homeo_loss" in info:
                    loss = loss + 0.02 * info["homeo_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += float(ce.item())
                cnt += 1
            hist.append(tot / max(1, cnt))
        return hist

    losses = run_bc(X, Y, epochs)

    # Bounded batched DAgger round on training seeds only (using observable MapperExpert)
    for r in range(dagger_rounds):
        model.eval()
        n_dag = min(48, n_train_episodes // 2)
        envs = [GridWorldEnv(seed=TRAIN0 + seed * 1000 + 500 + r * 100 + ep) for ep in range(n_dag)]
        mappers = [MapperExpert(size=13, view=2) for _ in range(n_dag)]
        for env, mp in zip(envs, mappers):
            mp.reset(env.pos)
        max_T = envs[0].max_steps
        dag_x = np.zeros((n_dag, max_T, envs[0].obs().shape[0]), dtype=np.float32)
        dag_y = np.full((n_dag, max_T), -100, dtype=np.int64)
        done_flags = [False] * n_dag
        obs_cur = np.stack([e.obs() for e in envs], axis=0)

        if isinstance(model, PrincipiaAgent):
            st = model.init_state(n_dag)
            for t in range(max_T):
                if all(done_flags):
                    break
                for i in range(n_dag):
                    if not done_flags[i]:
                        dag_x[i, t] = obs_cur[i]
                        dag_y[i, t] = mappers[i].act(obs_cur[i], envs[i].pos)
                with torch.no_grad():
                    lg, st, _ = model.step(torch.from_numpy(obs_cur), state=st)
                    acts = torch.argmax(lg, dim=-1).numpy()
                next_obs = []
                for i in range(n_dag):
                    if not done_flags[i]:
                        no, _, d, _ = envs[i].step(int(acts[i]))
                        done_flags[i] = d
                        next_obs.append(no)
                    else:
                        next_obs.append(obs_cur[i])
                obs_cur = np.stack(next_obs, axis=0)
        else:
            st_b = None
            for t in range(max_T):
                if all(done_flags):
                    break
                for i in range(n_dag):
                    if not done_flags[i]:
                        dag_x[i, t] = obs_cur[i]
                        dag_y[i, t] = mappers[i].act(obs_cur[i], envs[i].pos)
                with torch.no_grad():
                    if hasattr(model, "step"):
                        lg, st_b = model.step(torch.from_numpy(obs_cur), st_b)
                    else:
                        lg, _ = model.forward_sequence(torch.from_numpy(obs_cur[:, None, :]))
                    acts = torch.argmax(lg, dim=-1).numpy()
                next_obs = []
                for i in range(n_dag):
                    if not done_flags[i]:
                        no, _, d, _ = envs[i].step(int(acts[i]))
                        done_flags[i] = d
                        next_obs.append(no)
                    else:
                        next_obs.append(obs_cur[i])
                obs_cur = np.stack(next_obs, axis=0)

        X = np.concatenate([X, dag_x], axis=0)
        Y = np.concatenate([Y, dag_y], axis=0)
        losses.extend(run_bc(X, Y, max(4, epochs // 3)))

    return {"train_loss_history": losses, "train_seconds": time.perf_counter() - t0, "train_episodes": len(X)}


@torch.no_grad()
def evaluate_gridworld_agent(
    model: nn.Module,
    n_episodes: int = 64,
    seed0: int = VAL0,
    noise: float = 0.0,
    dropout_p: float = 0.0,
    dynamic_obstacle: bool = False,
) -> dict[str, Any]:
    """Batched closed-loop GridWorld evaluation with zero oracle access."""
    model.eval()
    envs = [
        GridWorldEnv(seed=seed0 + ep, noise=noise, dropout_p=dropout_p, dynamic_obstacle=dynamic_obstacle)
        for ep in range(n_episodes)
    ]
    done_flags = [False] * n_episodes
    infos = [{"collected": 0, "success": False} for _ in range(n_episodes)]
    obs_cur = np.stack([e.obs() for e in envs], axis=0)
    max_T = envs[0].max_steps

    if isinstance(model, PrincipiaAgent):
        st = model.init_state(n_episodes)
        for _ in range(max_T):
            if all(done_flags):
                break
            lg, st, _ = model.step(torch.from_numpy(obs_cur), state=st)
            acts = torch.argmax(lg, dim=-1).numpy()
            next_obs = []
            for i in range(n_episodes):
                if not done_flags[i]:
                    no, _, d, info = envs[i].step(int(acts[i]))
                    done_flags[i] = d
                    infos[i] = info
                    next_obs.append(no)
                else:
                    next_obs.append(obs_cur[i])
            obs_cur = np.stack(next_obs, axis=0)
    else:
        st_b = None
        for _ in range(max_T):
            if all(done_flags):
                break
            if hasattr(model, "step"):
                lg, st_b = model.step(torch.from_numpy(obs_cur), st_b)
            else:
                lg, _ = model.forward_sequence(torch.from_numpy(obs_cur[:, None, :]))
            acts = torch.argmax(lg, dim=-1).numpy()
            next_obs = []
            for i in range(n_episodes):
                if not done_flags[i]:
                    no, _, d, info = envs[i].step(int(acts[i]))
                    done_flags[i] = d
                    infos[i] = info
                    next_obs.append(no)
                else:
                    next_obs.append(obs_cur[i])
            obs_cur = np.stack(next_obs, axis=0)

    successes = sum(int(inf["success"]) for inf in infos)
    collected_total = sum(int(inf["collected"]) for inf in infos)
    steps_list = [e.t for e in envs]

    return {
        "episodes": n_episodes,
        "success_rate": successes / max(1, n_episodes),
        "mean_collected": collected_total / max(1, n_episodes),
        "mean_steps": float(np.mean(steps_list)),
    }
