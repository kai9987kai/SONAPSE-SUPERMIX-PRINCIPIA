"""Unified SONAPSE-SUPERMIX-PRINCIPIA neural architecture with full component ablation support."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from principia.attractors.memory import AssociativeAttractorMemory
from principia.config import PrincipiaConfig
from principia.core.connectome import AdaptiveSpatialConnectome
from principia.epistemic.reasoner import EpistemicReasoningModule
from principia.geometry.manifolds import GeometricLatentLayer
from principia.homeostasis.regulator import HomeostaticRegulator
from principia.oscillators.kuramoto import KuramotoOscillatorLayer
from principia.recursion.bounded import BoundedRecursiveProcessor
from principia.resonance.fields import SpatialNeuralField
from principia.self_model.telos import FunctionalSelfModel
from principia.plasticity.rules import LocalPlasticityEngine


@dataclass
class PrincipiaStepState:
    h: torch.Tensor
    theta: torch.Tensor | None = None
    delay_buffer: torch.Tensor | None = None
    h_prev: torch.Tensor | None = None


class PrincipiaAgent(nn.Module):
    """Modular recursive, resonant, adaptive cybernetic neural architecture.

    Every major subsystem can be enabled or ablated independently via PrincipiaConfig.
    """

    def __init__(self, cfg: PrincipiaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        N = cfg.hidden_dim

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(cfg.seed))
            self._build_modules(cfg, N)

    def _build_modules(self, cfg: PrincipiaConfig, N: int) -> None:
        self.connectome = AdaptiveSpatialConnectome(
            input_dim=cfg.input_dim,
            n_neurons=N,
            topology_family=cfg.topology_family,
            density=cfg.connection_density,
            excitatory_fraction=cfg.excitatory_fraction,
            dt=cfg.dt,
            tau_min=cfg.tau_min,
            tau_max=cfg.tau_max,
            max_delay=cfg.max_delay,
            use_delays=cfg.use_delays,
            activation=cfg.activation,
            seed=cfg.seed,
        )

        self.resonance = (
            SpatialNeuralField(
                coords=self.connectome.coords,
                kernel=cfg.field_kernel,
                field_range=cfg.field_range,
                alpha=cfg.field_alpha,
                accel=cfg.field_accel,
                knn=cfg.field_knn,
            )
            if cfg.use_resonance
            else None
        )

        self.oscillator = (
            KuramotoOscillatorLayer(
                n_neurons=N,
                adj_mask=self.connectome.adj_mask,
                coupling=cfg.kuramoto_coupling,
                freq_mean=cfg.freq_mean,
                freq_std=cfg.freq_std,
                phase_steps=cfg.phase_steps,
                seed=cfg.seed + 17,
            )
            if cfg.use_oscillators
            else None
        )

        self.attractor = (
            AssociativeAttractorMemory(
                dim=N,
                n_slots=max(4, cfg.attractor_slots),
                beta=cfg.attractor_beta,
                n_steps=cfg.attractor_steps,
                blend=cfg.attractor_blend,
            )
            if cfg.use_attractors and cfg.attractor_slots > 0
            else None
        )

        self.geometry = (
            GeometricLatentLayer(dim=N, geometry_type=cfg.geometry_type, c=cfg.hyperbolic_c)
            if cfg.use_geometry
            else None
        )

        self.self_model = FunctionalSelfModel(hidden_dim=N) if cfg.use_self_model else None
        self.self_dim = 32
        self.recursion = (
            BoundedRecursiveProcessor(
                hidden_dim=N,
                self_dim=self.self_dim,
                max_depth=cfg.max_recursion_depth,
                halt_tol=cfg.recursion_halt_tol,
                uncertainty_threshold=cfg.uncertainty_halt_threshold,
            )
            if cfg.use_recursion
            else None
        )

        self.homeostasis = (
            HomeostaticRegulator(
                n_neurons=N,
                target_activity=cfg.target_activity,
                adaptive_target=cfg.adaptive_target,
                weight_decay=cfg.homeo_weight_decay,
                ei_balance_strength=cfg.ei_balance_strength,
            )
            if cfg.use_homeostasis
            else None
        )

        self.plasticity = (
            LocalPlasticityEngine(
                n_neurons=N,
                rule=cfg.plasticity_rule,
                lr=cfg.local_lr,
                weight_clip=cfg.weight_clip,
            )
            if cfg.use_local_plasticity
            else None
        )

        self.epistemic = EpistemicReasoningModule(input_dim=N) if cfg.use_epistemic else None

        # World-model next-observation & action heads
        self.policy_head = nn.Linear(N, cfg.output_dim)
        self.world_pred_head = nn.Linear(N, cfg.input_dim)
        self.value_head = nn.Linear(N, 1)

    def init_state(self, batch_size: int, device: torch.device | None = None) -> PrincipiaStepState:
        dev = device or self.connectome.W_rec.device
        N = self.cfg.hidden_dim
        h = torch.zeros(batch_size, N, device=dev)
        theta = self.oscillator.init_phase(batch_size, device=dev) if self.oscillator is not None else None
        delay_buf = (
            torch.zeros(batch_size, self.connectome.max_delay, N, device=dev) if self.connectome.use_delays else None
        )
        return PrincipiaStepState(h=h, theta=theta, delay_buffer=delay_buf, h_prev=h.clone())

    def step(
        self,
        x: torch.Tensor,
        state: PrincipiaStepState | None = None,
        budget_steps: int | None = None,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, PrincipiaStepState, dict[str, Any]]:
        if state is None:
            state = self.init_state(x.shape[0], device=x.device)

        h = state.h
        theta = state.theta

        # 1. Oscillator dynamics & phase-dependent routing
        phase_gate = None
        osc_R = None
        if self.oscillator is not None and theta is not None:
            theta = self.oscillator.step(theta, h=h, adj_override=self.connectome.adj_mask)
            phase_gate = self.oscillator.phase_routing_gate(theta)
            osc_R = self.oscillator.order_parameter(theta)

        # 2. Simulated spatial neural field
        field_drive = None
        if self.resonance is not None:
            field_drive = self.resonance(h, theta=theta, active_mask=self.connectome.active_mask)

        # 3. Connectome continuous-time step
        h_next, next_buf = self.connectome.step(
            x=x,
            h=h,
            field_input=field_drive,
            phase_gate=phase_gate,
            delay_buffer=state.delay_buffer,
        )

        # 4. Geometric latent mapping
        if self.geometry is not None:
            h_next = self.geometry(h_next)

        # 5. Attractor memory retrieval & bounded recursive refinement
        mem_info: dict[str, Any] = {}
        rec_info: dict[str, Any] = {"steps_taken": 1}
        self_preds: dict[str, torch.Tensor] | None = None

        if self.recursion is not None:
            x_proj = torch.tanh(self.connectome.W_in(x))
            m_fn = (
                self.attractor.retrieve
                if (self.attractor is not None and self.cfg.attractor_mode == "per_step")
                else None
            )
            sm_arg = None if self.cfg.self_model_decoupled else self.self_model
            h_next, rec_info = self.recursion(
                z0=h_next,
                x_proj=x_proj,
                m_fn=m_fn,
                self_model=sm_arg,
                budget_steps=budget_steps,
            )
            self_preds = rec_info.get("self_preds")
            mem_info = rec_info.get("memory_info", {})
        else:
            if self.attractor is not None and self.cfg.attractor_mode == "per_step":
                h_next, mem_info = self.attractor.retrieve(h_next)
            if self.self_model is not None and not self.cfg.self_model_decoupled:
                nov = mem_info.get("novelty")
                self_preds = self.self_model(h_next, h, mem_novelty=nov, osc_R=osc_R)

        # 6. Output heads
        logits = self.policy_head(h_next)
        if self.self_model is not None and self.cfg.self_model_decoupled:
            nov = mem_info.get("novelty")
            self_preds = self.self_model(h_next.detach(), h.detach(), mem_novelty=nov, osc_R=osc_R)
            self_preds["logit_confidence"] = self.self_model.calibrate_from_logits(logits, h_next, h)
        next_state = PrincipiaStepState(h=h_next, theta=theta, delay_buffer=next_buf, h_prev=h)

        aux: dict[str, Any] = {}
        if return_aux:
            aux["logits"] = logits
            aux["world_pred"] = self.world_pred_head(h_next)
            aux["value"] = self.value_head(h_next).squeeze(-1)
            aux["osc_R"] = osc_R
            aux["field_drive"] = field_drive
            aux["memory_info"] = mem_info
            aux["recursion_info"] = rec_info
            aux["self_preds"] = self_preds
            if self.epistemic is not None:
                aux["epistemic"] = self.epistemic(h_next)
            if self.homeostasis is not None:
                aux["homeo_loss"] = self.homeostasis.homeostatic_loss(
                    h_next, self.connectome.effective_weights(), self.connectome.dale_signs
                )
        return logits, next_state, aux

    def forward_sequence(
        self,
        xs: torch.Tensor,
        return_all_steps: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Process input sequence xs of shape (B, T, input_dim)."""
        B, T, _ = xs.shape
        state = self.init_state(B, device=xs.device)
        logits_seq = []
        homeo_losses = []
        self_losses = []
        last_aux: dict[str, Any] = {}

        for t in range(T):
            logits, state, aux = self.step(xs[:, t, :], state=state, return_aux=True)
            logits_seq.append(logits)
            if "homeo_loss" in aux:
                homeo_losses.append(aux["homeo_loss"])
            if self.self_model is not None and t + 1 < T and aux.get("self_preds") is not None:
                # Predict step t -> check at step t+1 via world/latent self-consistency
                pass
            if t > 0 and self.self_model is not None and last_aux.get("self_preds") is not None:
                self_losses.append(self.self_model.self_model_loss(last_aux["self_preds"], state.h))
            last_aux = aux

        if self.attractor is not None and self.cfg.attractor_mode == "post_integration":
            h_refined, att_info = self.attractor.retrieve(state.h)
            state = PrincipiaStepState(h=h_refined, theta=state.theta, delay_buffer=state.delay_buffer, h_prev=state.h)
            logits_final = self.policy_head(h_refined)
            if return_all_steps:
                logits_seq[-1] = logits_final
            else:
                logits_seq[-1] = logits_final
            last_aux["memory_info"] = att_info
            if self.self_model is not None and self.cfg.self_model_decoupled:
                last_aux["self_preds"] = self.self_model(h_refined.detach(), state.h_prev.detach())
                last_aux["self_preds"]["logit_confidence"] = self.self_model.calibrate_from_logits(
                    logits_final, h_refined, state.h_prev
                )

        out = torch.stack(logits_seq, dim=1) if return_all_steps else logits_seq[-1]
        info: dict[str, Any] = {
            "final_state": state,
            "last_aux": last_aux,
            "homeo_loss": torch.stack(homeo_losses).mean() if homeo_losses else torch.tensor(0.0, device=xs.device),
            "self_model_loss": torch.stack(self_losses).mean() if self_losses else torch.tensor(0.0, device=xs.device),
        }
        return out, info

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
