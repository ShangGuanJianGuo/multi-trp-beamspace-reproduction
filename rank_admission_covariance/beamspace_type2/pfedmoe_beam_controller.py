"""Proximal Personalized Federated MoE (pFedMoE) for Type-II Beamspace Closed-Loop Control.

Architecture (749 total params: 734 federated-shared + 15 locally personalized):
- Five lightweight federated-shared physical-view experts (trained via FedAvg across
  heterogeneous deployment clients: Regular-Central, Regular-Uniform, Shift-Uniform):
    * Expert 0 (QoS Guard & Deficit): dual-hypothesis margins, deficit & feasibility.
    * Expert 1 (Beamspace Geometry & Overlap): 2D-DFT energy capture, angular crowding & power.
    * Expert 2 (Dual-History Drift & Risk): 4-vs-8-frame drift divergence, risk & reserve level.
    * Expert 3 (Cross-Candidate Contrast): relative candidate margins & action identity.
    * Expert 4 (Joint Beam-Action Coupling): compact coupling of margins, overlap, drift & action.
- Factorized State + Scenario Router (eliminates small-sample slope overfitting while
  preserving genuine cross-scenario specialization):
    g_c(x) = G_shared(x_regime) + delta_c   ->   w_c(x) = softmax(tau * g_c(x))
  where G_shared (45 params, federated-shared) captures universal state-dependent expert
  routing, while ONLY 15 compact parameters remain locally personalized per client:
    * local_gate_prior (5): scenario-specific expert preference logits delta_c
    * local_expert_scale (5): mild per-expert scenario gain modulation
    * local_bias (5): scenario-specific residual calibration bias
  All 15 local parameters are proximal-regularized toward the federated consensus.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


# 33D strictly causal beamspace feature vector over the 6 active Type-II L=8 WMMSE actions:
#   0..9   (10D): pred_wk(0), peer_h0(1), peer_h1(2), mean_h0(3), mean_h1(4),
#                 worst_peer(5), worst_mean(6), deficit(7), model_qos(8), fallback(9)
#  10..21  (12D): wk_drift(10), peer_drift(11), mean_drift(12),
#                 cap_tot(13), cap_wk(14), cap_leak(15), wk_peer_ratio(16),
#                 beam_overlap(17), risk(18), mean_rank(19), power_load(20), reserve_sum(21)
#  22..32  (11D): rel_wk(22), rel_peer(23), rel_mean(24), reserve_peer(25), reserve_mean(26),
#                 6D action one-hot(27..32)
D_IN = 33

VIEW_GUARD = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)                          # 10D
VIEW_GEOM = (5, 6, 13, 14, 15, 16, 17, 20, 25, 26)                   # 10D
VIEW_DRIFT = (0, 5, 6, 10, 11, 12, 18, 21, 8, 7)                     # 10D
VIEW_CONTRAST = (22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)         # 11D
VIEW_COUPLING = (0, 5, 6, 17, 11, 13, 27, 28, 29, 30, 31, 32)        # 12D
PHYSICAL_VIEWS = (VIEW_GUARD, VIEW_GEOM, VIEW_DRIFT, VIEW_CONTRAST, VIEW_COUPLING)

EXPERT_NAMES = (
    "E0: Guard &\nDeficit",
    "E1: Beam\nGeometry",
    "E2: Drift &\nRisk",
    "E3: Action\nContrast",
    "E4: Joint\nCoupling",
)

# Compact 8D regime/state indicators fed to the shared state router
ROUTER_IDX = (5, 6, 10, 11, 13, 17, 18, 0)


class BeamspacePFedMoE(nn.Module):
    """749-parameter Proximal pFedMoE: 5 shared physical-view experts + factorized scenario router."""

    def __init__(self, hidden: int = 8, gate_temp: float = 0.5):
        super().__init__()
        self.gate_temp = float(gate_temp)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(len(v), hidden), nn.SiLU(), nn.Linear(hidden, 5))
            for v in PHYSICAL_VIEWS
        )
        # Shared state-dependent router (45 shared params)
        self.shared_router = nn.Linear(len(ROUTER_IDX), len(PHYSICAL_VIEWS))
        nn.init.zeros_(self.shared_router.weight)
        nn.init.zeros_(self.shared_router.bias)
        # Ultra-compact locally personalized scenario parameters (15 local params total)
        self.local_gate_prior = nn.Parameter(torch.zeros(len(PHYSICAL_VIEWS)))    # 5 params
        self.local_expert_scale = nn.Parameter(torch.zeros(len(PHYSICAL_VIEWS)))  # 5 params
        self.local_bias = nn.Parameter(torch.zeros(5))                            # 5 params

    def forward(
        self,
        x: torch.Tensor,
        base: torch.Tensor,
        uniform: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if uniform:
            w = torch.full(
                (len(x), len(PHYSICAL_VIEWS)),
                1.0 / len(PHYSICAL_VIEWS),
                device=x.device,
                dtype=x.dtype,
            )
            mod = torch.ones_like(w)
        else:
            logits = self.shared_router(x[:, ROUTER_IDX]) + self.local_gate_prior[None]
            w = torch.softmax(self.gate_temp * logits, dim=-1)
            mod = 1.0 + 0.25 * torch.tanh(self.local_expert_scale)[None]
        expert_out = torch.stack(
            [head(x[:, view]) for head, view in zip(self.experts, PHYSICAL_VIEWS)],
            dim=1,
        )
        delta = (expert_out * (w * mod)[..., None]).sum(dim=1) + self.local_bias
        center = base + delta[:, :3]
        lower = center[:, 1:] - nn.functional.softplus(delta[:, 3:] - 1.5)
        return center, lower, w


class MatchedBeamspaceMLP(nn.Module):
    """Fair FedPer-MLP baseline with STRICTLY MORE total (1,277 vs 749) & personal (55 vs 15) params."""

    def __init__(self, hidden1: int = 28, hidden2: int = 10):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(D_IN, hidden1),
            nn.SiLU(),
            nn.Linear(hidden1, hidden2),
            nn.SiLU(),
        )
        self.head = nn.Linear(hidden2, 5)  # 10*5 + 5 = 55 personal params (> 15 for pFedMoE)

    def forward(
        self,
        x: torch.Tensor,
        base: torch.Tensor,
        uniform: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        del uniform
        delta = self.head(self.trunk(x))
        center = base + delta[:, :3]
        lower = center[:, 1:] - nn.functional.softplus(delta[:, 3:] - 1.5)
        return center, lower, None


def is_personal_param(name: str, mode: str) -> bool:
    if mode == "pfedmoe":
        return name.startswith("local_")
    if mode == "fedper":
        return name.startswith("head.")
    return False


def parameter_ledger(model: nn.Module, mode: str) -> dict[str, int]:
    """Count total, federated-shared, and locally-personalized parameters + FP32 comm bytes."""
    total = sum(p.numel() for p in model.parameters())
    personal = sum(p.numel() for n, p in model.named_parameters() if is_personal_param(n, mode))
    shared = total - personal
    return dict(
        total_params=int(total),
        shared_params=int(shared),
        personal_params=int(personal),
        bytes_per_round_per_client_fp32=int(shared * 4),
    )


def train_federated_fold(
    client_tensors: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]],
    ctor,
    mode: str,
    config: dict,
    seed: int,
) -> dict[str, dict[str, torch.Tensor]]:
    """Train one CV fold under mode in {'local', 'global', 'fedper', 'pfedmoe'}."""
    torch.manual_seed(seed)
    clients = list(client_tensors.keys())
    init_state = ctor().state_dict()
    states = {c: {k: v.clone() for k, v in init_state.items()} for c in clients}
    global_ref = {k: v.clone() for k, v in init_state.items()}

    q = float(config["lower_quantile"])
    asym_w = float(config["asymmetric_weight"])
    prox = float(config["prox"])
    rounds = int(config["rounds"])
    local_epochs = int(config["local_epochs"])
    batch_size = int(config["batch_size"])
    lr = float(config["lr"])
    wd = float(config["weight_decay"])

    for rnd in range(rounds):
        updated = {}
        weights = {}
        for idx_c, client in enumerate(clients):
            x, base, y, n_win = client_tensors[client]
            net = ctor()
            net.load_state_dict(states[client])
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
            gen = torch.Generator().manual_seed(seed + 31 * rnd + idx_c + 1)

            for _ in range(local_epochs):
                perm = torch.randperm(len(y), generator=gen)
                for batch in perm.split(batch_size):
                    opt.zero_grad()
                    mu, lo, _ = net(x[batch], base[batch])
                    err_vec = nn.functional.smooth_l1_loss(mu, y[batch], beta=0.20, reduction="none")
                    reg_loss = (0.8 * err_vec[:, 0] + 1.1 * err_vec[:, 1] + 1.1 * err_vec[:, 2]).mean() / 3.0
                    tail = y[batch, 1:] - lo
                    pinball = torch.maximum(q * tail, (q - 1.0) * tail).mean()
                    loss = reg_loss + asym_w * pinball

                    if mode in ("pfedmoe", "fedper") and prox > 0.0:
                        reg_prox = torch.tensor(0.0, dtype=x.dtype)
                        for name, param in net.named_parameters():
                            if is_personal_param(name, mode):
                                reg_prox = reg_prox + ((param - global_ref[name]) ** 2).sum()
                        loss = loss + 0.5 * prox * reg_prox

                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()

            updated[client] = {k: v.detach().clone() for k, v in net.state_dict().items()}
            weights[client] = float(n_win)

        if mode == "local":
            states = updated
            continue

        total_w = sum(weights.values())
        avg_state = {
            k: sum((weights[c] / total_w) * updated[c][k] for c in clients)
            for k in init_state
        }
        global_ref = {k: v.clone() for k, v in avg_state.items()}

        if mode == "global":
            states = {c: {k: v.clone() for k, v in avg_state.items()} for c in clients}
        else:
            for c in clients:
                states[c] = {
                    k: (updated[c][k].clone() if is_personal_param(k, mode) else avg_state[k].clone())
                    for k in init_state
                }

    return states


def select_closed_loop_action(
    pred_center: np.ndarray,
    pred_lower: np.ndarray,
    safety_tau: float = 0.0,
) -> int:
    """Closed-loop risk-gated beamspace action selection for one window."""
    worst_lower = np.minimum(pred_lower[:, 0], pred_lower[:, 1])
    admissible = (pred_lower[:, 0] >= safety_tau) & (pred_lower[:, 1] >= safety_tau)
    if np.any(admissible):
        scores = np.where(admissible, pred_center[:, 0], -np.inf)
        return int(np.argmax(scores))
    return int(np.argmax(worst_lower))
