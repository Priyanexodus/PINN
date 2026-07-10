"""
Physics-Informed Neural Network (PINN) surrogate for coupled drying-induced
shrinkage of a viscoelastic material (tomato slice), reproducing:

    Manavi, Fattahi, Becker (2025), "Surrogate modeling of shrinkage due to
    drying using physics-informed machine learning method",
    Phys. Fluids 37, 073134.  https://doi.org/10.1063/5.0274073

Four separate feed-forward networks are trained, exactly as specified in
Eq. (23) of the paper:

    N_T(xi, tau)      -> T(xi,tau)      temperature
    N_M(xi, tau)      -> M(xi,tau)      moisture content
    N_sigma(xi, tau)  -> sigma(xi,tau)  viscoelastic stress
    N_l(tau)          -> l(tau)         (shrinkage) front position, xi-independent

The training is UNSUPERVISED in the PINN sense (no labeled interior data):
the loss is built entirely from the non-dimensional PDE residuals, boundary
conditions and initial conditions of Eqs. (10)-(18) of the paper -- this is
the k1...k11 weighted loss of Eq. (24). The companion FD solver script
(hpds_drying_solver.py / hpds_drying_dataset.csv already in this project) is
used ONLY at the end, as an a-posteriori validation set, exactly the role
played by the literature reference solution (Emami et al. 2020) in the
paper's own Fig. 1.

Governing non-dimensional equations reproduced here (paper Eqs. 10-18):

  dM/ds = (1/l^2) d2M/dn2 + (n/l)(dl/ds) dM/dn + (Dvnon/l^2) d2sigma/dn2      (10)
  dT/ds = (Le/l^2) d2T/dn2 + (n/l)(dl/ds) dT/dn                              (11)
  dsigma/ds + Enon*sigma =
        (n/l)(dl/ds)[munon*aT*(Tair-T0) dT/dn + munon*aM*M0 dM/dn + dsigma/dn]
        - munon*aT*(Tair-T0) dT/ds - munon*aM*M0 dM/ds                      (12)
  n=0:  dT/dn = 0,  dM/dn = 0                                                (15)
  n=1: -dM/dn - Dvnon*dsigma/dn = l*Bim*(M - Me/M0)                         (16)
  n=1: -dT/dn + K*dM/dn = l*Bi*(T_sur - 1)                                  (17)
  dl/ds = (M0/l) * dM/dn |_{n=1}                                            (18)
  IC:   M(n,0)=1, T(n,0)=0, sigma(n,0)=1, l(0)=1                            (14)

Notes on ambiguous OCR'd terms in Eq. (24) of the source PDF
-------------------------------------------------------------
The scanned paper's Eq. (24) (the k1...k11 loss) has a badly OCR'd k4 term
that appears to contain a stray "- v*dsigma/dn" fragment inside the
temperature-BC term. Equation (17), which is unambiguous elsewhere in the
same PDF, has no stress term at all. We therefore implement k4 as the
literal residual of Eq. (17). This is documented here rather than silently
guessed at, in keeping with the reconstruction philosophy already used in
hpds_drying_solver.py for this same source material.

Physical parameters below are taken directly from Table 1 of the paper
(reproduced identically in hpds_drying_solver.py's Params dataclass, which
generated the validation dataset), so PINN predictions can be compared
apples-to-apples against that FD reference solution.
"""

from __future__ import annotations
import math
import time
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 0. Device
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float32)


# ---------------------------------------------------------------------------
# 1. Physical / non-dimensional parameters (Table 1 & Table 2 of the paper)
# ---------------------------------------------------------------------------
@dataclass
class Params:
    # Table 1 dimensional inputs
    D0: float = 8e-10
    alpha: float = 4e-9
    Dv: float = 8e-12
    Hv: float = 2.3e9
    mu: float = 1e4
    beta0: float = 5.23e5
    beta1: float = 1.704
    gamma0: float = 2.4e5
    gamma1: float = 2.8e-4
    gamma: float = 1e-1
    Tair: float = 60.0
    T0: float = 0.0
    M0: float = 0.8
    Me: float = 0.1
    sigma0: float = 5e-2
    L0: float = 5e-3
    h: float = 30.0
    hm: float = 2e-6
    k: float = 0.475
    alphaT: float = 1e-5     # d(strain)/dT
    alphaM: float = 1e-5     # d(strain)/dM
    kelvin_offset: float = 273.15

    # Table 2 non-dimensional numbers
    Le: float = 5.0
    Dvnon: float = 6.25e-4
    Bim: float = 12.5
    Bi: float = 0.3

    # Domain
    tau_f: float = 2.5

    def __post_init__(self):
        # K (called "lam" in hpds_drying_solver.py), Eq. (13)
        self.K = self.Hv * self.D0 * self.M0 / (self.k * (self.Tair - self.T0))


P = Params()


# ---------------------------------------------------------------------------
# 2. Constitutive relations, torch/autograd-compatible (mirrors solver.py)
# ---------------------------------------------------------------------------
def D_nondim(f: torch.Tensor, p: Params = P) -> torch.Tensor:
    """Non-dimensional Arrhenius diffusivity D(T)/D0. f is non-dim temperature."""
    T_C = p.T0 + f * (p.Tair - p.T0)
    T_K = T_C + p.kelvin_offset
    return torch.exp(-p.gamma / T_K)


def young_modulus(g: torch.Tensor, f: torch.Tensor, p: Params = P) -> torch.Tensor:
    """Dimensional Young's modulus E = E_M + E_T (Pa)."""
    M_dim = g * p.M0
    T_dim = p.T0 + f * (p.Tair - p.T0)
    E_M = p.beta0 * torch.exp(-p.beta1 * M_dim)
    E_T = p.gamma0 * (1.0 - p.gamma1 * T_dim)
    return E_M + E_T


def Enon_munon(g: torch.Tensor, f: torch.Tensor, l: torch.Tensor, p: Params = P):
    """Enon = E*L(tau)^2/(D0*mu); munon = E/sigma0.
    Uses the CURRENT (shrunk) length L(tau)=l*L0, matching the convention
    used in hpds_drying_solver.py so PINN and FD reference are comparable."""
    E = young_modulus(g, f, p)
    L_dim = l * p.L0
    Enon = E * L_dim ** 2 / (p.D0 * p.mu)
    munon = E / p.sigma0
    return Enon, munon


# ---------------------------------------------------------------------------
# Characteristic reference scale for the stress residual (Eq. 12)
#
# WHY THIS EXISTS: with this parameter set, Enon = E*L(tau)^2/(D0*mu) and
# munon = E/sigma0 evaluate to O(1e6)-O(1e7) (E ~ 3-7e5 Pa from the
# beta/gamma Young's-modulus law, sigma0 = 5e-2 Pa -- a genuinely stiff
# non-dimensional regime here, not a coding bug). Squaring a raw residual
# with O(1e6) coefficients produces an O(1e12) loss term that swamps every
# other term in Eq. (24) and destabilizes Adam from step 1 -- the same
# unit-scale failure mode already identified in losses.py for the cardamom
# PINN's Robin BC term. The fix applied there is reused here: divide the
# whole stress-PDE residual through by a FIXED characteristic scale (Enon
# evaluated at the reference state M=1, T=0, l=1) before squaring. This is
# a valid non-dimensionalization -- it does not move the zero of the
# residual, only rescales its units -- and it brings k3's internal terms
# back down to O(1)-O(10).
# ---------------------------------------------------------------------------
with torch.no_grad():
    _E_ref = young_modulus(torch.tensor([[1.0]]), torch.tensor([[0.0]]), P).item()
STRESS_RESIDUAL_SCALE = _E_ref * P.L0 ** 2 / (P.D0 * P.mu)   # == Enon at the reference state


# ---------------------------------------------------------------------------
# 3. Networks -- Eq. (23): six hidden layers x 100 neurons, tanh activation
#    (matches the paper's stated architecture)
# ---------------------------------------------------------------------------
def make_mlp(in_dim: int, n_hidden: int = 6, width: int = 100) -> nn.Module:
    layers = []
    d = in_dim
    for _ in range(n_hidden):
        layers += [nn.Linear(d, width), nn.Tanh()]
        d = width
    layers += [nn.Linear(d, 1)]
    net = nn.Sequential(*layers)
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)
    return net


L_FLOOR = 0.05  # physical floor: shrinkage reduces length but never to zero


class ShrinkagePINN(nn.Module):
    """Bundles the four networks of Eq. (23).

    net_l's raw output is passed through a bounded, strictly-positive
    reparameterization l = L_FLOOR + (1-L_FLOOR)*sigmoid(raw) in (L_FLOOR, 1].
    Several residuals (Eq. 10-12, 18) divide by l or l^2; an unconstrained
    MLP can wander into l<=0 early in training, which blows up 1/l and 1/l^2
    to +-inf (this is exactly what produced the 1e12 loss spike at epoch 1
    in the unconstrained smoke test) -- the same class of failure as the
    solver's own `l_new = max(l_new, 1e-6)` guard against blow-up, applied
    here as a differentiable reparameterization instead of a hard clamp so
    gradients still flow.
    """

    def __init__(self):
        super().__init__()
        self.net_T = make_mlp(2)      # (xi, tau) -> T
        self.net_M = make_mlp(2)      # (xi, tau) -> M
        self.net_sigma = make_mlp(2)  # (xi, tau) -> sigma
        self.net_l_raw = make_mlp(1)  # (tau)     -> raw, squashed below

    def net_l(self, tau: torch.Tensor) -> torch.Tensor:
        raw = self.net_l_raw(tau)
        return L_FLOOR + (1.0 - L_FLOOR) * torch.sigmoid(raw)

    def forward(self, xi: torch.Tensor, tau: torch.Tensor):
        x = torch.cat([xi, tau], dim=1)
        T = self.net_T(x)
        M = self.net_M(x)
        sigma = self.net_sigma(x)
        l = self.net_l(tau)
        return T, M, sigma, l


# ---------------------------------------------------------------------------
# 4. Collocation sampling
# ---------------------------------------------------------------------------
def sample_points(n_interior=8000, n_bc=1000, n_ic=1000, tau_f=P.tau_f, device=device):
    xi_f = torch.rand(n_interior, 1, device=device, requires_grad=True)
    tau_f_ = torch.rand(n_interior, 1, device=device, requires_grad=True) * tau_f

    xi_0 = torch.zeros(n_bc, 1, device=device, requires_grad=True)
    tau_0b = torch.rand(n_bc, 1, device=device, requires_grad=True) * tau_f

    xi_1 = torch.ones(n_bc, 1, device=device, requires_grad=True)
    tau_1b = torch.rand(n_bc, 1, device=device, requires_grad=True) * tau_f

    xi_ic = torch.rand(n_ic, 1, device=device, requires_grad=True)
    tau_ic = torch.zeros(n_ic, 1, device=device, requires_grad=True)

    tau_l0 = torch.zeros(1, 1, device=device, requires_grad=True)

    return dict(xi_f=xi_f, tau_f=tau_f_, xi_0=xi_0, tau_0b=tau_0b,
                xi_1=xi_1, tau_1b=tau_1b, xi_ic=xi_ic, tau_ic=tau_ic,
                tau_l0=tau_l0)


def grad(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                                create_graph=True, retain_graph=True)[0]


# ---------------------------------------------------------------------------
# 5. Residuals -> the 11 named loss terms of Eq. (24)
# ---------------------------------------------------------------------------
def compute_losses(model: ShrinkagePINN, pts: dict, p: Params = P):
    losses = {}

    # ---- interior PDE residuals: k1 (moisture, Eq.10), k2 (temp, Eq.11),
    #      k3 (stress, Eq.12) ----
    xi, tau = pts["xi_f"], pts["tau_f"]
    T, M, S, l = model(xi, tau)

    dM_dtau = grad(M, tau)
    dM_dxi = grad(M, xi)
    d2M_dxi2 = grad(dM_dxi, xi)

    dT_dtau = grad(T, tau)
    dT_dxi = grad(T, xi)
    d2T_dxi2 = grad(dT_dxi, xi)

    dS_dtau = grad(S, tau)
    dS_dxi = grad(S, xi)
    d2S_dxi2 = grad(dS_dxi, xi)

    l_at_tau = model.net_l(tau)
    dl_dtau = grad(l_at_tau, tau)

    l2 = l_at_tau ** 2

    res_M = (dM_dtau
             - (1.0 / l2) * d2M_dxi2
             - (xi / l_at_tau) * dl_dtau * dM_dxi
             - (p.Dvnon / l2) * d2S_dxi2)
    losses["k1_moisture_pde"] = torch.mean(res_M ** 2)

    res_T = (dT_dtau
             - (p.Le / l2) * d2T_dxi2
             - (xi / l_at_tau) * dl_dtau * dT_dxi)
    losses["k2_temperature_pde"] = torch.mean(res_T ** 2)

    Enon, munon = Enon_munon(M, T, l_at_tau, p)
    conv = (xi / l_at_tau) * dl_dtau * (
        munon * p.alphaT * (p.Tair - p.T0) * dT_dxi
        + munon * p.alphaM * p.M0 * dM_dxi
        + dS_dxi
    )
    res_sigma = (dS_dtau + Enon * S - conv
                 + munon * p.alphaT * (p.Tair - p.T0) * dT_dtau
                 + munon * p.alphaM * p.M0 * dM_dtau)
    # non-dimensionalize by the fixed reference scale (see STRESS_RESIDUAL_SCALE
    # docstring above) before squaring -- otherwise this single term (with
    # Enon, munon ~ O(1e6)-O(1e7)) dominates all other terms in Eq. (24) by
    # 6+ orders of magnitude and destabilizes training from step 1.
    res_sigma_nd = res_sigma / STRESS_RESIDUAL_SCALE
    losses["k3_stress_pde"] = torch.mean(res_sigma_nd ** 2)

    # ---- xi=0 Neumann symmetry BCs: k6 (temp), k7 (moisture), Eq.(15) ----
    xi0, tau0b = pts["xi_0"], pts["tau_0b"]
    T0n, M0n, S0n, _ = model(xi0, tau0b)
    dT0_dxi = grad(T0n, xi0)
    dM0_dxi = grad(M0n, xi0)
    losses["k6_bc_temp_center"] = torch.mean(dT0_dxi ** 2)
    losses["k7_bc_moist_center"] = torch.mean(dM0_dxi ** 2)

    # ---- xi=1 Robin BCs: k4 (temp, Eq.17), k5 (moisture, Eq.16) ----
    xi1, tau1b = pts["xi_1"], pts["tau_1b"]
    T1, M1, S1, _ = model(xi1, tau1b)
    l1 = model.net_l(tau1b)
    dT1_dxi = grad(T1, xi1)
    dM1_dxi = grad(M1, xi1)
    dS1_dxi = grad(S1, xi1)

    res_bc_T = (-dT1_dxi + p.K * dM1_dxi - l1 * p.Bi * (T1 - 1.0))
    losses["k4_bc_temp_surface"] = torch.mean(res_bc_T ** 2)

    res_bc_M = (-dM1_dxi - p.Dvnon * dS1_dxi
                - l1 * p.Bim * (M1 - p.Me / p.M0))
    losses["k5_bc_moist_surface"] = torch.mean(res_bc_M ** 2)

    # ---- moving-front ODE, Eq.(18): dl/ds = (M0/l) dM/dn |_{n=1} ----
    dl1_dtau = grad(l1, tau1b)
    res_front = dl1_dtau - (p.M0 / l1) * dM1_dxi
    losses["k_front_ode"] = torch.mean(res_front ** 2)

    # ---- initial conditions: k8 (M), k9 (sigma), k10 (T), k11 (l) ----
    xi_ic, tau_ic = pts["xi_ic"], pts["tau_ic"]
    T_ic, M_ic, S_ic, _ = model(xi_ic, tau_ic)
    losses["k8_ic_moisture"] = torch.mean((M_ic - 1.0) ** 2)
    losses["k9_ic_stress"] = torch.mean((S_ic - 1.0) ** 2)
    losses["k10_ic_temp"] = torch.mean((T_ic - 0.0) ** 2)

    l_ic = model.net_l(pts["tau_l0"])
    losses["k11_ic_length"] = torch.mean((l_ic - 1.0) ** 2)

    return losses


# ---------------------------------------------------------------------------
# 6. Adaptive loss weighting (gradient-norm balancing) with a hard ceiling
#    clamp -- this is the exact failure mode already documented for the
#    cardamom-drying PINN project (unclamped hat_lam can spike); we apply
#    the fix from the start here.
# ---------------------------------------------------------------------------
LAM_MIN = 1e-2
LAM_MAX = 1e3


class AdaptiveWeights:
    def __init__(self, names, momentum=0.9):
        self.names = names
        self.momentum = momentum
        self.lam = {n: 1.0 for n in names}

    @torch.no_grad()
    def _grad_norm(self, loss_term, params):
        if loss_term.item() == 0.0:
            return 0.0
        grads = torch.autograd.grad(loss_term, params, retain_graph=True,
                                     allow_unused=True, create_graph=False)
        sq = 0.0
        for g in grads:
            if g is not None:
                sq += torch.sum(g ** 2).item()
        return math.sqrt(sq)

    def update(self, losses: dict, shared_params):
        # hat_lam_i = max_j(||grad L_j||) / (||grad L_i|| + eps), clamped
        norms = {n: self._grad_norm(losses[n], shared_params) for n in self.names}
        max_norm = max(norms.values()) if norms else 1.0
        eps = 1e-8
        for n in self.names:
            hat_lam = max_norm / (norms[n] + eps)
            hat_lam = min(max(hat_lam, LAM_MIN), LAM_MAX)   # <- the clamp
            self.lam[n] = self.momentum * self.lam[n] + (1 - self.momentum) * hat_lam

    def weighted_sum(self, losses: dict):
        return sum(self.lam[n] * losses[n] for n in self.names)


# ---------------------------------------------------------------------------
# 7. Validation against the FD reference dataset
#    (hpds_drying_dataset.csv, produced by hpds_drying_solver.py)
# ---------------------------------------------------------------------------
def validate(model: ShrinkagePINN, csv_path: str, device=device):
    df = pd.read_csv(csv_path)
    xi = torch.tensor(df["xi"].values, dtype=torch.float32, device=device).view(-1, 1)
    tau = torch.tensor(df["tau"].values, dtype=torch.float32, device=device).view(-1, 1)
    with torch.no_grad():
        T_pred, M_pred, S_pred, l_pred = model(xi, tau)
    g_true = torch.tensor(df["g"].values, dtype=torch.float32, device=device).view(-1, 1)
    f_true = torch.tensor(df["f"].values, dtype=torch.float32, device=device).view(-1, 1)
    s_true = torch.tensor(df["sigma"].values, dtype=torch.float32, device=device).view(-1, 1)
    l_true = torch.tensor(df["l"].values, dtype=torch.float32, device=device).view(-1, 1)

    def rmse(a, b):
        return torch.sqrt(torch.mean((a - b) ** 2)).item()

    return {
        "RMSE_moisture": rmse(M_pred, g_true),
        "RMSE_temperature": rmse(T_pred, f_true),
        "RMSE_stress": rmse(S_pred, s_true),
        "RMSE_length": rmse(l_pred, l_true),
    }


# ---------------------------------------------------------------------------
# 8. Training loop
# ---------------------------------------------------------------------------
def train(n_epochs=10_000, n_interior=8000, n_bc=1000, n_ic=1000,
          lr_start=1e-3, lr_end=1e-5, reweight_every=100,
          csv_val_path="/home/priyan/physicsnemo/PINN/hpds_drying_dataset.csv",
          log_every=200, resample_every=1,
          checkpoint_path: str | None = None,
          warmstart_lam: dict | None = None):
    """Train (or fine-tune) the PINN.

    Parameters
    ----------
    checkpoint_path : str, optional
        If given, load a previously saved state-dict from this path before
        training starts.  Useful for continuation / fine-tuning runs.
    warmstart_lam : dict, optional
        Override the initial adaptive weight(s) for specific loss terms before
        epoch 1.  Keys must be valid loss-term names.  Example::

            warmstart_lam={"k8_ic_moisture": 5.0, "k5_bc_moist_surface": 3.0}

        The adaptive updater will then evolve these weights from the given
        starting point rather than from the default value of 1.0.  This is
        the recommended way to bias the optimiser toward under-satisfied
        constraints without hard-coding a fixed weight schedule.
    """

    model = ShrinkagePINN().to(device)

    # ---- optional: resume from a previous checkpoint ----
    if checkpoint_path is not None:
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state)
        print(f"  Loaded checkpoint: {checkpoint_path}")

    names = ["k1_moisture_pde", "k2_temperature_pde", "k3_stress_pde",
              "k4_bc_temp_surface", "k5_bc_moist_surface",
              "k6_bc_temp_center", "k7_bc_moist_center",
              "k_front_ode",
              "k8_ic_moisture", "k9_ic_stress", "k10_ic_temp", "k11_ic_length"]
    aw = AdaptiveWeights(names)

    # ---- optional: warm-start specific adaptive weights ----
    if warmstart_lam:
        for k, v in warmstart_lam.items():
            if k not in aw.lam:
                raise ValueError(f"warmstart_lam key '{k}' is not a recognised loss term")
            aw.lam[k] = float(v)
        print(f"  Warm-started adaptive weights: { {k: f'{v:.2f}' for k, v in warmstart_lam.items()} }")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr_start)
    gamma_decay = (lr_end / lr_start) ** (1.0 / n_epochs)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma_decay)

    shared_params = list(model.parameters())
    pts = sample_points(n_interior, n_bc, n_ic)

    t0 = time.time()
    for epoch in range(1, n_epochs + 1):
        if resample_every and epoch % resample_every == 0:
            pts = sample_points(n_interior, n_bc, n_ic)

        losses = compute_losses(model, pts)

        if epoch % reweight_every == 0 or epoch == 1:
            aw.update(losses, shared_params)

        total_loss = aw.weighted_sum(losses)

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % log_every == 0 or epoch == 1:
            elapsed = time.time() - t0
            # print current weights for the three most-watched terms
            w8  = aw.lam.get("k8_ic_moisture", 0.0)
            w5  = aw.lam.get("k5_bc_moist_surface", 0.0)
            w9  = aw.lam.get("k9_ic_stress", 0.0)
            msg = (f"[{epoch:6d}/{n_epochs}] total={total_loss.item():.4e}"
                   f"  lr={scheduler.get_last_lr()[0]:.2e}"
                   f"  lam(k8)={w8:.2f}  lam(k5)={w5:.2f}  lam(k9)={w9:.2f}"
                   f"  ({elapsed:.1f}s)")
            print(msg)

    metrics = validate(model, csv_val_path)
    print("Validation vs. FD reference dataset:", metrics)
    return model, metrics


if __name__ == "__main__":
    import argparse as _ap
    _p = _ap.ArgumentParser()
    _p.add_argument("--finetune", action="store_true",
                    help="Continuation run with warm-started weights (see --checkpoint for source)")
    _p.add_argument("--checkpoint", type=str, default=None,
                    help="Checkpoint to resume from for --finetune "
                         "(default: pinn_checkpoint_finetune.pt for Option B)")
    _p.add_argument("--n-epochs",   type=int,   default=None)
    _p.add_argument("--lr-start",   type=float, default=None)
    _p.add_argument("--log-every",  type=int,   default=500)
    _args = _p.parse_args()

    if _args.finetune:
        # -------------------------------------------------------------------
        # Option B: repair k9_ic_stress regression from Option A.
        #
        # After the Option A run (pinn_checkpoint_finetune.pt), diagnostics showed:
        #   · k9_ic_stress √MSE climbed from 0.020 → 0.055 (+173%) because
        #     lam(k8) auto-scaled to ~25 and dominated, starving k9's gradient.
        #   · k5_bc_moist_surface √MSE also rose slightly (0.028 → 0.034).
        #   · k3_stress_pde improved −72%, k_front_ode −43% — physics is better.
        #
        # Fix: warm-start k9 hard (8.0) and k5 moderately (4.0).  Do NOT
        # warm-start k8 -- lam(k8) is already self-sustaining at ~25 via the
        # adaptive updater and warm-starting it would just double-count.
        # LR continues from 1e-5 (the floor of the previous run) so we are
        # doing slow refinement, not relearning.
        # -------------------------------------------------------------------
        _ckpt = (_args.checkpoint
                 or "/home/priyan/physicsnemo/PINN/model/pinn_checkpoint_finetune.pt")
        _n_epochs  = _args.n_epochs  or 3_000
        _lr_start  = _args.lr_start  or 1e-5
        print(f"\n=== Option B fine-tune: {_n_epochs} epochs from {_ckpt} ===")
        model, metrics = train(
            n_epochs=_n_epochs, n_interior=4000, n_bc=500, n_ic=500,
            lr_start=_lr_start, lr_end=1e-5,
            reweight_every=100, log_every=_args.log_every,
            csv_val_path="/home/priyan/physicsnemo/PINN/hpds_drying_dataset.csv",
            checkpoint_path=_ckpt,
            warmstart_lam={
                "k9_ic_stress":        8.0,   # new top offender after Option A
                "k5_bc_moist_surface": 4.0,   # secondary regression
                # k8_ic_moisture intentionally omitted: adaptive weighter already
                # holds it at lam~25 autonomously -- adding a warm-start would
                # over-push it and repeat the same k9 starvation pattern.
            },
        )
        torch.save(model.state_dict(),
                   "/home/priyan/physicsnemo/PINN/model/pinn_checkpoint_finetune2.pt")
        print("Saved checkpoint to pinn_checkpoint_finetune2.pt")
        print("Paper's reported RMSEs (Table/Fig. 1): moisture 0.24, temperature 0.25, length 0.14")
        print("After Option B fine-tune:", metrics)

    else:
        # -------------------------------------------------------------------
        # Default: full training from scratch (original behaviour, unchanged).
        # Paper's own settings: 10,000 training samples, batch size 128, Adam
        # LR 1e-3 -> 1e-5, six hidden layers x 100 neurons (already the default
        # architecture above). n_interior below is the *per-step* collocation
        # count (resampled every `resample_every` epochs), not a fixed dataset,
        # which is the standard PINN convention and converges faster than a
        # fixed mini-batch loader for this size of problem.
        #
        # This full run (10-20k epochs) is meant for a CUDA machine; expect
        # minutes on GPU vs. hours on CPU. Reduce n_epochs/n_interior for a
        # quick CPU smoke test.
        # -------------------------------------------------------------------
        _n_epochs = _args.n_epochs or 15_000
        _lr_start = _args.lr_start or 1e-3
        model, metrics = train(
            n_epochs=_n_epochs, n_interior=4000, n_bc=500, n_ic=500,
            lr_start=_lr_start, lr_end=1e-5, reweight_every=100,
            log_every=_args.log_every,
            csv_val_path="/home/priyan/physicsnemo/PINN/hpds_drying_dataset.csv",
        )
        torch.save(model.state_dict(), "/home/priyan/physicsnemo/PINN/model/pinn_checkpoint.pt")
        print("Saved checkpoint to pinn_checkpoint.pt")
        print("Paper's reported RMSEs (Table/Fig. 1, for reference): "
              "moisture 0.24, temperature 0.25, length 0.14")
        print("This run:", metrics)
