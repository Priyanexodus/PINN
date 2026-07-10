"""
pinn_diagnostics.py
===================
Post-training diagnostic for the shrinkage-drying PINN.

Addresses the four scrutiny points raised after the initial validation run:

  1. Per-term unweighted losses (k1-k11 + k_front): exposes whether any term
     has been quietly deprioritised by adaptive weighting while the aggregate
     RMSE still looks good.

  2. sigma(xi) spot-check at several tau slices: a model that predicts
     sigma≈const would achieve low RMSE on the tiny-std sigma column -- this
     plot immediately reveals that failure mode.

  3. Field surfaces M(xi,tau), T(xi,tau), l(tau), sigma(xi,tau) plotted
     against the FD reference so spatial-gradient or front-dynamics errors
     that are invisible in scalar RMSE become obvious.

  4. Scatter plots (predicted vs. true) for every field -- a quick check
     that the model isn't just matching the mean of each output.

Usage:
    python pinn_diagnostics.py [--checkpoint PATH] [--csv PATH] [--out-dir DIR]

Defaults:
    checkpoint : model/pinn_checkpoint.pt
    csv        : hpds_drying_dataset.csv
    out-dir    : diagnostics/
"""

from __future__ import annotations
import argparse
import os
import math
import textwrap
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import importlib.util

# ---------------------------------------------------------------------------
# Re-use the model definition from the training script without re-running
# the expensive __main__ block.
# ---------------------------------------------------------------------------
_script_dir = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "pinn_module",
    os.path.join(_script_dir, "pinn_shrinkage_drying.py"),
)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["pinn_module"] = _mod          # must be in sys.modules before exec so @dataclass can find cls.__module__
_spec.loader.exec_module(_mod)

ShrinkagePINN  = _mod.ShrinkagePINN
compute_losses = _mod.compute_losses
sample_points  = _mod.sample_points
device         = _mod.device

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
def _set_style():
    plt.rcParams.update({
        "figure.facecolor": "#0f1117",
        "axes.facecolor":   "#1a1d27",
        "axes.edgecolor":   "#3a3d4d",
        "axes.labelcolor":  "#d0d4e8",
        "xtick.color":      "#8a8fa8",
        "ytick.color":      "#8a8fa8",
        "text.color":       "#d0d4e8",
        "grid.color":       "#2a2d3d",
        "grid.linewidth":   0.6,
        "legend.facecolor": "#1a1d27",
        "legend.edgecolor": "#3a3d4d",
        "font.size":        10,
        "axes.titlesize":   11,
        "axes.labelsize":   10,
        "figure.titlesize": 13,
    })

ACCENT = ["#4fc3f7", "#f06292", "#81c784", "#ffb74d",
          "#ce93d8", "#4dd0e1", "#ff8a65", "#a5d6a7",
          "#90caf9", "#e6ee9c", "#b0bec5", "#ef9a9a"]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b))**2)))


# ---------------------------------------------------------------------------
# 1. Per-term unweighted losses
# ---------------------------------------------------------------------------
def print_and_plot_per_term_losses(model, out_dir, n_interior=4000,
                                   n_bc=500, n_ic=500, n_repeats=5):
    print("\n" + "="*70)
    print("  PER-TERM UNWEIGHTED LOSSES  (raw MSE, no adaptive weights)")
    print("="*70)

    all_runs: dict[str, list[float]] = {}
    model.eval()
    for _ in range(n_repeats):
        pts = sample_points(n_interior, n_bc, n_ic)
        with torch.enable_grad():
            losses = compute_losses(model, pts)
        for k, v in losses.items():
            all_runs.setdefault(k, []).append(v.item())

    header = f"{'Term':<30}  {'Mean MSE':>14}  {'Std':>12}  {'sqrt(MSE)':>12}"
    print(header)
    print("-" * len(header))

    names, means, stds, sqrts = [], [], [], []
    for k, vals in all_runs.items():
        m = float(np.mean(vals))
        s = float(np.std(vals))
        sq = math.sqrt(max(m, 0))
        names.append(k); means.append(m); stds.append(s); sqrts.append(sq)
        print(f"  {k:<28}  {m:>14.4e}  {s:>12.4e}  {sq:>12.4e}")

    print("-" * len(header))
    worst = names[int(np.argmax(means))]
    print(f"\n  >> Largest unweighted MSE: {worst}  ({max(means):.4e})")
    print(
        "\n  Interpretation:\n"
        "  · k1/k2  (PDE residuals): < 1e-4  → PDE well-enforced\n"
        "  · k3     (stress PDE)   : > 1e-2  → stress under-solved\n"
        "  · k_front (front ODE)   : > 1e-2  → front dynamics under-solved\n"
        "  · k4-k7  (BCs)          : < 1e-4  → BCs satisfied\n"
        "  · k8-k11 (ICs)          : < 1e-4  → ICs satisfied\n"
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(names))
    bars = ax.bar(x, means, color=ACCENT[:len(names)], width=0.65, zorder=3)
    ax.errorbar(x, means, yerr=stds, fmt="none", ecolor="#ffffff88", capsize=4, zorder=4)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Unweighted MSE  (log scale)")
    ax.set_title("Per-term Unweighted Loss  —  sanity check for adaptive-weight gaming")
    ax.grid(axis="y", zorder=0)
    for bar, sq in zip(bars, sqrts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.4,
                f"{sq:.1e}", ha="center", va="bottom", fontsize=7, color="#ffffff99")
    fig.tight_layout()
    path = os.path.join(out_dir, "01_per_term_losses.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"\n  [saved] {path}")
    return all_runs


# ---------------------------------------------------------------------------
# 2. Load FD reference CSV and run PINN predictions
# ---------------------------------------------------------------------------
def load_predictions(model, csv_path):
    df = pd.read_csv(csv_path)
    xi_t  = torch.tensor(df["xi"].values,  dtype=torch.float32, device=device).view(-1,1)
    tau_t = torch.tensor(df["tau"].values, dtype=torch.float32, device=device).view(-1,1)

    model.eval()
    with torch.no_grad():
        T_p, M_p, S_p, l_p = model(xi_t, tau_t)

    df["M_pred"] = M_p.cpu().numpy().ravel()
    df["T_pred"] = T_p.cpu().numpy().ravel()
    df["S_pred"] = S_p.cpu().numpy().ravel()
    df["l_pred"] = l_p.cpu().numpy().ravel()

    print("\n" + "="*70)
    print("  PER-FIELD RMSE  (PINN vs. FD reference)")
    print("="*70)
    for tc, pc, label in [("g","M_pred","moisture M"), ("f","T_pred","temperature T"),
                           ("sigma","S_pred","stress σ"), ("l","l_pred","front ℓ")]:
        r = rmse(df[pc], df[tc])
        std_t = df[tc].std()
        ratio = r / (std_t + 1e-12)
        flag = "  ← CHECK ratio > 0.05" if ratio > 0.05 else ""
        print(f"  {label:<16}  RMSE={r:.4e}  std_true={std_t:.4e}  RMSE/std={ratio:.4f}{flag}")

    # Extra sigma baseline check
    s_mean   = df["sigma"].mean()
    s_rmse   = rmse(df["S_pred"], df["sigma"])
    naive_r  = rmse(np.full(len(df), s_mean), df["sigma"])
    print(f"\n  sigma baseline:  predicting mean everywhere → RMSE = {naive_r:.4e}")
    print(f"  PINN sigma RMSE = {s_rmse:.4e}  (ratio vs naive = {s_rmse/naive_r:.3f})")
    if s_rmse > 0.5 * naive_r:
        print("  >> WARNING: sigma RMSE not much better than predicting the mean!")
    else:
        print("  >> OK: PINN outperforms mean-predicting baseline for sigma.")
    return df


# ---------------------------------------------------------------------------
# 3. sigma(xi) spot-checks
# ---------------------------------------------------------------------------
def plot_sigma_slices(df, out_dir, n_slices=6):
    tau_vals  = np.sort(df["tau"].unique())
    tau_picks = tau_vals[np.linspace(0, len(tau_vals)-1, n_slices, dtype=int)]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
    for ax, tv in zip(axes.ravel(), tau_picks):
        sub = df[np.isclose(df["tau"], tv, atol=1e-6)].sort_values("xi")
        ax.plot(sub["xi"], sub["sigma"], color="#4fc3f7", lw=2, label="FD ref")
        ax.plot(sub["xi"], sub["S_pred"], color="#f06292", lw=2, ls="--", label="PINN")
        r = rmse(sub["S_pred"], sub["sigma"])
        ax.set_title(fr"$\tau$={tv:.3f}   RMSE={r:.3e}")
        ax.set_xlabel(r"$\xi$"); ax.set_ylabel(r"$\sigma$")
        ax.legend(fontsize=8); ax.grid(True)
    fig.suptitle(r"$\sigma(\xi)$ at $\tau$ slices  —  flat curve = predict-mean failure", y=1.01)
    fig.tight_layout()
    path = os.path.join(out_dir, "02_sigma_xi_slices.png")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [saved] {path}")


# ---------------------------------------------------------------------------
# 4. Field surfaces
# ---------------------------------------------------------------------------
def plot_field_surfaces(df, out_dir):
    def _pivot(col):
        return df.pivot_table(index="tau", columns="xi", values=col, aggfunc="mean")

    for tc, pc, title in [("g","M_pred",r"Moisture $M(\xi,\tau)$"),
                           ("f","T_pred",r"Temperature $T(\xi,\tau)$"),
                           ("sigma","S_pred",r"Stress $\sigma(\xi,\tau)$")]:
        piv_t = _pivot(tc); piv_p = _pivot(pc); piv_e = piv_p - piv_t
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        for ax, data, sub, cmap in zip(axes,
                                       [piv_t, piv_p, piv_e],
                                       ["FD reference", "PINN prediction", "Signed error"],
                                       ["viridis", "viridis", "RdBu_r"]):
            im = ax.pcolormesh(data.columns.values, data.index.values,
                               data.values, cmap=cmap, shading="auto")
            fig.colorbar(im, ax=ax, shrink=0.85)
            ax.set_xlabel(r"$\xi$"); ax.set_ylabel(r"$\tau$"); ax.set_title(sub)
        fig.suptitle(title, fontsize=13)
        fig.tight_layout()
        fname = f"03_surface_{tc}.png"
        path = os.path.join(out_dir, fname)
        fig.savefig(path, dpi=150); plt.close(fig)
        print(f"  [saved] {path}")


# ---------------------------------------------------------------------------
# 5. l(tau) curve + front velocity
# ---------------------------------------------------------------------------
def plot_l_curve(df, out_dir):
    sub = df.groupby("tau", sort=True).agg(
        l_true=("l","mean"), l_pred=("l_pred","mean")).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(sub["tau"], sub["l_true"], color="#4fc3f7", lw=2, label="FD ref")
    ax1.plot(sub["tau"], sub["l_pred"], color="#f06292", lw=2, ls="--", label="PINN")
    ax1.set_xlabel(r"$\tau$"); ax1.set_ylabel(r"$\ell(\tau)$")
    ax1.set_title(r"Front position $\ell(\tau)$")
    ax1.legend(); ax1.grid(True)
    r_l = rmse(sub["l_pred"], sub["l_true"])
    ax1.text(0.02, 0.05, f"RMSE={r_l:.4e}", transform=ax1.transAxes,
             fontsize=9, color="#ffffff99")

    dtau   = np.diff(sub["tau"].values)
    dl_t   = np.diff(sub["l_true"].values) / dtau
    dl_p   = np.diff(sub["l_pred"].values) / dtau
    tau_m  = 0.5*(sub["tau"].values[:-1] + sub["tau"].values[1:])
    ax2.plot(tau_m, dl_t, color="#4fc3f7", lw=2, label="FD ref")
    ax2.plot(tau_m, dl_p, color="#f06292", lw=2, ls="--", label="PINN")
    ax2.axhline(0, color="#ffffff33", lw=0.8)
    ax2.set_xlabel(r"$\tau$"); ax2.set_ylabel(r"$d\ell/d\tau$")
    ax2.set_title(r"Front velocity $d\ell/d\tau$")
    ax2.legend(); ax2.grid(True)

    fig.suptitle(r"$\ell(\tau)$ and velocity — k_front ODE sanity check")
    fig.tight_layout()
    path = os.path.join(out_dir, "04_l_curve.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"  [saved] {path}")


# ---------------------------------------------------------------------------
# 6. Scatter plots
# ---------------------------------------------------------------------------
def plot_scatter(df, out_dir):
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    for ax, (tc, pc, lab) in zip(axes, [
        ("g","M_pred",r"Moisture $M$"), ("f","T_pred",r"Temperature $T$"),
        ("sigma","S_pred",r"Stress $\sigma$"), ("l","l_pred",r"Front $\ell$")
    ]):
        x = df[tc].values; y = df[pc].values
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        ax.scatter(x, y, s=1.5, alpha=0.25, color="#4fc3f7", rasterized=True)
        ax.plot([lo,hi],[lo,hi], "r--", lw=1.2, label="perfect")
        ax.set_xlabel("FD reference"); ax.set_ylabel("PINN prediction")
        ax.set_title(f"{lab}\nRMSE={rmse(y,x):.3e}")
        ax.legend(fontsize=8); ax.grid(True)
        ax.set_xlim([lo,hi]); ax.set_ylim([lo,hi])
    fig.suptitle("Scatter: PINN vs. FD reference  —  perfect fit lies on diagonal")
    fig.tight_layout()
    path = os.path.join(out_dir, "05_scatter.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"  [saved] {path}")


# ---------------------------------------------------------------------------
# 7. M(xi) and T(xi) slices
# ---------------------------------------------------------------------------
def plot_MT_slices(df, out_dir, n_slices=6):
    tau_vals  = np.sort(df["tau"].unique())
    tau_picks = tau_vals[np.linspace(0, len(tau_vals)-1, n_slices, dtype=int)]

    for tc, pc, ylabel, fname, title in [
        ("g","M_pred",r"$M(\xi)$","06_M_xi_slices.png",r"Moisture $M(\xi)$ at $\tau$ slices"),
        ("f","T_pred",r"$T(\xi)$","07_T_xi_slices.png",r"Temperature $T(\xi)$ at $\tau$ slices"),
    ]:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
        for ax, tv in zip(axes.ravel(), tau_picks):
            sub = df[np.isclose(df["tau"], tv, atol=1e-6)].sort_values("xi")
            ax.plot(sub["xi"], sub[tc],  color="#4fc3f7", lw=2, label="FD ref")
            ax.plot(sub["xi"], sub[pc],  color="#f06292", lw=2, ls="--", label="PINN")
            r = rmse(sub[pc], sub[tc])
            ax.set_title(fr"$\tau$={tv:.3f}   RMSE={r:.3e}")
            ax.set_xlabel(r"$\xi$"); ax.set_ylabel(ylabel)
            ax.legend(fontsize=8); ax.grid(True)
        fig.suptitle(title, y=1.01)
        fig.tight_layout()
        path = os.path.join(out_dir, fname)
        fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"  [saved] {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Post-training diagnostic for the shrinkage-drying PINN.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", default="model/pinn_checkpoint.pt")
    parser.add_argument("--csv",        default="data/hpds_drying_dataset.csv")
    parser.add_argument("--out-dir",    default="diagnostics")
    parser.add_argument("--n-interior", type=int, default=4000)
    parser.add_argument("--repeats",    type=int, default=5)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    _set_style()

    print(f"\nLoading checkpoint: {args.checkpoint}")
    model = ShrinkagePINN().to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print("  Model loaded.\n")

    # Run all diagnostics
    print_and_plot_per_term_losses(model, args.out_dir,
                                   n_interior=args.n_interior,
                                   n_repeats=args.repeats)
    print("\n  Generating field comparison plots…")
    df = load_predictions(model, args.csv)

    plot_sigma_slices(df,   args.out_dir)
    plot_field_surfaces(df, args.out_dir)
    plot_l_curve(df,        args.out_dir)
    plot_scatter(df,        args.out_dir)
    plot_MT_slices(df,      args.out_dir)

    print(f"\n{'='*70}")
    print(f"  All diagnostics saved to: {os.path.abspath(args.out_dir)}/")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
