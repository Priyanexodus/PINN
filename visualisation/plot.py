import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import importlib.util

def main():
    _script_dir = "/home/priyan/physicsnemo/PINN"
    sys.path.append(_script_dir)
    from pinn_shrinkage_drying import ShrinkagePINN, device

    # Load data
    csv_path = "/home/priyan/physicsnemo/PINN/hpds_drying_dataset.csv"
    df = pd.read_csv(csv_path)

    # Load model
    model = ShrinkagePINN().to(device)
    checkpoint_path = "/home/priyan/physicsnemo/PINN/model/pinn_checkpoint_finetune2.pt"
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Predict
    xi_t  = torch.tensor(df["xi"].values,  dtype=torch.float32, device=device).view(-1,1)
    tau_t = torch.tensor(df["tau"].values, dtype=torch.float32, device=device).view(-1,1)
    with torch.no_grad():
        T_p, M_p, S_p, l_p = model(xi_t, tau_t)

    df["M_pred"] = M_p.cpu().numpy().ravel()
    df["T_pred"] = T_p.cpu().numpy().ravel()
    df["l_pred"] = l_p.cpu().numpy().ravel()

    # Calculate average over xi for each tau
    grouped = df.groupby("tau").agg(
        M_ref=("g", "mean"),
        T_ref=("f", "mean"),
        l_ref=("l", "mean"),
        M_pred=("M_pred", "mean"),
        T_pred=("T_pred", "mean"),
        l_pred=("l_pred", "mean")
    ).reset_index()

    # To avoid too many dots, we can sample the reference dots
    n_points = len(grouped)
    markevery = max(1, n_points // 30)

    # 1. Moisture Plot
    fig0, ax0 = plt.subplots(figsize=(6, 3.5))
    ax0.plot(grouped["tau"], grouped["M_pred"], '--b', label="PINNs results")
    ax0.plot(grouped["tau"], grouped["M_ref"], 'ro--', label="reference values", mfc='r', mec='r', markevery=markevery)
    ax0.set_xlabel(r"$\tau$", fontsize=12)
    ax0.set_ylabel(r"$\frac{M}{M_0}$", fontsize=16)
    ax0.set_xlim(-0.05, 1.05)
    ax0.set_ylim(0.1, 1.05)
    ax0.legend()
    ax0.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    out_path_m = "/home/priyan/physicsnemo/PINN/fig1_moisture.png"
    fig0.savefig(out_path_m, dpi=300, bbox_inches="tight")
    print(f"Plot saved to {out_path_m}")
    plt.close(fig0)

    # 2. Temperature Plot
    fig1, ax1 = plt.subplots(figsize=(6, 3.5))
    ax1.plot(grouped["tau"], grouped["T_pred"], '--b', label="PINNs results")
    ax1.plot(grouped["tau"], grouped["T_ref"], 'ro--', label="reference values", mfc='r', mec='r', markevery=markevery)
    ax1.set_xlabel(r"$\tau$", fontsize=12)
    ax1.set_ylabel(r"$\frac{T - T_0}{T_{air} - T_0}$", fontsize=16)
    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(-0.05, 1.05)
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    out_path_t = "/home/priyan/physicsnemo/PINN/fig1_temperature.png"
    fig1.savefig(out_path_t, dpi=300, bbox_inches="tight")
    print(f"Plot saved to {out_path_t}")
    plt.close(fig1)

    # 3. Length Plot
    fig2, ax2 = plt.subplots(figsize=(6, 3.5))
    ax2.plot(grouped["tau"], grouped["l_pred"], '--b', label="PINNs results")
    ax2.plot(grouped["tau"], grouped["l_ref"], 'ro--', label="reference values", mfc='r', mec='r', markevery=markevery)
    ax2.set_xlabel(r"$\tau$", fontsize=12)
    ax2.set_ylabel(r"$\frac{L}{L_0}$", fontsize=16)
    ax2.set_xlim(-0.015, 0.315)
    ax2.set_ylim(0.48, 1.02)
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    out_path_l = "/home/priyan/physicsnemo/PINN/fig1_length.png"
    fig2.savefig(out_path_l, dpi=300, bbox_inches="tight")
    print(f"Plot saved to {out_path_l}")
    plt.close(fig2)

if __name__ == '__main__':
    main()
