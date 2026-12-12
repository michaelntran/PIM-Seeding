#!/usr/bin/env python3
"""Figures for the PIM seeding model (model/pim_model.py -> figures/out/pim_model.csv).

  fig9_pim_breakdown  CPU (32 threads) lookup+gather time vs PIM time (transfer in / DPU kernel / transfer out),
                      for three host-transfer cases; kernel time from the uPIMulator-calibrated 'sim' case
  fig10_pim_e2e       end-to-end speedup: SMX alignment alone and with PIM seeding, per transfer case
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(__file__))
from plot_prelim import PRESETS, PLABEL, INK, INK2, save

OUT = os.path.join(os.path.dirname(__file__), "out")
C_CPU, C_H2D, C_K, C_D2H = "#b4b4b4", "#257de0", "#f47230", "#00b894"
SETLABEL = {"sim": "simulated", "real": "real HG002"}
XFERS = ["serial", "measured", "parallel"]
XTICK = {"serial": "1\nrank", "measured": "meas.\n40-rk", "parallel": "ideal\n×40"}


def case(df):
    return "sim" if (df.dpu_case == "sim").any() else "pess"


def fig9(df):
    c = case(df)
    d = df[(df.dpu_case == c) & (df["assign"] == "rr")]
    groups = [(s, p) for p in PRESETS for s in ("sim", "real") if ((d.set == s) & (d.preset == p)).any()]
    fig, axes = plt.subplots(1, len(groups), figsize=(2.55 * len(groups), 4.4), sharey=False)
    for ax, (s, p) in zip(np.atleast_1d(axes), groups):
        g = d[(d.set == s) & (d.preset == p)].set_index("xfer")
        ax.bar(0, g["t_cpu_offloaded_ms"].iloc[0], color=C_CPU, width=0.7)
        for i, x in enumerate(XFERS, start=1):
            r = g.loc[x]; bot = 0
            for v, col in ((r.t_h2d_ms, C_H2D), (r.dpu_max_ms, C_K), (r.t_d2h_ms, C_D2H)):
                ax.bar(i, v, bottom=bot, color=col, width=0.7, edgecolor="white", linewidth=1); bot += v
            lab = f"{r.seed_speedup:.2g}×"
            ax.text(i, bot * 1.02, lab, ha="center", va="bottom", fontsize=8, color=INK, weight="bold" if x == "measured" else None)
        ax.set_xticks(range(4), ["CPU"] + [XTICK[x] for x in XFERS], fontsize=7.5)
        ax.set_title(f"{PLABEL[p].split(' (')[0]}\n{SETLABEL[s]}", fontsize=9, color=INK)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    np.atleast_1d(axes)[0].set_ylabel("Seeding time offloaded to PIM (ms, wall)")
    fig.legend(handles=[Patch(color=C_CPU, label="CPU lookup + gather (measured, 32 threads)"),
                        Patch(color=C_H2D, label="CPU→DPU transfer (minimizers)"),
                        Patch(color=C_K, label="DPU kernel (slowest of 2,560 DPUs; uPIMulator-calibrated)"),
                        Patch(color=C_D2H, label="DPU→CPU transfer (positions)"),
                        Patch(color="none", label="PIM bars: host-transfer bandwidth 1 rank = 4.7 GB/s (PrIM);  "
                              "meas. 40-rk = 11.5 GB/s (UPMEM Unleashed);  ideal ×40 = 190 GB/s")],
               ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("PIM seeding vs CPU (2,560 DPUs @350 MHz, DPU kernel cycles from uPIMulator); numbers = seeding speedup",
                 x=0.01, y=1.04, ha="left", color=INK, fontsize=10)
    save(fig, OUT, "fig9_pim_breakdown")


def fig10(df):
    c = case(df)
    d = df[(df["assign"] == "rr")]
    bars = [("SMX alignment only", None, c, "#ee7fac"),
            ("SMX + PIM seeding, 1 rank (4.7 GB/s)", "serial", c, "#b4b4b4"),
            ("SMX + PIM seeding, measured 40-rank (11.5 GB/s)", "measured", c, "#257de0"),
            ("  … with split-packed positions (DPU encode cost simulated)", "measured", "sim_split5", "#8fbcf0"),
            ("SMX + PIM seeding, ideal ×40 (190 GB/s)", "parallel", c, "#00b894")]
    bars = [b for b in bars if (d.dpu_case == b[2]).any()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), sharey=True)
    for ax, s in zip(axes, ("sim", "real")):
        x = np.arange(len(PRESETS)); w = 0.8 / len(bars)
        for k, (lab, xf, cs, col) in enumerate(bars):
            vals = []
            for p in PRESETS:
                g = d[(d.set == s) & (d.preset == p) & (d.dpu_case == cs)]
                vals.append(g.e2e_smx.iloc[0] if xf is None else g[g.xfer == xf].e2e_smx_pim.iloc[0])
            xs = x + (k - (len(bars) - 1) / 2) * w
            ax.bar(xs, vals, w, color=col, label=lab, edgecolor="white", linewidth=1)
            for xi, v in zip(xs, vals):
                ax.text(xi, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK, rotation=90)
        ax.axhline(1, color=INK2, lw=1)
        ax.set_xticks(x, [PLABEL[p] for p in PRESETS], fontsize=8.5)
        ax.set_title(f"{SETLABEL[s]} reads", loc="left", color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("End-to-end speedup vs CPU (×)")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("End-to-end projection: SMX alignment (×274) with and without PIM seeding (32-thread CPU baseline; "
                 "kernel from uPIMulator)", x=0.01, y=1.04, ha="left", color=INK)
    save(fig, OUT, "fig10_pim_e2e")


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT, "pim_model.csv"))
    fig9(df); fig10(df)
