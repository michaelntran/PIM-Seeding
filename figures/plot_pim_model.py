#!/usr/bin/env python3
"""Figures for the analytical PIM seeding model (model/pim_model.py -> figures/out/pim_model.csv).

  fig9_pim_breakdown  CPU (32 threads) lookup+gather time vs modeled PIM time (transfer in / DPU kernel / transfer out)
  fig10_pim_e2e       end-to-end speedup: PIM seeding, SMX alignment, both (real HG002 reads, with model range)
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
XFER = {"serial": "ranks serialized\n(PrIM-measured)", "parallel": "ranks in parallel\n(idealized ×40)"}


def fig9(df):
    d = df[(df.dpu_case == "pess") & (df["assign"] == "rr")]
    groups = [(s, p) for p in PRESETS for s in ("sim", "real") if ((d.set == s) & (d.preset == p)).any()]
    fig, axes = plt.subplots(1, len(groups), figsize=(2.3 * len(groups), 4.2), sharey=False)
    for ax, (s, p) in zip(np.atleast_1d(axes), groups):
        g = d[(d.set == s) & (d.preset == p)].set_index("xfer")
        cpu = g["t_cpu_offloaded_ms"].iloc[0]
        ax.bar(0, cpu, color=C_CPU, width=0.7)
        for i, x in enumerate(("serial", "parallel"), start=1):
            r = g.loc[x]; bot = 0
            for v, c in ((r.t_h2d_ms, C_H2D), (r.dpu_max_ms, C_K), (r.t_d2h_ms, C_D2H)):
                ax.bar(i, v, bottom=bot, color=c, width=0.7, edgecolor="white", linewidth=1); bot += v
            o = df[(df.set == s) & (df.preset == p) & (df.dpu_case == "opt") & (df["assign"] == "rr") & (df.xfer == x)].iloc[0]
            lo_s, hi_s = f"{r.seed_speedup:.2g}", f"{o.seed_speedup:.2g}"
            ax.text(i, bot * 1.02, (f"{lo_s}×" if lo_s == hi_s else f"{lo_s}–{hi_s}×"), ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks([0, 1, 2], ["CPU\n32 thr", "PIM\nserial", "PIM\nparallel"], fontsize=8)
        ax.set_title(f"{PLABEL[p].split(' (')[0]}\n{SETLABEL[s]}", fontsize=9, color=INK)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    np.atleast_1d(axes)[0].set_ylabel("Seeding time offloaded to PIM (ms, wall)")
    fig.legend(handles=[Patch(color=C_CPU, label="CPU lookup + gather (measured, 32 threads)"),
                        Patch(color=C_H2D, label="CPU→DPU transfer (minimizers)"),
                        Patch(color=C_K, label="DPU kernel (slowest of 2,560 DPUs)"),
                        Patch(color=C_D2H, label="DPU→CPU transfer (positions)")],
               ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Modeled UPMEM PIM seeding vs CPU (2,560 DPUs @350 MHz; numbers = seeding speedup, pessimistic–optimistic DPU model)",
                 x=0.01, y=1.04, ha="left", color=INK)
    save(fig, OUT, "fig9_pim_breakdown")


def fig10(df):
    d = df[(df["assign"] == "rr")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, s in zip(axes, ("sim", "real")):
        x = np.arange(len(PRESETS)); w = 0.2
        bars = [("SMX only", "e2e_smx", "#ee7fac"), ("PIM only (serial xfer)", ("e2e_pim", "serial"), "#f47230"),
                ("SMX + PIM (serial xfer)", ("e2e_smx_pim", "serial"), "#257de0"),
                ("SMX + PIM (parallel xfer)", ("e2e_smx_pim", "parallel"), "#00b894")]
        for k, (lab, key, c) in enumerate(bars):
            vals, lo, hi = [], [], []
            for p in PRESETS:
                g = d[(d.set == s) & (d.preset == p)]
                if isinstance(key, tuple):
                    g = g[g.xfer == key[1]]; col = key[0]
                else:
                    col = key
                v = g[col]
                vals.append(g[g.dpu_case == "pess"][col].iloc[0]); lo.append(v.min()); hi.append(v.max())
            vals, lo, hi = map(np.array, (vals, lo, hi))
            ax.bar(x + (k - 1.5) * w, vals, w, color=c, label=lab, edgecolor="white", linewidth=1)
            ax.errorbar(x + (k - 1.5) * w, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor=INK2, lw=1, capsize=2)
            for xi, v in zip(x + (k - 1.5) * w, vals):
                ax.text(xi, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.axhline(1, color=INK2, lw=1)
        ax.set_xticks(x, [PLABEL[p] for p in PRESETS], fontsize=8.5)
        ax.set_title(f"{SETLABEL[s]} reads", loc="left", color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("End-to-end speedup vs CPU (×)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("End-to-end projection with modeled PIM seeding (32-thread CPU baseline; SMX alignment ×274)",
                 x=0.01, y=1.04, ha="left", color=INK)
    save(fig, OUT, "fig10_pim_e2e")


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT, "pim_model.csv"))
    fig9(df); fig10(df)
