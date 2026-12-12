#!/usr/bin/env python3
"""Rooflines for seed lookup on the DPUs, and CPU vs PIM side by side (to set beside fig3).

  fig15_dpu_roofline   one DPU: pipeline roof (1 instr/cycle x 350 MHz) and MRAM bandwidth roof (PrIM), with every
                       uPIMulator-simulated DPU (16 tasklets) and the 1->24 tasklet sweep of the busiest DPUs.
  fig16_cpu_vs_pim_roofline
                       (a) CPU: seed lookup at 1 thread (NUMA-pinned repeats, as fig3) and 32 threads (E8 sweep), against
                           the 1- and 32-thread roofs (STREAM triad; 6 IPC x clock per core).
                       (b) PIM, 2,560 DPUs: aggregate pipeline and MRAM roofs plus the DPU->CPU host-link roof. The result
                           including transfers is plotted at the same performance against MRAM bytes and host-link bytes
                           (hierarchical roofline).
  A roofline describes one machine (its ISA, its memory), so CPU and DPU get separate panels: x86 and DPU instruction
  counts for a lookup are not the same unit.
Usage: plot_pim_roofline.py <pinned repeat dir (E6)> <thread sweep dir, sim reads (E8)> <uPIMulator run dirs ...>
Needs figures/out/pim_model.csv (model/pim_model.py).
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from plot_prelim import PRESETS, PLABEL, STAGES, INK, INK2, save
from pim_model import N_DPU, F_DPU, XFER
from upim_runs import load

OUT = os.path.join(os.path.dirname(__file__), "out")
PCOLOR = {"sr": "#257de0", "map-hifi": "#f47230", "map-ont": "#00b894"}
MRAM_BW = 628e6          # B/s per DPU, sustained MRAM read bandwidth (PrIM, 2,048 B DMAs)
STREAM_T1, STREAM_T32 = 26.9e9, 217e9   # B/s, STREAM triad at 1 and 32 threads (E4)
CPU_CORES, CPU_IPC = 32, 6               # Zen 3 dispatch width, as in fig3
SET = "sim"              # CPU hardware counters for the 32-thread point exist for the simulated read sets


def roof(ax, bw, peak, xs, **kw):
    ax.plot(xs, np.minimum(xs * bw, peak), **kw)


def slope_label(ax, x, bw, text, color, up=1.6):
    """Text along the bandwidth line y = bw * x (log-log axes); call after the limits are set."""
    ax.figure.canvas.draw()
    (x0, y0), (x1, y1) = ax.transData.transform([(x, bw * x), (x * 10, bw * x * 10)])
    ax.text(x, bw * x * up, text, fontsize=7.5, color=color, rotation=np.degrees(np.arctan2(y1 - y0, x1 - x0)),
            rotation_mode="anchor", ha="left", va="bottom")


def per_lookup_fit(s, col):
    """col = c * lookups + d * hits per preset (least squares), to scale one DPU's counts to the whole workload."""
    return {p: np.linalg.lstsq(g[["lookups", "hits"]].values.astype(float), g[col].values.astype(float), rcond=None)[0]
            for p, g in s.groupby("preset")}


def read_stages(d):
    return pd.read_csv(os.path.join(d, "stages.csv"), header=None, names=["preset", "mode", "stage", "metric", "value"])


def legend_presets():
    return [Line2D([], [], marker="o", ls="", color=PCOLOR[p], label=PLABEL[p], markersize=7) for p in PRESETS]


def fig15(s, t16):
    fig, a = plt.subplots(figsize=(6.8, 4.6))
    peak1, bw1 = F_DPU / 1e9, MRAM_BW / 1e9
    xs = np.logspace(-2, 2, 300)
    roof(a, bw1, peak1, xs, color=INK, lw=2)
    a.text(90, peak1 * 1.12, "pipeline: 1 instr/cycle × 350 MHz (≥ 11 tasklets)", fontsize=8, color=INK2, ha="right")
    for p in PRESETS:
        g = t16[t16["preset"] == p]
        a.scatter(g["ai"], g["gips"], s=36, color=PCOLOR[p], edgecolor="white", linewidth=1.2, zorder=3)
        sw = s[(s["preset"] == p) & s["dpu"].isin(s[(s["preset"] == p) & (s["tasklets"] != 16)]["dpu"])].sort_values("tasklets")
        if len(sw) > 1:
            a.plot(sw["ai"], sw["gips"], color=PCOLOR[p], lw=1, alpha=0.6, zorder=2)
            for _, r in sw.iloc[[0, -1]].iterrows():
                a.annotate(f"{int(r.tasklets)}t", (r.ai, r.gips), xytext=(5, -3), textcoords="offset points", fontsize=7, color=INK2)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-2, 1e2); a.set_ylim(1e-3, 1)
    slope_label(a, 0.013, bw1, f"MRAM {MRAM_BW/1e6:.0f} MB/s per DPU (PrIM)", INK2)
    a.set_xlabel("Operational intensity (DPU instructions / MRAM byte)")
    a.set_ylabel("Performance (giga-instructions / s)")
    a.set_title("Instruction roofline of the seeding kernel on one DPU (uPIMulator, real reads)", color=INK, loc="left", fontsize=10)
    hs = legend_presets() + [Line2D([], [], color=INK2, lw=1, label="tasklet sweep, 1→24 (busiest DPU)")]
    a.legend(handles=hs, fontsize=7.5, loc="lower right")
    a.text(0, -0.2, "Points: 36 simulated DPUs at 16 tasklets, each with its full share of the workload. "
           "MRAM bytes = uPIMulator row-buffer reads + writes.", transform=a.transAxes, fontsize=7, color=INK2)
    save(fig, OUT, "fig15_dpu_roofline")


def fig16(pinned_dir, sweep_dir, t16):
    # CPU, 1 thread: medians of the NUMA-pinned repeats (E6), the same data as fig3
    r = read_stages(pinned_dir)
    r = r[r["mode"].str.startswith("t1hw_r")].groupby(["preset", "stage", "metric"])["value"].median().unstack()
    ghz = r.loc[(slice(None), STAGES), "cycles"].sum() / r.loc[(slice(None), STAGES), "time_s"].sum() / 1e9
    c1 = r.xs("seed_lookup", level="stage")
    # CPU, 32 threads: E8 thread sweep with counters (memory interleaved over the 8 NUMA nodes); times are summed over threads
    w = read_stages(sweep_dir)
    c32 = w[(w["mode"] == "sim_scale_t32") & (w["stage"] == "seed_lookup")].pivot_table(index="preset", columns="metric", values="value")
    c32["wall"] = c32["time_s"] / CPU_CORES
    # PIM: whole-workload DPU instructions and MRAM bytes from the per-DPU fits; times from the model (measured transfers)
    m = pd.read_csv(os.path.join(OUT, "pim_model.csv"))
    m = m[(m["set"] == SET) & (m["dpu_case"] == "sim") & (m["xfer"] == "measured") & (m["assign"] == "rr")].set_index("preset")
    fi, fm = per_lookup_fit(t16, "instr"), per_lookup_fit(t16, "mram")

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw=dict(wspace=0.22))
    xs = np.logspace(-2, 4, 300)
    YL = (1e-1, 3e3)

    # ---- (a) CPU ----
    p1, p32 = CPU_IPC * ghz, CPU_CORES * CPU_IPC * ghz
    roof(a, STREAM_T1 / 1e9, p1, xs, color=INK2, lw=1.4, ls=":")
    roof(a, STREAM_T32 / 1e9, p32, xs, color=INK, lw=2)
    a.text(9e3, p1 * 1.15, f"1 thread: {CPU_IPC} IPC × {ghz:.2f} GHz", fontsize=7.5, color=INK2, ha="right")
    a.text(9e3, p32 * 1.15, f"32 threads: 32 × {CPU_IPC} IPC × {ghz:.2f} GHz", fontsize=7.5, color=INK, ha="right")
    rows = []
    for p in PRESETS:
        ai1 = c1.loc[p, "instructions"] / (c1.loc[p, "dram_fill"] * 64)
        g1 = c1.loc[p, "instructions"] / c1.loc[p, "time_s"] / 1e9
        ai32 = c32.loc[p, "instructions"] / (c32.loc[p, "dram_fill"] * 64)
        g32 = c32.loc[p, "instructions"] / c32.loc[p, "wall"] / 1e9
        a.scatter(ai1, g1, s=50, marker="o", facecolor="white", edgecolor=PCOLOR[p], lw=1.5, zorder=3)
        a.scatter(ai32, g32, s=55, marker="o", color=PCOLOR[p], edgecolor="white", lw=1.2, zorder=3)
        rows.append(dict(preset=p, cpu_t1_ai=ai1, cpu_t1_gips=g1, cpu_t1_dram_GBs=c1.loc[p, "dram_fill"] * 64 / c1.loc[p, "time_s"] / 1e9,
                         cpu_t32_ai=ai32, cpu_t32_gips=g32, cpu_t32_dram_GBs=c32.loc[p, "dram_fill"] * 64 / c32.loc[p, "wall"] / 1e9,
                         cpu_t32_pct_of_roof=100 * g32 / min(ai32 * STREAM_T32 / 1e9, p32)))
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-2, 1e4); a.set_ylim(*YL)
    slope_label(a, 0.012, STREAM_T32 / 1e9, f"DRAM, 32 threads: {STREAM_T32/1e9:.0f} GB/s (STREAM)", INK)
    slope_label(a, 0.05, STREAM_T1 / 1e9, f"DRAM, 1 thread: {STREAM_T1/1e9:.1f} GB/s", INK2, up=0.4)
    a.set_xlabel("Operational intensity (x86 instructions / DRAM byte)")
    a.set_ylabel("Performance (giga-instructions / s)")
    a.set_title("(a) CPU: 2 × EPYC 7313, seed lookup", color=INK, loc="left", fontsize=10)
    hs = legend_presets() + [Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label="1 thread (pinned, as fig 3)", markersize=7),
                             Line2D([], [], marker="o", ls="", color=INK2, label="32 threads", markersize=7)]
    a.legend(handles=hs, fontsize=7.2, loc="upper left")

    # ---- (b) PIM ----
    pim_peak, d2h = N_DPU * F_DPU / 1e9, XFER["measured"][1]
    roof(b, N_DPU * MRAM_BW / 1e9, pim_peak, xs, color=INK, lw=2)
    b.plot(xs, xs * d2h / 1e9, color=INK, lw=1.4, ls="--")
    b.text(9e3, pim_peak * 1.15, "2,560 × 1 instr/cycle × 350 MHz", fontsize=7.5, color=INK, ha="right")
    for row, p in zip(rows, PRESETS):
        r = m.loc[p]
        n_instr = fi[p] @ [r["lookups"], r["kept_hits"]]
        n_mram = fm[p] @ [r["lookups"], r["kept_hits"]]
        n_host = (r["h2d_MB"] + r["d2h_MB"]) * 1e6
        g_pim = n_instr / (r["t_pim_ms"] / 1e3) / 1e9
        g_ker = n_instr / (r["dpu_max_ms"] / 1e3) / 1e9
        b.scatter(n_instr / n_mram, g_ker, s=60, marker="s", facecolor="white", edgecolor=PCOLOR[p], lw=1.5, zorder=3)
        b.scatter(n_instr / n_mram, g_pim, s=60, marker="s", color=PCOLOR[p], edgecolor="white", lw=1.2, zorder=4)
        b.scatter(n_instr / n_host, g_pim, s=70, marker="D", color=PCOLOR[p], edgecolor="white", lw=1.2, zorder=4)
        b.plot([n_instr / n_host, n_instr / n_mram], [g_pim, g_pim], color=PCOLOR[p], lw=0.8, alpha=0.5, zorder=2)
        row.update(pim_instr_G=n_instr / 1e9, pim_ai_mram=n_instr / n_mram, pim_ai_host=n_instr / n_host,
                   pim_kernel_gips=g_ker, pim_gips=g_pim, pim_kernel_mram_TBs=n_mram / (r["dpu_max_ms"] / 1e3) / 1e12,
                   pim_host_GBs=n_host / (r["t_pim_ms"] / 1e3) / 1e9)
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(1e-2, 1e4); b.set_ylim(*YL)
    slope_label(b, 0.012, N_DPU * MRAM_BW / 1e9, f"MRAM, 2,560 DPUs: {N_DPU*MRAM_BW/1e12:.1f} TB/s", INK)
    slope_label(b, 0.6, d2h / 1e9, f"host link, DPU→CPU {d2h/1e9:.1f} GB/s (40 ranks, measured)", INK, up=0.4)
    b.set_xlabel("Operational intensity (DPU instructions / byte at that level)")
    b.set_title("(b) PIM: 2,560 UPMEM DPUs, seed lookup + position gather", color=INK, loc="left", fontsize=10)
    hs = legend_presets() + [Line2D([], [], marker="s", ls="", mfc="white", mec=INK2, label="DPU kernel only, vs MRAM bytes", markersize=7),
                             Line2D([], [], marker="s", ls="", color=INK2, label="incl. transfers, vs MRAM bytes", markersize=7),
                             Line2D([], [], marker="D", ls="", color=INK2, label="incl. transfers, vs host-link bytes", markersize=7)]
    b.legend(handles=hs, fontsize=7.2, loc="lower right")
    fig.text(0.125, -0.04, "Separate panels because a roofline describes one machine: x86 and DPU instructions are different units, so "
             "compare each point with its own roofs.\nSimulated reads in both panels. PIM kernel time = slowest DPU "
             "(uPIMulator-calibrated model); transfers at 24 GB/s in, 11.5 GB/s out.", fontsize=7, color=INK2)
    save(fig, OUT, "fig16_cpu_vs_pim_roofline")
    t = pd.DataFrame(rows).round(3)
    t.to_csv(os.path.join(OUT, "pim_roofline.csv"), index=False)
    print(t.to_string(index=False))


def main():
    pinned, sweep, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
    s = load(runs)
    s = s[(s["mode"] == 0) & (s["compiler"] == "lanhin")].copy()
    s["mram"] = s["mram_rd"] + s["mram_wr"]
    s["ai"] = s["instr"] / s["mram"]
    s["gips"] = s["instr"] / (s["cycles"] / F_DPU) / 1e9
    t16 = s[s["tasklets"] == 16]
    fig15(s, t16)
    fig16(pinned, sweep, t16)


if __name__ == "__main__":
    main()
