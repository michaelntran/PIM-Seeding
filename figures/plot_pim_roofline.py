#!/usr/bin/env python3
"""Roofline of seed lookup after moving it to PIM, to set beside fig3 (the CPU roofline).

  fig15_pim_roofline  (a) one DPU: instruction roofline with the DPU's pipeline roof (1 instr/cycle x 350 MHz) and
                          MRAM bandwidth roof (PrIM), with every uPIMulator-simulated DPU and the tasklet sweep.
                      (b) whole system, hierarchical roofline: CPU seed lookup (1 and 32 threads, roofs from STREAM)
                          against 2,560 DPUs. The PIM point is drawn twice at the same performance: once against MRAM
                          bytes (DPU side) and once against bytes crossing the CPU-DPU bus (host link).
Usage: plot_pim_roofline.py <profile run dir> <uPIMulator run dirs ...>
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
from plot_prelim import PRESETS, PLABEL, INK, INK2, save, stream_triad
from pim_model import N_DPU, F_DPU, XFER
from upim_runs import load

OUT = os.path.join(os.path.dirname(__file__), "out")
PCOLOR = {"sr": "#257de0", "map-hifi": "#f47230", "map-ont": "#00b894"}
MRAM_BW = 628e6          # B/s per DPU, sustained MRAM read bandwidth (PrIM, 2,048 B DMAs)
STREAM_T32 = 217e9       # B/s, STREAM triad at 32 threads (E4)
CPU_CORES = 32
SET = "sim"              # CPU hardware counters exist for the simulated read sets only


def roof(ax, bw, peak, xs, **kw):
    ax.plot(xs, np.minimum(xs * bw, peak), **kw)


def slope_label(ax, x, bw, text, color, up=1.6):
    """Text along the bandwidth line y = bw * x (log-log axes), just above it; call after the limits are set."""
    ax.figure.canvas.draw()
    (x0, y0), (x1, y1) = ax.transData.transform([(x, bw * x), (x * 10, bw * x * 10)])
    ax.text(x, bw * x * up, text, fontsize=7.5, color=color, rotation=np.degrees(np.arctan2(y1 - y0, x1 - x0)),
            rotation_mode="anchor", ha="left", va="bottom")


def per_lookup_fit(s, col):
    """col = c * lookups + d * hits per preset (least squares), to scale one DPU's counts to the whole workload."""
    return {p: np.linalg.lstsq(g[["lookups", "hits"]].values.astype(float), g[col].values.astype(float), rcond=None)[0]
            for p, g in s.groupby("preset")}


def main():
    prof, runs = sys.argv[1], sys.argv[2:]
    s = load(runs)
    s = s[(s["mode"] == 0) & (s["compiler"] == "lanhin")].copy()
    s["mram"] = s["mram_rd"] + s["mram_wr"]
    s["secs"] = s["cycles"] / F_DPU
    s["ai"] = s["instr"] / s["mram"]
    s["gips"] = s["instr"] / s["secs"] / 1e9
    t16 = s[s["tasklets"] == 16]

    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.9), gridspec_kw=dict(wspace=0.28))

    # ---- (a) one DPU ----
    peak1, bw1 = F_DPU / 1e9, MRAM_BW / 1e9
    xs = np.logspace(-2, 2, 300)
    roof(a, bw1, peak1, xs, color=INK, lw=2)
    a.text(90, peak1 * 1.12, "pipeline: 1 instr/cycle × 350 MHz (≥ 11 tasklets)", fontsize=8, color=INK2, ha="right")
    for p in PRESETS:
        g = t16[t16["preset"] == p]
        a.scatter(g["ai"], g["gips"], s=36, color=PCOLOR[p], edgecolor="white", linewidth=1.2, zorder=3, label=PLABEL[p])
        sw = s[(s["preset"] == p) & s["dpu"].isin(s[(s["preset"] == p) & (s["tasklets"] != 16)]["dpu"])].sort_values("tasklets")
        if len(sw) > 1:
            a.plot(sw["ai"], sw["gips"], color=PCOLOR[p], lw=1, alpha=0.6, zorder=2)
            for _, r in sw.iloc[[0, -1]].iterrows():
                a.annotate(f"{int(r.tasklets)}t", (r.ai, r.gips), xytext=(5, -3), textcoords="offset points", fontsize=7, color=INK2)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-2, 1e2); a.set_ylim(1e-3, 1)
    slope_label(a, 0.013, bw1, f"MRAM {MRAM_BW/1e6:.0f} MB/s per DPU (PrIM)", INK2)
    a.set_xlabel("Operational intensity (DPU instructions / MRAM byte)")
    a.set_ylabel("Performance (giga-instructions / s)")
    a.set_title("(a) One DPU (uPIMulator, real reads)", color=INK, loc="left", fontsize=10)
    hs = [Line2D([], [], marker="o", ls="", color=PCOLOR[p], label=PLABEL[p], markersize=7) for p in PRESETS]
    hs += [Line2D([], [], color=INK2, lw=1, label="tasklet sweep, 1→24 (busiest DPU)")]
    a.legend(handles=hs, fontsize=7.5, loc="lower right")

    # ---- (b) whole system ----
    df = pd.read_csv(os.path.join(prof, "stages.csv"), header=None, names=["preset", "mode", "stage", "metric", "value"])
    hw = df[(df["mode"] == "t1hw") & (df["stage"] == "seed_lookup")].pivot_table(index="preset", columns="metric", values="value")
    tm = lambda mode: df[(df["mode"] == mode) & (df["stage"] == "seed_lookup") & (df["metric"] == "time_s")].set_index("preset")["value"]
    t1 = tm("t1")                       # clean 1-thread run (the counter run's HiFi time varies 4-17 s between repeats)
    t32 = tm("t32") / CPU_CORES         # stage times are summed over threads -> wall time
    ghz = hw["cycles"].sum() / hw["time_s"].sum() / 1e9
    bw_t1 = (stream_triad(os.path.join(prof, "stream_t1.txt")) or 26.9) * 1e9
    m = pd.read_csv(os.path.join(OUT, "pim_model.csv"))
    m = m[(m["set"] == SET) & (m["dpu_case"] == "sim") & (m["xfer"] == "measured") & (m["assign"] == "rr")].set_index("preset")
    fi, fm = per_lookup_fit(t16, "instr"), per_lookup_fit(t16, "mram")

    xs = np.logspace(-2, 4, 300)
    cpu_peak32, pim_peak = CPU_CORES * 6 * ghz, N_DPU * F_DPU / 1e9
    roof(b, bw_t1 / 1e9, 6 * ghz, xs, color=INK2, lw=1.2, ls=":")
    roof(b, STREAM_T32 / 1e9, cpu_peak32, xs, color=INK2, lw=1.8)
    roof(b, N_DPU * MRAM_BW / 1e9, pim_peak, xs, color=INK, lw=2)
    d2h = XFER["measured"][1]
    b.plot(xs, xs * d2h / 1e9, color=INK, lw=1.4, ls="--")
    b.text(9e3, 6 * ghz * 1.15, f"CPU, 1 thread (STREAM {bw_t1/1e9:.0f} GB/s)", fontsize=7.5, color=INK2, ha="right")
    b.text(9e3, cpu_peak32 * 0.55, f"CPU, 32 threads (STREAM {STREAM_T32/1e9:.0f} GB/s)", fontsize=7.5, color=INK2, ha="right")
    b.text(9e3, pim_peak * 0.55, f"2,560 DPUs (MRAM {N_DPU*MRAM_BW/1e12:.1f} TB/s)", fontsize=7.5, color=INK, ha="right")
    rows = []
    for p in PRESETS:
        h, r = hw.loc[p], m.loc[p]
        # CPU: same intensity as fig3 (instructions / DRAM-sourced fill bytes); 32-thread time from the same run
        ai_c = h["instructions"] / (h["dram_fill"] * 64)
        b.scatter(ai_c, h["instructions"] / t1[p] / 1e9, s=50, marker="o", facecolor="white", edgecolor=PCOLOR[p], lw=1.5, zorder=3)
        g32 = h["instructions"] / t32[p] / 1e9
        b.scatter(ai_c, g32, s=55, marker="o", color=PCOLOR[p], edgecolor="white", lw=1.2, zorder=3)
        # PIM: whole-workload DPU instructions and MRAM bytes from the per-DPU fits; time from the model
        n_instr = fi[p] @ [r["lookups"], r["kept_hits"]]
        n_mram = fm[p] @ [r["lookups"], r["kept_hits"]]
        n_host = (r["h2d_MB"] + r["d2h_MB"]) * 1e6
        g_pim = n_instr / (r["t_pim_ms"] / 1e3) / 1e9
        g_ker = n_instr / (r["dpu_max_ms"] / 1e3) / 1e9
        b.scatter(n_instr / n_mram, g_ker, s=60, marker="s", facecolor="white", edgecolor=PCOLOR[p], lw=1.5, zorder=3)
        b.scatter(n_instr / n_mram, g_pim, s=60, marker="s", color=PCOLOR[p], edgecolor="white", lw=1.2, zorder=4)
        b.scatter(n_instr / n_host, g_pim, s=70, marker="D", color=PCOLOR[p], edgecolor="white", lw=1.2, zorder=4)
        b.plot([n_instr / n_host, n_instr / n_mram], [g_pim, g_pim], color=PCOLOR[p], lw=0.8, alpha=0.5, zorder=2)
        rows.append(dict(preset=p, cpu_ai=ai_c, cpu_t1_gips=h["instructions"] / t1[p] / 1e9, cpu_t32_gips=g32,
                         cpu_t32_dram_GBs=h["dram_fill"] * 64 / t32[p] / 1e9,
                         pim_instr_G=n_instr / 1e9, pim_ai_mram=n_instr / n_mram, pim_ai_host=n_instr / n_host,
                         pim_kernel_gips=g_ker, pim_gips=g_pim, pim_mram_TBs=n_mram / (r["dpu_max_ms"] / 1e3) / 1e12,
                         host_GBs=n_host / (r["t_pim_ms"] / 1e3) / 1e9))
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(1e-2, 1e4); b.set_ylim(1e-2, pim_peak * 4)
    slope_label(b, 0.03, d2h / 1e9, f"host link, DPU→CPU {d2h/1e9:.1f} GB/s", INK, up=0.4)
    b.set_xlabel("Operational intensity (instructions / byte at that level)")
    b.set_ylabel("Performance (giga-instructions / s)")
    b.set_title("(b) Whole system: CPU vs 2,560 DPUs (simulated reads)", color=INK, loc="left", fontsize=10)
    hs = [Line2D([], [], marker="o", ls="", color=PCOLOR[p], label=PLABEL[p], markersize=7) for p in PRESETS]
    hs += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label="CPU seed lookup, 1 thread", markersize=7),
           Line2D([], [], marker="o", ls="", color=INK2, label="CPU seed lookup, 32 threads", markersize=7),
           Line2D([], [], marker="s", ls="", mfc="white", mec=INK2, label="PIM, DPU kernel only (vs MRAM bytes)", markersize=7),
           Line2D([], [], marker="s", ls="", color=INK2, label="PIM incl. transfers (vs MRAM bytes)", markersize=7),
           Line2D([], [], marker="D", ls="", color=INK2, label="PIM incl. transfers (vs host-link bytes)", markersize=7)]
    b.legend(handles=hs, fontsize=7.2, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.text(0.125, -0.04, "DPU and x86 instructions are different ISAs: compare each point with its own machine's roofs, not raw "
             "GIPS across machines. PIM transfers at the measured 40-rank rates (24 GB/s in, 11.5 GB/s out).",
             fontsize=7, color=INK2)
    save(fig, OUT, "fig15_pim_roofline")
    t = pd.DataFrame(rows).round(3)
    t.to_csv(os.path.join(OUT, "pim_roofline.csv"), index=False)
    print(t.to_string(index=False))
    print(t16.groupby("preset")[["ai", "gips"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
