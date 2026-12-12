#!/usr/bin/env python3
"""Rooflines for seeding on the DPUs and on the CPU (to set beside fig3).

  fig15_dpu_roofline   one DPU: pipeline roof (1 instr/cycle x 350 MHz) and MRAM bandwidth roof (PrIM), with every
                       uPIMulator-simulated DPU (16 tasklets) and the 1->24 tasklet sweep of the busiest DPUs.
  fig16_cpu_vs_pim_roofline   instruction rooflines side by side, real HG002 reads, same work on both sides
                       (seed lookup + position gather):
                       (a) CPU at 1 thread (NUMA-pinned, E7) and 32 threads (E8), against DRAM bandwidth (STREAM),
                           dispatch-width compute roofs, and measured random-access (latency) roofs (mlp_chase, E16).
                       (b) 2,560 DPUs: aggregate pipeline and MRAM roofs plus the DPU->CPU host-link roof; the result
                           including transfers is plotted against MRAM bytes and against host-link bytes.
                       A roofline describes one machine and x86 / DPU instructions are different units, hence two panels.
  fig18_core_vs_dpu_roofline  per compute unit: one CPU core (1 thread, pinned) vs one DPU (16 tasklets), each against its
                       own roofs, with % of roof; shows the core is latency-bound while each DPU runs at its limit.
  fig17_work_roofline  one chart per read type in an ISA-neutral unit: seed positions delivered per second vs positions
                       per byte moved. Bandwidth roofs are bytes/s x positions/byte; compute roofs are each machine's peak
                       instruction rate / its measured instructions per position. CPU (32 threads) and PIM share the axes.
Usage: plot_pim_roofline.py --cpu <E7/E8 dir> [--set real|sim] [--mlp <mlp_chase dir>] <uPIMulator run dirs ...>
Needs figures/out/pim_model.csv (model/pim_model.py).
"""
import argparse, os, sys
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
SEED = ["seed_lookup", "anchor_gather"]  # the CPU work PIM replaces (sr: gather is fused with the heap merge and stays
                                         # on the host, so its CPU point is the lookup only, as in the model)
LAT, MLP = "#7a5195", "#7a5195"          # latency roofs


def roof(ax, bw, peak, xs, **kw):
    ax.plot(xs, np.minimum(xs * bw, peak) if peak else xs * bw, **kw)


def slope_label(ax, x, bw, text, color, up=1.6, fs=7.5):
    """Text along the line y = bw * x (log-log axes), just above (up > 1) or below it; call after the limits are set."""
    ax.figure.canvas.draw()
    (x0, y0), (x1, y1) = ax.transData.transform([(x, bw * x), (x * 10, bw * x * 10)])
    ax.text(x, bw * x * up, text, fontsize=fs, color=color, rotation=np.degrees(np.arctan2(y1 - y0, x1 - x0)),
            rotation_mode="anchor", ha="left", va="bottom")


def per_lookup_fit(s, col):
    """col = c * lookups + d * hits per preset (least squares), to scale one DPU's counts to the whole workload."""
    return {p: np.linalg.lstsq(g[["lookups", "hits"]].values.astype(float), g[col].values.astype(float), rcond=None)[0]
            for p, g in s.groupby("preset")}


def legend_presets():
    return [Line2D([], [], marker="o", ls="", color=PCOLOR[p], label=PLABEL[p], markersize=7) for p in PRESETS]


# ---------------------------------------------------------------- data
def cpu_data(d, sset):
    """Per preset: instructions, DRAM bytes and wall time of lookup + gather at 1 thread (pinned medians) and 32 threads."""
    w = pd.read_csv(os.path.join(d, "stages.csv"), header=None, names=["preset", "mode", "stage", "metric", "value"])
    t1 = w[w["mode"].str.match(rf"{sset}_t1_r\d$")].groupby(["preset", "stage", "metric"])["value"].median().unstack()
    ghz = t1.loc[(slice(None), STAGES), "cycles"].sum() / t1.loc[(slice(None), STAGES), "time_s"].sum() / 1e9
    t32 = w[w["mode"] == f"{sset}_scale_t32"].pivot_table(index=["preset", "stage"], columns="metric", values="value")
    out = {}
    for p in PRESETS:
        a = t1.loc[(p, SEED), :].sum(); b = t32.loc[(p, SEED), :].sum()
        out[p] = dict(t1_instr=a["instructions"], t1_bytes=a["dram_fill"] * 64, t1_s=a["time_s"],
                      t32_instr=b["instructions"], t32_bytes=b["dram_fill"] * 64, t32_s=b["time_s"] / CPU_CORES)
    return out, ghz


def pim_data(sset, t16):
    m = pd.read_csv(os.path.join(OUT, "pim_model.csv"))
    m = m[(m["set"] == sset) & (m["dpu_case"] == "sim") & (m["xfer"] == "measured") & (m["assign"] == "rr")].set_index("preset")
    fi, fm = per_lookup_fit(t16, "instr"), per_lookup_fit(t16, "mram")
    out = {}
    for p in PRESETS:
        r = m.loc[p]
        out[p] = dict(hits=r["kept_hits"], lookups=r["lookups"], instr=fi[p] @ [r["lookups"], r["kept_hits"]],
                      mram=fm[p] @ [r["lookups"], r["kept_hits"]], host=(r["h2d_MB"] + r["d2h_MB"]) * 1e6,
                      t_ker=r["dpu_max_ms"] / 1e3, t_pim=r["t_pim_ms"] / 1e3, t_cpu_model=r["t_cpu_offloaded_ms"] / 1e3)
    return out


def mlp_roofs(d):
    """Random-access roofs (B/s, 64 B per access) from mlp_chase: 1 thread pinned, 1 chain; 32 threads, 1 chain; 32 threads, best."""
    if not d:
        return None
    p1 = pd.read_csv(os.path.join(d, "pinned_t1.csv")); il = pd.read_csv(os.path.join(d, "interleave.csv"))
    i32 = il[il["threads"] == il["threads"].max()]
    best = i32.loc[i32["GBps_64B"].idxmax()]
    return dict(t1_dep=float(p1.loc[p1["chains"] == 1, "GBps_64B"].iloc[0]) * 1e9,
                t1_best=float(p1["GBps_64B"].max()) * 1e9, t1_best_k=int(p1.loc[p1["GBps_64B"].idxmax(), "chains"]),
                t32_dep=float(i32.loc[i32["chains"] == 1, "GBps_64B"].iloc[0]) * 1e9,
                t32_best=float(best["GBps_64B"]) * 1e9, t32_best_k=int(best["chains"]),
                lat_ns=float(p1.loc[p1["chains"] == 1, "ns_per_access"].iloc[0]))


# ---------------------------------------------------------------- figures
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


def fig16(cpu, ghz, pim, mlp, sset):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.1), gridspec_kw=dict(wspace=0.22))
    xs = np.logspace(-2, 4, 300)
    YL = (1e-1, 3e3)
    rows = []

    # ---- (a) CPU ----
    p1, p32 = CPU_IPC * ghz, CPU_CORES * CPU_IPC * ghz
    if not mlp:
        roof(a, STREAM_T1 / 1e9, p1, xs, color=INK2, lw=1.4, ls=":")
        a.text(9e3, p1 * 1.15, f"1 thread: {CPU_IPC} IPC × {ghz:.2f} GHz", fontsize=7.5, color=INK2, ha="right")
    roof(a, STREAM_T32 / 1e9, p32, xs, color=INK, lw=2)
    a.text(9e3, p32 * 1.15, f"32 threads: 32 × {CPU_IPC} IPC × {ghz:.2f} GHz", fontsize=7.5, color=INK, ha="right")
    if mlp:
        roof(a, mlp["t32_best"] / 1e9, None, xs, color=MLP, lw=1.5, ls="--")
        roof(a, mlp["t32_dep"] / 1e9, None, xs, color=LAT, lw=1.3, ls="-.")
        roof(a, mlp["t1_dep"] / 1e9, None, xs, color=LAT, lw=1.0, ls=(0, (1, 2)))
        roof(a, mlp["t1_best"] / 1e9, None, xs, color=MLP, lw=1.0, ls="--", alpha=0.6)
    for p in PRESETS:
        c = cpu[p]
        ai1, g1 = c["t1_instr"] / c["t1_bytes"], c["t1_instr"] / c["t1_s"] / 1e9
        ai32, g32 = c["t32_instr"] / c["t32_bytes"], c["t32_instr"] / c["t32_s"] / 1e9
        a.scatter(ai1, g1, s=50, marker="o", facecolor="white", edgecolor=PCOLOR[p], lw=1.5, zorder=3)
        a.scatter(ai32, g32, s=55, marker="o", color=PCOLOR[p], edgecolor="white", lw=1.2, zorder=3)
        row = dict(preset=p, cpu_t1_ai=ai1, cpu_t1_gips=g1, cpu_t1_dram_GBs=c["t1_bytes"] / c["t1_s"] / 1e9,
                   cpu_t32_ai=ai32, cpu_t32_gips=g32, cpu_t32_dram_GBs=c["t32_bytes"] / c["t32_s"] / 1e9,
                   cpu_t32_pct_stream_roof=100 * g32 / min(ai32 * STREAM_T32 / 1e9, p32))
        if mlp:
            row.update(cpu_t1_pct_dep_roof=100 * c["t1_bytes"] / c["t1_s"] / mlp["t1_dep"],
                       cpu_t32_pct_dep_roof=100 * c["t32_bytes"] / c["t32_s"] / mlp["t32_dep"],
                       cpu_t32_pct_random_roof=100 * c["t32_bytes"] / c["t32_s"] / mlp["t32_best"])
        rows.append(row)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-2, 1e4); a.set_ylim(*YL)
    slope_label(a, 0.012, STREAM_T32 / 1e9, f"DRAM streaming, 32 threads: {STREAM_T32/1e9:.0f} GB/s", INK, fs=7)
    if mlp:
        lh = [Line2D([], [], color=MLP, lw=1.5, ls="--", label=f"random access, 32 thr × {mlp['t32_best_k']} chains: {mlp['t32_best']/1e9:.0f} GB/s"),
              Line2D([], [], color=LAT, lw=1.3, ls="-.", label=f"dependent chain, 32 thr: {mlp['t32_dep']/1e9:.1f} GB/s"),
              Line2D([], [], color=MLP, lw=1.0, ls="--", alpha=0.6, label=f"random access, 1 thr × {mlp['t1_best_k']} chains: {mlp['t1_best']/1e9:.1f} GB/s"),
              Line2D([], [], color=LAT, lw=1.0, ls=(0, (1, 2)), label=f"dependent chain, 1 thr: {mlp['t1_dep']/1e9:.2f} GB/s ({mlp['lat_ns']:.0f} ns)")]
        a.add_artist(a.legend(handles=lh, fontsize=7, loc="lower right", title="measured random-access roofs (mlp_chase)",
                              title_fontsize=7))
    else:
        slope_label(a, 0.05, STREAM_T1 / 1e9, f"DRAM, 1 thread: {STREAM_T1/1e9:.1f} GB/s", INK2, up=0.4, fs=7)
    a.set_xlabel("Operational intensity (x86 instructions / DRAM byte)")
    a.set_ylabel("Performance (giga-instructions / s)")
    a.set_title("(a) CPU: 2 × EPYC 7313, seed lookup + gather", color=INK, loc="left", fontsize=10)
    hs = legend_presets() + [Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label="1 thread (NUMA-pinned)", markersize=7),
                             Line2D([], [], marker="o", ls="", color=INK2, label="32 threads", markersize=7)]
    a.legend(handles=hs, fontsize=7.2, loc="upper left")

    # ---- (b) PIM ----
    pim_peak, d2h = N_DPU * F_DPU / 1e9, XFER["measured"][1]
    roof(b, N_DPU * MRAM_BW / 1e9, pim_peak, xs, color=INK, lw=2)
    b.plot(xs, xs * d2h / 1e9, color=INK, lw=1.4, ls="--")
    b.text(9e3, pim_peak * 1.15, "2,560 × 1 instr/cycle × 350 MHz", fontsize=7.5, color=INK, ha="right")
    for row, p in zip(rows, PRESETS):
        q = pim[p]
        g_pim, g_ker = q["instr"] / q["t_pim"] / 1e9, q["instr"] / q["t_ker"] / 1e9
        b.scatter(q["instr"] / q["mram"], g_ker, s=60, marker="s", facecolor="white", edgecolor=PCOLOR[p], lw=1.5, zorder=3)
        b.scatter(q["instr"] / q["mram"], g_pim, s=60, marker="s", color=PCOLOR[p], edgecolor="white", lw=1.2, zorder=4)
        b.scatter(q["instr"] / q["host"], g_pim, s=70, marker="D", color=PCOLOR[p], edgecolor="white", lw=1.2, zorder=4)
        b.plot([q["instr"] / q["host"], q["instr"] / q["mram"]], [g_pim, g_pim], color=PCOLOR[p], lw=0.8, alpha=0.5, zorder=2)
        ai_m = q["instr"] / q["mram"]
        row.update(pim_instr_G=q["instr"] / 1e9, pim_ai_mram=ai_m, pim_ai_host=q["instr"] / q["host"],
                   pim_kernel_gips=g_ker, pim_kernel_pct_roof=100 * g_ker / min(ai_m * N_DPU * MRAM_BW / 1e9, pim_peak),
                   pim_gips=g_pim, pim_kernel_mram_TBs=q["mram"] / q["t_ker"] / 1e12, pim_host_GBs=q["host"] / q["t_pim"] / 1e9)
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(1e-2, 1e4); b.set_ylim(*YL)
    slope_label(b, 0.012, N_DPU * MRAM_BW / 1e9, f"MRAM, 2,560 DPUs: {N_DPU*MRAM_BW/1e12:.1f} TB/s", INK)
    slope_label(b, 0.6, d2h / 1e9, f"host link, DPU→CPU {d2h/1e9:.1f} GB/s (40 ranks, measured)", INK, up=0.4)
    b.set_xlabel("Operational intensity (DPU instructions / byte at that level)")
    b.set_title("(b) PIM: 2,560 UPMEM DPUs, seed lookup + gather", color=INK, loc="left", fontsize=10)
    hs = legend_presets() + [Line2D([], [], marker="s", ls="", mfc="white", mec=INK2, label="DPU kernel only, vs MRAM bytes", markersize=7),
                             Line2D([], [], marker="s", ls="", color=INK2, label="incl. transfers, vs MRAM bytes", markersize=7),
                             Line2D([], [], marker="D", ls="", color=INK2, label="incl. transfers, vs host-link bytes", markersize=7)]
    b.legend(handles=hs, fontsize=7.2, loc="lower right")
    rd = "Real HG002 reads" if sset == "real" else "Simulated reads"
    fig.text(0.125, -0.05, "Separate panels because a roofline describes one machine: x86 and DPU instructions are different units, "
             "so compare each point with its own roofs (fig 17 puts both on one axis).\n"
             f"{rd} in both panels. CPU: seed lookup + position gather (sr: lookup only; its gather is fused with the heap merge). "
             "Random-access roofs: mlp_chase pointer chains, 64 B per access.\n"
             "PIM kernel time = slowest DPU (uPIMulator-calibrated model); transfers at 24 GB/s in, 11.5 GB/s out.", fontsize=7, color=INK2)
    save(fig, OUT, "fig16_cpu_vs_pim_roofline")
    return rows


def fig17(cpu, ghz, pim, mlp, sset):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.7), sharey=True, gridspec_kw=dict(wspace=0.1))
    xs = np.logspace(-4, 1, 300)
    pim_peak, d2h, p32 = N_DPU * F_DPU, XFER["measured"][1], CPU_CORES * CPU_IPC * ghz * 1e9
    rows = []
    for ax, p in zip(axs, PRESETS):
        c, q = cpu[p], pim[p]
        H = q["hits"]
        cpu_ipp, pim_ipp = c["t32_instr"] / H, q["instr"] / H          # instructions per position on each machine
        cpu_peak, pim_cpeak = p32 / cpu_ipp / 1e9, pim_peak / pim_ipp / 1e9   # G positions / s
        roof(ax, STREAM_T32 / 1e9, cpu_peak, xs, color=INK2, lw=1.8)
        if mlp:
            roof(ax, mlp["t32_best"] / 1e9, cpu_peak, xs, color=MLP, lw=1.5, ls="--")
        roof(ax, N_DPU * MRAM_BW / 1e9, pim_cpeak, xs, color=INK, lw=2)
        ax.plot(xs, xs * d2h / 1e9, color=INK, lw=1.4, ls="--")
        ax.text(8, cpu_peak * 1.12, f"CPU compute: {cpu_ipp:.0f} x86 instr / position", fontsize=7, color=INK2, ha="right")
        ax.text(8, pim_cpeak * 1.12, f"PIM compute: {pim_ipp:.0f} DPU instr / position", fontsize=7, color=INK, ha="right")
        x_c, y_c = H / c["t32_bytes"], H / c["t32_s"] / 1e9
        x_m, x_h = H / q["mram"], H / q["host"]
        y_k, y_p = H / q["t_ker"] / 1e9, H / q["t_pim"] / 1e9
        ax.scatter(x_c, y_c, s=70, marker="o", color=PCOLOR[p], edgecolor="white", lw=1.2, zorder=4)
        ax.scatter(x_m, y_k, s=60, marker="s", facecolor="white", edgecolor=PCOLOR[p], lw=1.5, zorder=3)
        ax.scatter(x_m, y_p, s=60, marker="s", color=PCOLOR[p], edgecolor="white", lw=1.2, zorder=4)
        ax.scatter(x_h, y_p, s=70, marker="D", color=PCOLOR[p], edgecolor="white", lw=1.2, zorder=4)
        ax.plot([x_m, x_h], [y_p, y_p], color=PCOLOR[p], lw=0.8, alpha=0.5, zorder=2)
        ax.annotate(f"PIM / CPU = {y_p / y_c:.2f}×", (x_h, y_p), xytext=(8, -14), textcoords="offset points", fontsize=8, color=INK)
        ax.annotate("", (x_h, y_p), (x_c, y_c), arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-4, 5); ax.set_ylim(1e-2, 1e3)
        ax.set_title(PLABEL[p], color=INK, loc="left", fontsize=10)
        ax.set_xlabel("Seed positions per byte moved")
        rows.append(dict(preset=p, positions_M=H / 1e6, cpu_instr_per_pos=cpu_ipp, pim_instr_per_pos=pim_ipp,
                         cpu_pos_per_byte=x_c, pim_pos_per_mram_byte=x_m, pim_pos_per_host_byte=x_h,
                         cpu_Gpos_s=y_c, pim_kernel_Gpos_s=y_k, pim_Gpos_s=y_p, speedup=y_p / y_c,
                         cpu_roof_Gpos_s=min(x_c * STREAM_T32 / 1e9, cpu_peak),
                         pim_host_roof_Gpos_s=x_h * d2h / 1e9))
    slope_label(axs[0], 1.5e-4, STREAM_T32 / 1e9, f"CPU DRAM {STREAM_T32/1e9:.0f} GB/s", INK2, fs=7)
    slope_label(axs[0], 1.5e-4, N_DPU * MRAM_BW / 1e9, f"MRAM {N_DPU*MRAM_BW/1e12:.1f} TB/s", INK, fs=7)
    slope_label(axs[2], 4e-3, d2h / 1e9, f"PIM host link {d2h/1e9:.1f} GB/s", INK, up=0.4, fs=7)
    if mlp:
        slope_label(axs[2], 2e-4, mlp["t32_best"] / 1e9, f"CPU random access {mlp['t32_best']/1e9:.0f} GB/s (measured)", MLP, up=1.5, fs=7)
    axs[0].set_ylabel("Seed positions delivered (G / s)")
    hs = legend_presets() + [
        Line2D([], [], marker="o", ls="", color=INK2, label="CPU, 32 threads (vs DRAM bytes)", markersize=7),
        Line2D([], [], marker="s", ls="", mfc="white", mec=INK2, label="PIM kernel only (vs MRAM bytes)", markersize=7),
        Line2D([], [], marker="s", ls="", color=INK2, label="PIM incl. transfers (vs MRAM bytes)", markersize=7),
        Line2D([], [], marker="D", ls="", color=INK2, label="PIM incl. transfers (vs host-link bytes)", markersize=7),
        Line2D([], [], color=INK2, lw=1.8, label="CPU roofs"), Line2D([], [], color=MLP, lw=1.5, ls="--", label="CPU random-access roof"),
        Line2D([], [], color=INK, lw=2, label="PIM roofs")]
    fig.legend(handles=hs, fontsize=7.5, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.13))
    rd = "real HG002 reads" if sset == "real" else "simulated reads"
    fig.suptitle(f"Seeding work roofline: CPU vs PIM on one axis ({rd}; arrow = PIM speedup, CPU → PIM incl. transfers)",
                 x=0.125, ha="left", fontsize=10.5, color=INK)
    fig.text(0.125, -0.2, "Work unit: seed positions gathered for the read set (the aligner's input), the same on both machines. "
             "Compute roofs = peak instruction rate / measured instructions per position, so they describe this code, not the hardware.\n"
             "CPU: seed lookup + gather at 32 threads (sr: lookup only). PIM: slowest DPU (uPIMulator-calibrated), transfers at 24 / 11.5 GB/s.",
             fontsize=7, color=INK2)
    save(fig, OUT, "fig17_work_roofline")
    return rows


def fig18(cpu_dir, sset, ghz, mlp, s, t16):
    """One CPU core vs one DPU: is each compute unit using its memory well?"""
    w = pd.read_csv(os.path.join(cpu_dir, "stages.csv"), header=None, names=["preset", "mode", "stage", "metric", "value"])
    t1 = w[w["mode"].str.match(rf"{sset}_t1_r\d$")].groupby(["preset", "stage", "metric"])["value"].median().unstack()
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw=dict(wspace=0.2))
    xs = np.logspace(-2, 2, 300)
    rows = []
    # ---- (a) one CPU core ----
    peak, bw = CPU_IPC * ghz, STREAM_T1 / 1e9
    roof(a, bw, peak, xs, color=INK, lw=2)
    a.text(90, peak * 1.12, f"compute: {CPU_IPC} IPC × {ghz:.2f} GHz", fontsize=8, color=INK2, ha="right")
    if mlp:
        roof(a, mlp["t1_best"] / 1e9, None, xs, color=MLP, lw=1.3, ls="--")
        roof(a, mlp["t1_dep"] / 1e9, None, xs, color=LAT, lw=1.0, ls=(0, (1, 2)))
    lab = []
    for p in PRESETS:
        r = {}
        for key, st in [("lookup", ["seed_lookup"]), ("lookup_gather", SEED)]:
            v = t1.loc[(p, st), :].sum()
            B = v["dram_fill"] * 64
            r[key] = (v["instructions"] / B, v["instructions"] / v["time_s"] / 1e9, B / v["time_s"] / 1e9)
        (x, y, g), (x2, y2, g2) = r["lookup"], r["lookup_gather"]
        pct = 100 * y / min(x * bw, peak)
        a.scatter(x, y, s=60, marker="o", color=PCOLOR[p], edgecolor="white", lw=1.2, zorder=4)
        if p != "sr":
            a.scatter(x2, y2, s=40, marker="o", facecolor="white", edgecolor=PCOLOR[p], lw=1.3, zorder=3)
            a.plot([x, x2], [y, y2], color=PCOLOR[p], lw=0.8, alpha=0.5, zorder=2)
        a.plot([x, x], [y, min(x * bw, peak)], color=PCOLOR[p], lw=1, ls=":", zorder=2)
        lab.append(f"{PLABEL[p].split(' (')[0]}: {pct:.0f}% of roof ({g:.1f} of {x * bw if x * bw < peak else peak / x:.0f} GB/s)")
        rows.append(dict(unit="cpu_core", preset=p, ai=x, gips=y, GBs=g, pct_of_roof=pct, lg_ai=x2, lg_gips=y2,
                         pct_of_random_roof=100 * g / mlp["t1_best"] * 1e9 if mlp else np.nan))
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-2, 1e2); a.set_ylim(1e-3, 1e2)
    slope_label(a, 0.012, bw, f"DRAM {STREAM_T1/1e9:.1f} GB/s (STREAM, 1 thread)", INK, fs=7.5)
    if mlp:
        slope_label(a, 0.015, mlp["t1_best"] / 1e9, f"random access, {mlp['t1_best_k']} indep. chains: {mlp['t1_best']/1e9:.1f} GB/s",
                    MLP, up=0.42, fs=7)
        slope_label(a, 2.0, mlp["t1_dep"] / 1e9, f"one dependent chain: {mlp['t1_dep']/1e9:.2f} GB/s ({mlp['lat_ns']:.0f} ns)",
                    LAT, up=0.42, fs=7)
    a.text(0.98, 0.3, "Seed lookup, % of DRAM roof:\n" + "\n".join(lab), transform=a.transAxes, ha="right", va="bottom",
           fontsize=7.5, color=INK, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#dddddd"))
    a.set_xlabel("Operational intensity (x86 instructions / DRAM byte)")
    a.set_ylabel("Performance (giga-instructions / s)")
    a.set_title("(a) One CPU core (1 thread, NUMA-pinned)", color=INK, loc="left", fontsize=10)
    hs = legend_presets() + [Line2D([], [], marker="o", ls="", color=INK2, label="seed lookup", markersize=7),
                             Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label="lookup + gather (the DPU's work)", markersize=6)]
    a.legend(handles=hs, fontsize=7.2, loc="lower left")
    # ---- (b) one DPU ----
    peak1, bw1 = F_DPU / 1e9, MRAM_BW / 1e9
    roof(b, bw1, peak1, xs, color=INK, lw=2)
    b.text(90, peak1 * 1.12, "pipeline: 1 instr/cycle × 350 MHz", fontsize=8, color=INK2, ha="right")
    lab = []
    for p in PRESETS:
        g = t16[t16["preset"] == p]
        b.scatter(g["ai"], g["gips"], s=30, color=PCOLOR[p], edgecolor="white", lw=1.0, zorder=3, alpha=0.9)
        pct = 100 * g["gips"] / np.minimum(g["ai"] * bw1, peak1)
        sw = s[(s["preset"] == p) & s["dpu"].isin(s[(s["preset"] == p) & (s["tasklets"] != 16)]["dpu"])].sort_values("tasklets")
        if len(sw) > 1:
            b.plot(sw["ai"], sw["gips"], color=PCOLOR[p], lw=1, alpha=0.6, zorder=2)
            r1 = sw.iloc[0]
            b.scatter(r1.ai, r1.gips, s=40, marker="o", facecolor="white", edgecolor=PCOLOR[p], lw=1.3, zorder=3)
            b.annotate(f"{int(r1.tasklets)} tasklet", (r1.ai, r1.gips), xytext=(6, -3), textcoords="offset points", fontsize=7, color=INK2)
        bound = "MRAM" if g["ai"].median() * bw1 < peak1 else "pipeline"
        lab.append(f"{PLABEL[p].split(' (')[0]}: {pct.median():.0f}% of {bound} roof (median of {len(g)} DPUs)")
        rows.append(dict(unit="dpu", preset=p, ai=g["ai"].median(), gips=g["gips"].median(),
                         GBs=(g["mram"] / (g["cycles"] / F_DPU)).median() / 1e9, pct_of_roof=pct.median(),
                         pct_min=pct.min(), pct_max=pct.max()))
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(1e-2, 1e2); b.set_ylim(1e-5, 1e0)
    slope_label(b, 0.012, bw1, f"MRAM {MRAM_BW/1e6:.0f} MB/s (PrIM)", INK, fs=7.5)
    b.text(0.98, 0.3, "Seeding kernel (16 tasklets), % of roof:\n" + "\n".join(lab), transform=b.transAxes, ha="right", va="bottom",
           fontsize=7.5, color=INK, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#dddddd"))
    b.set_xlabel("Operational intensity (DPU instructions / MRAM byte)")
    b.set_title("(b) One DPU (uPIMulator, 16 tasklets)", color=INK, loc="left", fontsize=10)
    hs = legend_presets() + [Line2D([], [], marker="o", ls="", color=INK2, label="one simulated DPU, full workload", markersize=6),
                             Line2D([], [], color=INK2, lw=1, marker="o", mfc="white", label="tasklet sweep from 1 tasklet (busiest DPU)", markersize=6)]
    b.legend(handles=hs, fontsize=7.2, loc="lower left")
    rd = "Real HG002 reads" if sset == "real" else "Simulated reads"
    fig.suptitle("Per compute unit: a CPU core waits on DRAM latency, a DPU runs at its memory or pipeline limit",
                 x=0.125, ha="left", fontsize=10.5, color=INK)
    fig.text(0.125, -0.05, f"{rd}. Each panel is measured against its own machine's roofs (x86 and DPU instructions are different units). "
             "Dotted drops in (a): distance from each point to the roof.\n"
             "This compares one core with one DPU, not whole systems: at 32 threads the CPU reaches 70-87% of its random-access roof, "
             "and the full PIM system is limited by the DPU->CPU link (figs 16-17).", fontsize=7, color=INK2)
    save(fig, OUT, "fig18_core_vs_dpu_roofline")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", required=True, help="slurm/05 output (E7 pinned 1-thread repeats + E8 thread sweep)")
    ap.add_argument("--set", default="real", choices=["real", "sim"])
    ap.add_argument("--mlp", help="slurm/14 output (mlp_chase random-access roofs)")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    s = load(a.runs)
    s = s[(s["mode"] == 0) & (s["compiler"] == "lanhin")].copy()
    s["mram"] = s["mram_rd"] + s["mram_wr"]
    s["ai"] = s["instr"] / s["mram"]
    s["gips"] = s["instr"] / (s["cycles"] / F_DPU) / 1e9
    t16 = s[s["tasklets"] == 16]
    fig15(s, t16)
    cpu, ghz = cpu_data(a.cpu, a.set)
    pim = pim_data(a.set, t16)
    mlp = mlp_roofs(a.mlp)
    if mlp:
        print({k: (round(v / 1e9, 2) if isinstance(v, float) and v > 1e6 else v) for k, v in mlp.items()})
    r16 = pd.DataFrame(fig16(cpu, ghz, pim, mlp, a.set)).round(3)
    r17 = pd.DataFrame(fig17(cpu, ghz, pim, mlp, a.set)).round(3)
    r16.to_csv(os.path.join(OUT, "pim_roofline.csv"), index=False)
    r17.to_csv(os.path.join(OUT, "work_roofline.csv"), index=False)
    r18 = pd.DataFrame(fig18(a.cpu, a.set, ghz, mlp, s, t16)).round(3)
    r18.to_csv(os.path.join(OUT, "core_vs_dpu_roofline.csv"), index=False); print(r18.to_string(index=False))
    print(r16.to_string(index=False)); print(r17.to_string(index=False))


if __name__ == "__main__":
    main()
