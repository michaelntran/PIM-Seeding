#!/usr/bin/env python3
"""uPIMulator results for the SEED kernel (one DPU each, real HG002 reads, its full share of the workload).

  fig12_upim_vs_model  left: simulated cycles vs the analytical model's optimistic-pessimistic range, per DPU
                       right: where the simulated DPU's cycles go (uPIMulator thread-scheduler breakdown)
  fig13_upim_tasklets  cycles vs tasklet count for the busiest DPU of each preset (if sweep results exist)
  fig14_upim_fit_encodings  (a) fit from the first 6 DPUs vs 30 held-out simulated DPUs; (b) DPU-side position encodings:
                       kernel vs DPU->CPU transfer time for the full system at the measured 11.5 GB/s (from pim_model.csv)
Usage: plot_upim.py <uPIMulator run dirs ...>   (raw-mode, sweep, held-out and encoding runs; see model/upim_runs.py)
"""
import os, sys, glob, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from plot_prelim import PRESETS, PLABEL, INK, INK2, save
from pim_model import dpu_cycles, N_DPU, F_DPU
from upim_runs import load, fit, ORIG_DPUS

OUT = os.path.join(os.path.dirname(__file__), "out")
PCOLOR = {"sr": "#257de0", "map-hifi": "#f47230", "map-ont": "#00b894"}
BUCKETS = "results/buckets_8658073"


def model_range(s):
    out = {}
    for p in s.preset.unique():
        b = pd.read_csv(f"{BUCKETS}/buckets.real.{p}.csv").set_index("bucket")
        for case in ("opt", "pess"):
            cyc, _, _ = dpu_cycles(b, case)
            g = pd.Series(cyc.values, index=b.index).groupby(b.index % N_DPU).sum()
            for d in s[s.preset == p].dpu.unique():
                out[(p, d, case)] = g.loc[d]
    return out


def fig12(s):
    s = s[(s.tasklets == 16) & (s["mode"] == 0) & s.dpu.isin(ORIG_DPUS)].copy()
    rng = model_range(s)
    s["kind"] = np.where(s.groupby("preset").cycles.transform("max") == s.cycles, "busiest", "typical")
    s["order"] = s.preset.map({p: i for i, p in enumerate(PRESETS)}) * 2 + (s.kind == "busiest")
    s = s.sort_values("order").reset_index(drop=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.15, 1]))
    y = np.arange(len(s))[::-1]
    for yi, r in zip(y, s.itertuples()):
        lo, hi = rng[(r.preset, r.dpu, "opt")] / F_DPU * 1e3, rng[(r.preset, r.dpu, "pess")] / F_DPU * 1e3
        a1.plot([lo, hi], [yi, yi], color=PCOLOR[r.preset], lw=7, alpha=0.3, solid_capstyle="round")
        a1.plot(r.cycles / F_DPU * 1e3, yi, "o", color=PCOLOR[r.preset], ms=9, mec="white", mew=1.5, zorder=3)
        a1.text(max(hi, r.cycles / F_DPU * 1e3) * 1.04 + 0.3, yi, f"{r.cycles / F_DPU * 1e3:.1f} ms", va="center", fontsize=8, color=INK)
    labels = [f"{PLABEL[r.preset].split(' (')[0]}, {r.kind} DPU {r.dpu}\n{r.lookups:,.0f} lookups, {r.hits:,.0f} positions"
              for r in s.itertuples()]
    a1.set_yticks(y, labels, fontsize=7.5)
    a1.set_xlabel("DPU kernel time (ms at 350 MHz, 16 tasklets)")
    a1.set_xlim(0, a1.get_xlim()[1] * 1.12)
    a1.grid(axis="y", visible=False)
    a1.legend(handles=[Line2D([], [], color=INK2, lw=7, alpha=0.3, label="analytical model (optimistic–pessimistic)"),
                       Line2D([], [], marker="o", ls="", color=INK2, ms=8, label="uPIMulator (cycle-level)")],
              fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    a1.set_title("Simulated vs modeled kernel time per DPU", loc="left", color=INK, fontsize=10)
    a1.text(0, -0.3, "Short-read model range assumes minimap2's rescued high-occurrence hits (2.7–2.9× more positions than the "
            "kernel returns), so it is not directly comparable.", transform=a1.transAxes, fontsize=6.8, color=INK2)
    # breakdown: run (issuing), dma wait, scheduler/revolver wait; backpressure shown as IPC loss inside run share
    parts = [("run_cyc", "issuing instructions", "#257de0"), ("dma", "waiting on MRAM DMA", "#00b894"),
             ("etc", "scheduler (revolver) stall", "#b4b4b4")]
    left = np.zeros(len(s))
    for k, lab, c in parts:
        v = (s[k] / s[[p[0] for p in parts]].sum(axis=1)).values
        a2.barh(y, v, left=left, color=c, label=lab, edgecolor="white", height=0.7); left += v
    for yi, r in zip(y, s.itertuples()):
        a2.text(1.02, yi, f"IPC {r.instr / r.cycles:.2f}", va="center", fontsize=8, color=INK)
    a2.set_yticks(y, [""] * len(s)); a2.set_xlim(0, 1.18)
    a2.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
    a2.set_xlabel("Share of tasklet-scheduler cycles")
    a2.grid(axis="y", visible=False)
    a2.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=3)
    a2.set_title("Where the DPU's cycles go (uPIMulator)", loc="left", color=INK, fontsize=10)
    fig.suptitle("uPIMulator: seed-lookup kernel on one DPU with its full real-read workload (busiest + typical DPU per read type)",
                 x=0.01, y=1.02, ha="left", color=INK)
    save(fig, OUT, "fig12_upim_vs_model")


def fig13(s):
    s = s[s["mode"] == 0].copy()
    if s.tasklets.nunique() < 3:
        print("no tasklet sweep yet; skipping fig13"); return
    busiest = s[(s.tasklets == 16) & s.dpu.isin(ORIG_DPUS)].sort_values("cycles").groupby("preset").tail(1)[["preset", "dpu"]]
    s = s.merge(busiest)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for p, g in s.groupby("preset"):
        g = g.sort_values("tasklets")
        a1.plot(g.tasklets, g.cycles / F_DPU * 1e3, "o-", color=PCOLOR[p], lw=2, label=f"{PLABEL[p].split(' (')[0]} (DPU {g.dpu.iloc[0]})")
        a2.plot(g.tasklets, g.instr / g.cycles, "o-", color=PCOLOR[p], lw=2)
    for a in (a1, a2):
        a.set_xscale("log", base=2); a.set_xticks([1, 2, 4, 8, 11, 16, 24], ["1", "2", "4", "8", "11", "16", "24"])
        a.axvline(11, color=INK2, lw=1, ls=":"); a.set_xlabel("tasklets (threads) per DPU")
    a1.set_yscale("log"); a1.set_ylabel("kernel time (ms)"); a1.legend(fontsize=8)
    a1.set_yticks([10, 15, 20, 30, 50, 100], ["10", "15", "20", "30", "50", "100"]); a1.minorticks_off()
    a1.set_title("Kernel time vs threads (busiest DPU)", loc="left", color=INK, fontsize=10)
    a2.set_ylabel("IPC"); a2.set_ylim(0, 1)
    a2.set_title("Instructions per cycle", loc="left", color=INK, fontsize=10)
    a2.text(11.3, 0.93, "11 = pipeline depth\n(PrIM)", fontsize=7.5, color=INK2, va="top")
    fig.suptitle("Latency hiding on the DPU: more tasklets overlap MRAM DMAs (uPIMulator)", x=0.01, y=1.03, ha="left", color=INK)
    save(fig, OUT, "fig13_upim_tasklets")
    print(s.sort_values(["preset", "tasklets"])[["preset", "dpu", "tasklets", "cycles", "instr"]].assign(
        ms=lambda x: x.cycles / F_DPU * 1e3, ipc=lambda x: x.instr / x.cycles).round(3).to_string(index=False))

ENC_LABEL = [("sim", "raw 8 B"), ("sim_pack5", "packed 5 B\n(byte stores)"), ("sim_split5", "split-packed\n≈5 B"),
             ("sim_varint", "delta+varint\n(64-bit)"), ("sim_varint_fast", "delta+varint\n(32-bit path)")]


def fig14(s):
    s = s[(s.tasklets == 16) & (s["mode"] == 0)].copy()
    held = ~s.dpu.isin(ORIG_DPUS)
    if held.sum() == 0:
        print("no held-out runs; skipping fig14"); return
    a, b, _, _ = fit(s[~held], by_preset=False)["*"]
    s["pred"] = a * s.lookups + b * s.hits
    err = (s.pred / s.cycles - 1)[held]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.55))
    for p in PRESETS:
        for h, mk in ((False, "s"), (True, "o")):
            g = s[(s.preset == p) & (held == h)]
            a1.scatter(g.cycles / F_DPU * 1e3, g.pred / F_DPU * 1e3, marker=mk, s=40 if h else 60, color=PCOLOR[p],
                       edgecolor="white", linewidth=1, zorder=3, label=f"{PLABEL[p].split(' (')[0]}" if h else None)
    lim = [0, s[["cycles", "pred"]].max().max() / F_DPU * 1e3 * 1.08]
    a1.plot(lim, lim, color=INK2, lw=1); a1.set_xlim(lim); a1.set_ylim(lim)
    a1.set_xlabel("uPIMulator kernel time (ms)"); a1.set_ylabel("predicted by fit (ms)")
    a1.set_title("(a) Fit from 6 DPUs vs 30 held-out DPUs", loc="left", color=INK, fontsize=10)
    a1.text(0.03, 0.97, f"cycles = {a:.0f}·lookups + {b:.1f}·positions\nheld-out: mean |error| {100 * err.abs().mean():.1f}%, "
            f"max {100 * err.abs().max():.0f}%\n(squares: the 6 fitting DPUs)\nmodel uses per-read-type fits on all 12 per type",
            transform=a1.transAxes, va="top", fontsize=7.5, color=INK)
    a1.legend(fontsize=7.5, loc="lower right")
    # (b) encodings: full system, real reads, measured 40-rank bandwidth; horizontal bars, long-read presets
    m = pd.read_csv(os.path.join(OUT, "pim_model.csv"))
    m = m[(m.set == "real") & (m["assign"] == "rr") & (m.xfer == "measured")]
    y, ticks, labs = 0, [], []
    for p in ("map-hifi", "map-ont"):
        for c, lab in ENC_LABEL:
            r = m[(m.preset == p) & (m.dpu_case == c)]
            if r.empty: continue
            r = r.iloc[0]; cpu = r.t_cpu_offloaded_ms
            k, t = r.dpu_max_ms / cpu, (r.t_d2h_ms + r.t_h2d_ms) / cpu
            a2.barh(y, k, 0.75, color="#f47230", edgecolor="white", linewidth=0.8)
            a2.barh(y, t, 0.75, left=k, color="#00b894", edgecolor="white", linewidth=0.8)
            a2.text(k + t + 0.015, y, f"{r.seed_speedup:.2f}×", va="center", fontsize=7.5, color=INK,
                    weight="bold" if c == "sim" else None)
            ticks.append(y); labs.append(lab.replace("\n", " ")); y -= 1
        a2.text(1.18, y + len(ENC_LABEL) / 2 + 0.5, PLABEL[p].split(" (")[0], ha="right", va="center",
                fontsize=10, color=PCOLOR[p], weight="bold")
        y -= 0.6
    a2.set_yticks(ticks, labs, fontsize=7.5)
    a2.axvline(1, color=INK, lw=1)
    a2.set_xlim(0, 1.2); a2.set_xlabel("PIM seeding time ÷ CPU time offloaded  (< 1: PIM faster)")
    a2.grid(axis="y", visible=False)
    a2.legend(handles=[Patch(color="#f47230", label="DPU kernel incl. encoding (slowest DPU)"),
                       Patch(color="#00b894", label="host transfers at 11.5 GB/s (measured 40-rank)")],
              fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2)
    a2.set_title("(b) Compressing positions on the DPU (full system; numbers = seeding speedup)", loc="left", color=INK, fontsize=10)
    srr = m[(m.preset == "sr") & m.dpu_case.isin([c for c, _ in ENC_LABEL])].seed_speedup
    a2.text(0, -0.3, f"Short reads lose with every encoding ({srr.min():.2f}–{srr.max():.2f}×).", transform=a2.transAxes,
            fontsize=7.5, color=INK2)
    fig.suptitle("uPIMulator: kernel-model validation and the cost of DPU-side position compression (real HG002 reads)",
                 x=0.01, y=1.02, ha="left", color=INK)
    save(fig, OUT, "fig14_upim_fit_encodings")
    print(f"held-out fit error: mean {100 * err.abs().mean():.1f}% max {100 * err.abs().max():.1f}% bias {100 * err.mean():+.1f}%")


if __name__ == "__main__":
    s = load(sys.argv[1:] or ["results/seed_sim_8880266"])
    s.to_csv(os.path.join(OUT, "upim_runs.csv"), index=False)
    fig12(s); fig13(s); fig14(s)
