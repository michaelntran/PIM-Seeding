#!/usr/bin/env python3
"""uPIMulator results for the SEED kernel (one DPU each, real HG002 reads, its full share of the workload).

  fig12_upim_vs_model  left: simulated cycles vs the analytical model's optimistic-pessimistic range, per DPU
                       right: where the simulated DPU's cycles go (uPIMulator thread-scheduler breakdown)
  fig13_upim_tasklets  cycles vs tasklet count for the busiest DPU of each preset (if sweep results exist)
Usage: plot_upim.py results/seed_sim_8880266 [results/seed_sim_<sweep jobs> ...]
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

OUT = os.path.join(os.path.dirname(__file__), "out")
PCOLOR = {"sr": "#257de0", "map-hifi": "#f47230", "map-ont": "#00b894"}
BUCKETS = "results/buckets_8658073"


def load(dirs):
    rows = []
    for d0 in dirs:
        for d in sorted(glob.glob(os.path.join(d0, "*_t*"))):
            if not os.path.exists(f"{d}/log.txt"):
                continue
            st = pd.read_csv(f"{d}/stats.txt", sep="\t").iloc[0]
            lg = dict(l.strip().split(": ") for l in open(f"{d}/log.txt") if ": " in l)
            g = lambda k: float(next((v for kk, v in lg.items() if kk.endswith(k)), 0))  # absent counter = 0
            rows.append(dict(preset=st.preset, dpu=int(st.dpu), tasklets=int(re.search(r"_t(\d+)$", d).group(1)),
                             lookups=st.queries, hits=st.hits, cycles=g("_logic_cycle"), instr=g("_num_instructions"),
                             run=g("_breakdown_run"), dma=g("_breakdown_dma"), etc=g("_breakdown_etc"), bp=g("_backpressure")))
    return pd.DataFrame(rows).drop_duplicates(["preset", "dpu", "tasklets"])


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
    s = s[s.tasklets == 16].copy()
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
    parts = [("run", "issuing instructions", "#257de0"), ("dma", "waiting on MRAM DMA", "#00b894"),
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
    s = s.copy()
    if s.tasklets.nunique() < 3:
        print("no tasklet sweep yet; skipping fig13"); return
    busiest = s[s.tasklets == 16].sort_values("cycles").groupby("preset").tail(1)[["preset", "dpu"]]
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


if __name__ == "__main__":
    s = load(sys.argv[1:] or ["results/seed_sim_8880266"])
    s.to_csv(os.path.join(OUT, "upim_runs.csv"), index=False)
    fig12(s); fig13(s)
