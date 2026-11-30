#!/usr/bin/env python3
"""Figures from slurm/05_split_scaling.sbatch (anchor gather/sort split, thread sweep, simulated vs real reads).

Usage: .venv/bin/python figures/plot_split_scale.py results/split_scale_<jobid> [more run dirs] [--stream-dir results/profile_8646175]

  fig6_anchor_split    seeding components as % of mapping time + DRAM fills / kilo-instruction (1 thread, pinned)
  fig7_thread_scaling  per-lookup latency and achieved DRAM bandwidth of seeding vs threads
  fig8_sim_vs_real     full stage breakdown, simulated vs real HG002 reads (1 thread, pinned)
  split_summary.csv, sim_vs_real_amdahl.csv
"""
import argparse, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from plot_prelim import (STAGES, LABEL, COLOR, PRESETS, PLABEL, INK, INK2, stream_triad, save)

SUB = ["seed_lookup", "anchor_gather", "anchor_radix_sort", "anchor_heap_merge"]
SUBLABEL = {"seed_lookup": "Seed lookup (index)", "anchor_gather": "Anchor gather (position reads)",
            "anchor_radix_sort": "Anchor radix sort", "anchor_heap_merge": "Anchor gather + heap merge (fused, sr)"}
SUBCOLOR = {"seed_lookup": COLOR["seed_lookup"], "anchor_gather": COLOR["seed_anchor_sort"],
            "anchor_radix_sort": "#ffffff", "anchor_heap_merge": COLOR["seed_anchor_sort"]}
SUBHATCH = {"seed_lookup": "", "anchor_gather": "", "anchor_radix_sort": "////", "anchor_heap_merge": ".."}
PCOLOR = {"sr": "#257de0", "map-hifi": "#f47230", "map-ont": "#00b894"}  # categorical slots 1-3
SETLABEL = {"sim": "simulated", "real": "real HG002"}


def load(d):
    df = pd.read_csv(os.path.join(d, "stages.csv"), header=None, names=["preset", "mode", "stage", "metric", "value"])
    m = df["mode"].str.extract(r"^(sim|real)_(t1_r\d+|scale_t\d+)$")
    df["set"], df["kind"] = m[0], m[1]
    return df.dropna(subset=["set"])


def pinned_median(df):
    d = df[df["kind"].str.startswith("t1_r")]
    return d.groupby(["set", "preset", "stage", "metric"])["value"].median()


def fig6(med, sets, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    rows, ylab = [], []
    for p in PRESETS:
        for s in sets:
            rows.append((s, p)); ylab.append(f"{PLABEL[p].split(' (')[0]} · {SETLABEL[s]}")
    y = np.arange(len(rows))[::-1]
    summ = []
    for yi, (s, p) in zip(y, rows):
        tot = med[(s, p, "frag_total", "time_s")]
        left = 0
        for st in SUB:
            k = (s, p, st, "time_s")
            if k not in med or med[k] <= 0: continue
            w = 100 * med[k] / tot
            ax.barh(yi, w, left=left, height=0.7, color=SUBCOLOR[st], hatch=SUBHATCH[st],
                    edgecolor=COLOR["seed_anchor_sort"] if st != "seed_lookup" else "white", linewidth=0.8)
            if w >= 3: ax.text(left + w / 2, yi, f"{w:.0f}", ha="center", va="center", fontsize=8, color=INK)
            left += w
            f = med.get((s, p, st, "dram_fill"), np.nan); ins = med.get((s, p, st, "instructions"), np.nan)
            summ.append(dict(set=s, preset=p, stage=st, time_s=med[k], pct_of_mapping=w,
                             dram_fill_pki=1e3 * f / ins, ipc=ins / med.get((s, p, st, "cycles"), np.nan)))
        ax.text(left + 0.8, yi, f"{left:.0f}%", va="center", fontsize=9, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels(ylab, fontsize=9); ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of total mapping time (1 thread)"); ax.set_xlim(0, max(60, ax.get_xlim()[1]))
    ax.set_title("Seeding split into its parts", loc="left", color=INK)
    handles = [Patch(facecolor=SUBCOLOR[s], hatch=SUBHATCH[s], edgecolor=COLOR["seed_anchor_sort"] if s != "seed_lookup" else "white",
                     label=SUBLABEL[s]) for s in SUB]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2, fontsize=8)

    ax = axes[1]
    sm = pd.DataFrame(summ)
    w = 0.8 / len(sets)
    x = np.arange(len(SUB))
    for i, s in enumerate(sets):
        for j, p in enumerate(PRESETS):
            r = sm[(sm.set == s) & (sm.preset == p)].set_index("stage")["dram_fill_pki"].reindex(SUB)
            xs = x + (j - 1) * 0.27
            ax.scatter(xs, r.values, s=40, marker="o" if s == "sim" else "s", facecolor=PCOLOR[p] if s == "real" else "white",
                       edgecolor=PCOLOR[p], linewidth=1.5, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(["Seed\nlookup", "Anchor\ngather", "Anchor\nradix sort", "Gather + heap\nmerge (sr)"], fontsize=8)
    ax.set_ylabel("DRAM fills per kilo-instruction"); ax.set_title("Which part misses to DRAM?", loc="left", color=INK)
    leg = [Line2D([], [], marker="o", ls="", color=PCOLOR[p], label=PLABEL[p]) for p in PRESETS]
    leg += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label="simulated reads")]
    if "real" in sets: leg += [Line2D([], [], marker="s", ls="", color=INK2, label="real HG002 reads")]
    ax.legend(handles=leg, fontsize=8, loc="upper right")
    fig.suptitle("Anchor build split: random position gathers vs sorting (GRCh38, AMD EPYC 7313, NUMA-pinned, median of 3)",
                 x=0.01, y=1.04, ha="left", color=INK)
    save(fig, out, "fig6_anchor_split")
    sm.to_csv(os.path.join(out, "split_summary.csv"), index=False)
    print(sm.round(3).to_string(index=False))


def fig7(df, sets, out, stream_t1, stream_tn):
    d = df[df["kind"].str.startswith("scale_t")].copy()
    d["T"] = d["kind"].str.extract(r"t(\d+)$")[0].astype(int)
    v = d.pivot_table(index=["set", "preset", "T"], columns=["stage", "metric"], values="value", aggfunc="first")
    mini = d[(d.stage == "count") & (d.metric == "minimizers_queried")].set_index(["set", "preset", "T"])["value"]
    anch = d[(d.stage == "count") & (d.metric == "anchors")].set_index(["set", "preset", "T"])["value"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    rows = []
    for (s, p), g in v.groupby(level=[0, 1]):
        T = g.index.get_level_values(2).values
        for r, (stage, cnt, unit) in enumerate([("seed_lookup", mini, "minimizer"), ("gather", anch, "anchor")]):
            if stage == "gather":
                st = "anchor_heap_merge" if p == "sr" else "anchor_gather"
            else:
                st = stage
            t = g[(st, "time_s")].values  # summed CPU-seconds over threads
            n = cnt.loc[(s, p)].reindex(T).values
            lat = 1e9 * t / n                                   # ns of thread time per item
            bw = g[(st, "dram_fill")].values * 64 / (t / T) / 1e9  # GB/s while the stage runs on all T threads
            kw = dict(color=PCOLOR[p], marker="o" if s == "sim" else "s", ls="-" if s == "sim" else "--",
                      mfc=PCOLOR[p] if s == "real" else "white", lw=2, ms=6)
            axes[r, 0].plot(T, lat, **kw); axes[r, 1].plot(T, bw, **kw)
            for Ti, li, bi in zip(T, lat, bw):
                rows.append(dict(set=s, preset=p, stage=st, threads=Ti, ns_per_item=li, dram_gbps=bi))
    for r, name in enumerate(["Seed lookup", "Anchor gather*"]):
        axes[r, 0].set_ylabel(f"{name}: thread-ns per {'minimizer' if r == 0 else 'anchor'}")
        axes[r, 1].set_ylabel(f"{name}: DRAM GB/s (fills × 64 B)")
        axes[r, 1].set_yscale("log")
        for val, lab in [(stream_t1, "STREAM 1 thread"), (stream_tn, "STREAM 32 threads")]:
            if val:
                axes[r, 1].axhline(val, color=INK2, lw=1, ls=":")
                axes[r, 1].text(1, val * 1.08, f"{lab} {val:.0f} GB/s", fontsize=8, color=INK2)
        axes[r, 0].set_ylim(bottom=0)
    for ax in axes[1]:
        ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16, 32]); ax.set_xticklabels([1, 2, 4, 8, 16, 32])
        ax.set_xlabel("worker threads (-t), memory interleaved over 8 NUMA nodes")
    leg = [Line2D([], [], color=PCOLOR[p], lw=2, label=PLABEL[p]) for p in PRESETS]
    leg += [Line2D([], [], color=INK2, marker="o", mfc="white", lw=2, label="simulated reads")]
    if "real" in sets: leg += [Line2D([], [], color=INK2, marker="s", ls="--", lw=2, label="real HG002 reads")]
    fig.legend(handles=leg, loc="upper center", ncol=len(leg), bbox_to_anchor=(0.5, 1.02), fontsize=9)
    fig.suptitle("Thread scaling of seeding: flat per-item latency + bandwidth far below STREAM ⇒ latency-bound",
                 x=0.01, y=1.07, ha="left", color=INK)
    fig.text(0.01, -0.02, "* sr: fused gather + heap merge (cannot be split)", fontsize=8, color=INK2)
    save(fig, out, "fig7_thread_scaling")
    pd.DataFrame(rows).to_csv(os.path.join(out, "thread_scaling.csv"), index=False)


def fig8(med, sets, out, smx=274.0, pim=10.0):
    t = med.xs("time_s", level="metric").unstack("stage")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    labels, ys, y, rows = [], [], 0, []
    for p in PRESETS:
        for s in sets:
            r = t.loc[(s, p)]
            parts = {st: r.get(st, 0) for st in STAGES if st != "other"}
            parts["other"] = r["frag_total"] - sum(parts.values())
            tot = r["frag_total"]; left = 0
            for st in STAGES:
                w = 100 * parts[st] / tot
                ax.barh(-y, w, left=left, color=COLOR[st], height=0.7, edgecolor="white", linewidth=1.5)
                if w >= 4: ax.text(left + w / 2, -y, f"{w:.0f}", ha="center", va="center", fontsize=8, color=INK)
                left += w
            f = {st: parts[st] / tot for st in STAGES}
            seed = f["seed_lookup"] + f["seed_anchor_sort"]
            smx_only = 1 / (1 - f["align"] + f["align"] / smx)
            both = 1 / (1 - f["align"] - seed + f["align"] / smx + seed / pim)
            lim = 1 / (1 - f["align"] - seed + f["align"] / smx)
            # conservative: only the DRAM-bound parts go to PIM (lookup + gather; sr's fused gather+merge is compute-bound)
            lg = (r.get("seed_lookup", 0) + r.get("anchor_gather", 0)) / tot
            lg_both = 1 / (1 - f["align"] - lg + f["align"] / smx + lg / pim)
            rows.append(dict(set=s, preset=p, **{st + "_pct": 100 * f[st] for st in STAGES}, seed_pct=100 * seed,
                             lookup_gather_pct=100 * lg, smx_only=smx_only, smx_pim10=both, smx_pim_limit=lim,
                             smx_pim10_lookup_gather_only=lg_both))
            labels.append(f"{PLABEL[p].split(' (')[0]} · {SETLABEL[s]}"); ys.append(-y); y += 1
        y += 0.4
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9); ax.grid(axis="y", visible=False); ax.set_xlim(0, 100)
    ax.set_xlabel("% of total mapping time (1 thread, NUMA-pinned, median of 3)")
    ax.legend(handles=[Patch(color=COLOR[s], label=LABEL[s]) for s in STAGES], ncol=6, fontsize=8,
              loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.suptitle("Simulated vs real HG002 reads: per-stage breakdown (GRCh38)", x=0.01, y=1.1, ha="left", color=INK)
    save(fig, out, "fig8_sim_vs_real")
    a = pd.DataFrame(rows); a.to_csv(os.path.join(out, "sim_vs_real_amdahl.csv"), index=False)
    print(a.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rundirs", nargs="+"); ap.add_argument("--stream-dir", default="results/profile_8646175")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "out"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = pd.concat([load(d) for d in a.rundirs], ignore_index=True)
    sets = [s for s in ("sim", "real") if s in set(df["set"])]
    med = pinned_median(df)
    fig6(med, sets, a.out)
    fig7(df, sets, a.out, stream_triad(os.path.join(a.stream_dir, "stream_t1.txt")),
         stream_triad(os.path.join(a.stream_dir, "stream_tN.txt")))
    fig8(med, sets, a.out)
