#!/usr/bin/env python3
"""Preliminary figures from a profiling run (slurm/02_profile.sbatch output).

Usage: .venv/bin/python figures/plot_prelim.py results/profile_<jobid> [--smx-align-speedup X]

Figures (written to figures/out/):
  fig1_stage_breakdown   per-stage share of mapping time, per preset (1 thread and all cores)
  fig2_hw_metrics        IPC / L1D MPKI / DRAM fills per kilo-instruction per stage (1 thread)
  fig3_roofline          instruction roofline: GIPS vs instructions per DRAM byte, per stage
  fig4_amdahl            end-to-end speedup vs seed-lookup speedup, without / with SMX alignment
  fig5_after_smx         stage shares before and after accelerating alignment by the SMX factor
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGES = ["sketch", "seed_lookup", "seed_anchor_sort", "chain", "align", "other"]
LABEL = {"sketch": "Sketch (minimizers)", "seed_lookup": "Seed lookup (index)", "seed_anchor_sort": "Anchor build + sort",
         "chain": "Chaining", "align": "Alignment (ksw2)", "other": "Other"}
# categorical palette, fixed order (dataviz reference palette, light mode); "other" is neutral gray
COLOR = {"sketch": "#257de0", "seed_lookup": "#f47230", "seed_anchor_sort": "#00b894",
         "chain": "#f2a600", "align": "#ee7fac", "other": "#b4b4b4"}
PRESETS = ["sr", "map-hifi", "map-ont"]
PLABEL = {"sr": "Short reads (sr)", "map-hifi": "HiFi-like (map-hifi)", "map-ont": "ONT (map-ont)"}
PMARK = {"sr": "o", "map-hifi": "s", "map-ont": "^"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(rundir):
    df = pd.read_csv(os.path.join(rundir, "stages.csv"), header=None, names=["preset", "mode", "stage", "metric", "value"])
    return df


def stage_table(df, mode, metric="time_s"):
    d = df[(df["mode"] == mode) & (df["metric"] == metric) & (df["stage"].isin(STAGES))]
    return d.pivot_table(index="preset", columns="stage", values="value", aggfunc="sum").reindex(index=PRESETS, columns=STAGES)


def modes(df):
    m = sorted(set(df["mode"]) - {"t1", "t1hw"}, key=lambda s: int(re.sub(r"\D", "", s) or 0))
    return m[-1] if m else "t1"


def stream_triad(path):
    for line in open(path):
        if line.startswith("Triad:"):
            return float(line.split()[1]) / 1e3  # MB/s -> GB/s
    return None


def save(fig, outdir, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


def fig1(df, outdir, ntag):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, mode, title in [(axes[0], "t1", "1 thread (NUMA-local, median of 3)"), (axes[1], ntag, f"{ntag[1:]} threads")]:
        t = stage_table(df, mode)
        frac = t.div(t.sum(axis=1), axis=0) * 100
        y = np.arange(len(PRESETS))
        left = np.zeros(len(PRESETS))
        for s in STAGES:
            v = frac[s].fillna(0).values
            ax.barh(y, v, left=left, color=COLOR[s], height=0.6, edgecolor="white", linewidth=1.5, label=LABEL[s])
            for yi, (l, w) in enumerate(zip(left, v)):
                if w >= 7:
                    ax.text(l + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=8, color=INK)
            left += v
        ax.set_yticks(y, [PLABEL[p] for p in PRESETS])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of mapping CPU time (%)")
        ax.set_title(title, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()  # shared y: invert once
    axes[0].legend(ncol=6, loc="upper left", bbox_to_anchor=(0, -0.22), fontsize=8.5, handlelength=1.2)
    fig.suptitle("minimap2 per-stage runtime breakdown (GRCh38)", x=0.01, y=1.04, ha="left", color=INK)
    save(fig, outdir, "fig1_stage_breakdown")


def hw_table(df):
    d = df[(df["mode"] == "t1hw") & (df["stage"].isin(STAGES))]
    return d.pivot_table(index=["preset", "stage"], columns="metric", values="value", aggfunc="sum")


def fig2(df, outdir):
    h = hw_table(df)
    if h.empty:
        print("no HW counter data; skipping fig2"); return
    h["ipc"] = h["instructions"] / h["cycles"]
    h["l1d_mpki"] = 1e3 * h["l1d_read_miss"] / h["instructions"]
    h["dram_pki"] = 1e3 * h["dram_fill"] / h["instructions"]
    metrics = [("ipc", "IPC (instructions / cycle)"), ("l1d_mpki", "L1D misses per kilo-instr."), ("dram_pki", "DRAM fills per kilo-instr.")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    w = 0.8 / len(STAGES)
    x = np.arange(len(PRESETS))
    for ax, (m, title) in zip(axes, metrics):
        for i, s in enumerate(STAGES):
            vals = [h.loc[(p, s), m] if (p, s) in h.index else np.nan for p in PRESETS]
            ax.bar(x + (i - (len(STAGES) - 1) / 2) * w, vals, width=w * 0.92, color=COLOR[s], label=LABEL[s])
        ax.set_xticks(x, [p for p in PRESETS])
        ax.set_title(title, color=INK, loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].legend(ncol=6, loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=8.5, handlelength=1.2)
    fig.suptitle("Per-stage microarchitectural behavior (1 thread, AMD EPYC 7313)", x=0.01, y=1.04, ha="left", color=INK)
    save(fig, outdir, "fig2_hw_metrics")


def fig3(df, rundir, outdir):
    h = hw_table(df)
    if h.empty:
        print("no HW counter data; skipping fig3"); return
    t = df[(df["mode"] == "t1hw") & (df["metric"] == "time_s")].set_index(["preset", "stage"])["value"]
    bw = stream_triad(os.path.join(rundir, "stream_t1.txt")) or 20.0
    cyc = h["cycles"].sum(); secs = t[[i for i in h.index if i in t.index]].sum()
    ghz = cyc / secs / 1e9 if secs > 0 else 3.0
    peak = 6 * ghz  # GIPS: Zen 3 dispatch width (6 macro-ops/cycle) as the compute ceiling
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    xs = np.logspace(-2, 5, 300)
    ax.plot(xs, np.minimum(xs * bw, peak), color=INK, lw=2)
    ax.text(0.012, 0.012 * bw * 1.25, f"DRAM BW (STREAM triad, 1 thread) = {bw:.1f} GB/s", rotation=0, fontsize=8, color=INK2)
    ax.text(9e4, peak * 1.12, f"peak ≈ 6 IPC (Zen 3 dispatch) × {ghz:.2f} GHz", fontsize=8, color=INK2, ha="right")
    lookup_bw, lookup_pts = [], []
    for p in PRESETS:
        for s in STAGES:
            if (p, s) not in h.index or (p, s) not in t.index:
                continue
            r = h.loc[(p, s)]
            dram_bytes = max(r["dram_fill"], 1) * 64
            ai = r["instructions"] / dram_bytes
            gips = r["instructions"] / t[(p, s)] / 1e9
            ax.scatter(ai, gips, s=55, marker=PMARK[p], color=COLOR[s], edgecolor="white", linewidth=1.5, zorder=3)
            if s == "seed_lookup":
                lookup_bw.append(dram_bytes / t[(p, s)] / 1e9); lookup_pts.append((ai, gips))
    # reference point: random pointer chase from hwcheck
    hc = os.path.join(rundir, "hwcheck.csv")
    if os.path.exists(hc):
        c = pd.read_csv(hc, header=None, names=["tag", "stage", "metric", "value"])
        c = c[c["stage"] == "seed_lookup"].set_index("metric")["value"]
        if "dram_fill" in c and c["dram_fill"] > 0:
            ai = c["instructions"] / (c["dram_fill"] * 64); g = c["instructions"] / c["time_s"] / 1e9
            ax.scatter(ai, g, s=55, marker="X", color=INK2, zorder=3)
            ax.annotate("random pointer chase\n(pure DRAM latency)", (ai, g), xytext=(6, -14), textcoords="offset points", fontsize=8, color=INK2)
    if lookup_bw:
        ax_, ay_ = max(lookup_pts, key=lambda q: q[1])
        ax.annotate(f"seed lookup: {min(lookup_bw):.1f}–{max(lookup_bw):.1f} GB/s achieved\n({100*max(lookup_bw)/bw:.0f}% of STREAM) → latency-bound",
                    (ax_, ay_), xytext=(60, -70), textcoords="offset points", fontsize=8, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e-2, 1e5); ax.set_ylim(1e-2, peak * 3)
    ax.set_xlabel("Operational intensity (instructions / DRAM byte)")
    ax.set_ylabel("Performance (giga-instructions / s)")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", color=COLOR[s], label=LABEL[s], markersize=7) for s in STAGES]
    hs += [Line2D([], [], marker=PMARK[p], ls="", color=INK2, label=PLABEL[p], markersize=7) for p in PRESETS]
    ax.legend(handles=hs, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("Instruction roofline of minimap2 stages (1 thread)", color=INK, loc="left")
    ax.text(0, -0.2, "DRAM bytes = DRAM-sourced L1D fills × 64 B (excludes L2-prefetched lines → streaming stages' intensity is an upper bound)",
            transform=ax.transAxes, fontsize=7, color=INK2)
    save(fig, outdir, "fig3_roofline")


PIM_SETS = [(("seed_lookup", "seed_anchor_sort"), "-", "lookup + whole anchor stage (gather + sort) on PIM"),
            (("seed_lookup", "anchor_gather"), "--", "lookup + anchor gather on PIM (sort stays on host)"),
            (("seed_lookup",), ":", "lookup only on PIM")]


def gather_share(split_dirs, ntag):
    """Fraction of the anchor stage that is the DRAM-bound gather, per preset, from slurm/05 runs at the same
    thread count (simulated reads). sr's gather is fused with a compute-bound heap merge -> counted as 0."""
    d = pd.concat([pd.read_csv(os.path.join(x, "stages.csv"), header=None,
                               names=["preset", "mode", "stage", "metric", "value"]) for x in split_dirs])
    d = d[(d["mode"] == f"sim_scale_{ntag}") & (d["metric"] == "time_s")].set_index(["preset", "stage"])["value"]
    return {p: (d.get((p, "anchor_gather"), 0.0) / d[(p, "seed_anchor_sort")]) for p in PRESETS}


def amdahl(frac, pim_stages, s_seed, a_align):
    f_pim = sum(frac[x] for x in pim_stages)
    rest = 1 - f_pim - frac["align"]
    return 1 / (rest + f_pim / s_seed + frac["align"] / a_align)


def fig4(df, outdir, ntag, smx, gshare=None):
    t = stage_table(df, ntag)
    frac = t.div(t.sum(axis=1), axis=0)
    sets = PIM_SETS
    if gshare:
        frac["anchor_gather"] = [frac.loc[p, "seed_anchor_sort"] * gshare[p] for p in frac.index]
        print("anchor gather share of anchor stage:", {p: round(v, 3) for p, v in gshare.items()})
    else:  # two curves only: draw lookup-only dashed for readability
        sets = [(st, "--" if ls == ":" else ls, lab) for st, ls, lab in PIM_SETS if "anchor_gather" not in st]
    s = np.logspace(0, 3, 200)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for ax, a, title in [(axes[0], 1.0, "PIM seeding only"), (axes[1], smx, f"PIM seeding + SMX alignment (×{smx:g})")]:
        for p, c in zip(PRESETS, ["#257de0", "#f47230", "#00b894"]):
            if p not in frac.index or frac.loc[p].isna().all():
                continue
            for stages, ls, _ in sets:
                y = amdahl(frac.loc[p], stages, s, a)
                ax.plot(s, y, color=c, lw=2, ls=ls, label=PLABEL[p] if ls == "-" else None)
                if ls == "-" or (ls == "--" and a > 1 and gshare):
                    ax.text(s[-1] * 1.08, y[-1], f"{y[-1]:.2f}×", fontsize=7.5, color=INK, va="center")
        ax.set_xscale("log")
        ax.set_xlabel("Seeding speedup from PIM (×)")
        ax.set_title(title, color=INK, loc="left")
    from matplotlib.lines import Line2D
    axes[0].set_ylabel("End-to-end mapping speedup (×)")
    h, l = axes[0].get_legend_handles_labels()
    h += [Line2D([], [], color=INK2, ls=ls, lw=2) for _, ls, _ in sets]; l += [lab for _, _, lab in sets]
    fig.legend(h, l, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    if gshare:
        fig.text(0.01, -0.17, "Gather share of the anchor stage from the 32-thread split runs (HiFi "
                 f"{gshare['map-hifi']:.0%}, ONT {gshare['map-ont']:.0%}). sr builds anchors with a fused, compute-bound "
                 "gather + heap merge, so its dashed curve equals lookup only.", fontsize=7.5, color=INK2)
    fig.suptitle(f"Amdahl projection from measured stage fractions ({ntag.replace('t', '')} threads, simulated reads)",
                 x=0.01, y=1.04, ha="left", color=INK)
    save(fig, outdir, "fig4_amdahl")


def fig5(df, outdir, ntag, smx):
    t = stage_table(df, ntag)
    rows, labels = [], []
    for p in PRESETS:
        if p not in t.index: continue
        base = t.loc[p].fillna(0)
        acc = base.copy(); acc["align"] /= smx
        for v, lab in [(base, f"{p}\nCPU"), (acc, f"{p}\n+SMX align")]:
            rows.append(v / v.sum() * 100); labels.append(lab)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(len(rows)) + np.repeat(np.arange(len(rows) // 2) * 0.5, 2)
    bottom = np.zeros(len(rows))
    for s in STAGES:
        v = np.array([r[s] for r in rows])
        ax.bar(x, v, bottom=bottom, color=COLOR[s], width=0.8, edgecolor="white", linewidth=1.5, label=LABEL[s])
        for xi, (b, h) in enumerate(zip(bottom, v)):
            if s in ("seed_lookup", "seed_anchor_sort") and h >= 4:
                ax.text(x[xi], b + h / 2, f"{h:.0f}%", ha="center", va="center", fontsize=8, color=INK)
        bottom += v
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylabel("Share of remaining time (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=1, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    seed_sh = [r["seed_lookup"] + r["seed_anchor_sort"] for r in rows[1::2]]
    ax.set_title(f"After SMX alignment (×{smx:g}), seeding is {min(seed_sh):.0f}–{max(seed_sh):.0f}% of remaining time", color=INK, loc="left")
    save(fig, outdir, "fig5_after_smx")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("--smx-align-speedup", type=float, default=274.0,
                    help="alignment speedup for SMX; 274x = SMX-accelerated minimap2 alignment (Doblas et al., MICRO'25, Sec. 9.3)")
    ap.add_argument("--hw-repeats", help="repeat-run dir (slurm/03_repeat.sbatch); use median for HW figures")
    ap.add_argument("--split", nargs="+", help="slurm/05 run dirs; adds the lookup + gather-only curve to fig4")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "out"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load(a.rundir)
    if a.hw_repeats:
        r = load(a.hw_repeats)
        r = r[r["mode"].str.startswith("t1hw_r")]
        nrep = r["mode"].nunique()
        r = r.groupby(["preset", "stage", "metric"], as_index=False)["value"].median()
        r1 = r.copy(); r1["mode"] = "t1"   # 1-thread timing panel also uses the pinned medians
        r["mode"] = "t1hw"
        df = pd.concat([df[~df["mode"].isin(["t1", "t1hw"])], r[df.columns], r1[df.columns]], ignore_index=True)
        print(f"using median of {nrep} repeat runs for HW metrics")
    ntag = modes(df)
    fig1(df, a.out, ntag); fig2(df, a.out); fig3(df, a.rundir, a.out)
    fig4(df, a.out, ntag, a.smx_align_speedup, gather_share(a.split, ntag) if a.split else None); fig5(df, a.out, ntag, a.smx_align_speedup)
    # summary table for slides
    t = stage_table(df, ntag); frac = (t.div(t.sum(axis=1), axis=0) * 100).round(1)
    frac.to_csv(os.path.join(a.out, "stage_fractions_pct.csv")); print(frac)


if __name__ == "__main__":
    main()
