#!/usr/bin/env python3
"""Fig 11 + transfer-volume table from the PIM model (figures/out/pim_model.csv).

  fig11_pim_bandwidth   seeding speedup vs DPU->CPU transfer bandwidth, 8/4/2-byte positions, per read type
  table_transfer.{csv,md,png}  positions returned per minimizer, bytes returned per read / per base, break-even bandwidth
Model: PIM time = CPU->DPU bytes / (B x 6.68/4.74) + slowest-DPU kernel (uPIMulator-calibrated, round-robin buckets)
       + DPU->CPU bytes / B.   Position compression is assumed free on the DPU (not modeled).
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(__file__))
from plot_prelim import PRESETS, PLABEL, INK, INK2, save

OUT = os.path.join(os.path.dirname(__file__), "out")
H2D_OVER_D2H = 6.68 / 4.74
PRIM_D2H, MEAS_D2H, IDEAL_D2H = 4.74, 11.5, 4.74 * 40   # GB/s: PrIM 1 rank; UPMEM Unleashed 40 ranks; ideal
# read-set sizes (seqkit stats, slurm/01 and slurm/04): reads, bases
READS = {("sim", "sr"): (400000, 60.0e6), ("real", "sr"): (400000, 59.2e6),
         ("sim", "map-hifi"): (10298, 154.4e6), ("real", "map-hifi"): (8109, 150.0e6),
         ("sim", "map-ont"): (12446, 123.5e6), ("real", "map-ont"): (24386, 150.0e6)}
POS_BYTES = [(8, "-", "8 B / position (as modeled)"), (4, "--", "4 B / position"), (2, ":", "2 B / position (delta-coded)")]
SETLABEL = {"sim": "simulated", "real": "real HG002"}
PCOLOR = {"sr": "#257de0", "map-hifi": "#f47230", "map-ont": "#00b894"}


def rows():
    df = pd.read_csv(os.path.join(OUT, "pim_model.csv"))
    c = "sim" if (df.dpu_case == "sim").any() else "pess"   # uPIMulator-calibrated kernel when available
    d = df[(df.dpu_case == c) & (df["assign"] == "rr") & (df.xfer == "serial")]
    return d.set_index(["set", "preset"])


def bytes_back(r, pb):
    return r.kept_hits * pb + r.lookups * 4


def t_pim(r, pb, bw):  # seconds; bw in B/s (DPU->CPU)
    return r.lookups * 8 / (bw * H2D_OVER_D2H) + r.dpu_max_ms / 1e3 + bytes_back(r, pb) / bw


def break_even(r, pb):
    slack = (r.t_cpu_offloaded_ms - r.dpu_max_ms) / 1e3
    need = r.lookups * 8 / H2D_OVER_D2H + bytes_back(r, pb)
    return need / slack / 1e9 if slack > 0 else np.inf


def fig11(d):
    bw = np.logspace(np.log10(1), np.log10(400), 300) * 1e9
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), sharey=True)
    for ax, p in zip(axes, PRESETS):
        for s, alpha in (("real", 1.0), ("sim", 0.35)):
            r = d.loc[(s, p)]
            for pb, ls, _ in POS_BYTES:
                sp = (r.t_cpu_offloaded_ms / 1e3) / t_pim(r, pb, bw)
                ax.plot(bw / 1e9, sp, color=PCOLOR[p], ls=ls, lw=2, alpha=alpha)
            if s == "real":
                be = break_even(r, 8)
                if np.isfinite(be) and be < 400:
                    ax.plot([be], [1], "o", color=PCOLOR[p], ms=7, mec="white", zorder=4)
                    ax.annotate(f"break-even\n{be:.0f} GB/s", (be, 1), xytext=(6, -28), textcoords="offset points",
                                fontsize=8, color=INK)
                cap = r.t_cpu_offloaded_ms / r.dpu_max_ms
                ax.axhline(cap, color=PCOLOR[p], lw=0.8, ls=(0, (1, 3)))
                ax.text(1.05, cap * 1.08, f"DPU-only limit {cap:.0f}×", fontsize=7.5, color=INK2)
        ax.axhline(1, color=INK, lw=1)
        for x, lab, ls in ((PRIM_D2H, "PrIM\n1 rank\n4.7", "--"), (MEAS_D2H, "Unleashed\n40 ranks\n11.5", "-"),
                           (IDEAL_D2H, "ideal ×40\n190", "--")):
            ax.axvline(x, color=INK2, lw=1.2 if ls == "-" else 1, ls=ls)
            ax.text(x * 1.08, 0.055, lab, fontsize=7.5, color=INK2, va="bottom")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(1, 400); ax.set_ylim(0.05, 60)
        ax.set_xlabel("DPU→CPU transfer bandwidth (GB/s)")
        ax.set_title(PLABEL[p], loc="left", color=INK)
        ax.set_yticks([0.1, 0.3, 1, 3, 10, 30], ["0.1×", "0.3×", "1×", "3×", "10×", "30×"])
    axes[0].set_ylabel("Seeding speedup vs 32 CPU threads")
    leg = [Line2D([], [], color=INK2, ls=ls, lw=2, label=lab) for _, ls, lab in POS_BYTES]
    leg += [Line2D([], [], color=INK2, lw=2, label="real HG002 reads"), Line2D([], [], color=INK2, lw=2, alpha=0.35, label="simulated reads")]
    fig.legend(handles=leg, ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("What it takes for PIM seeding to win: speedup vs host transfer bandwidth (2,560 DPUs, kernel from uPIMulator)",
                 x=0.01, y=1.03, ha="left", color=INK)
    save(fig, OUT, "fig11_pim_bandwidth")


def table(d):
    t = []
    for p in PRESETS:
        for s in ("sim", "real"):
            r = d.loc[(s, p)]; nreads, nbases = READS[(s, p)]
            t.append({"read set": f"{PLABEL[p].split(' (')[0]} · {SETLABEL[s]}",
                      "minimizers looked up": f"{r.lookups / 1e6:.1f} M",
                      "positions returned": f"{r.kept_hits / 1e6:.0f} M",
                      "positions / minimizer": f"{r.kept_hits / r.lookups:.1f}",
                      "bytes back / read": f"{bytes_back(r, 8) / nreads / 1e3:.1f} KB",
                      "bytes back / base read": f"{bytes_back(r, 8) / nbases:.0f} B",
                      "CPU time offloaded (32 thr)": f"{r.t_cpu_offloaded_ms:.0f} ms",
                      "MB back / ms CPU saved": f"{bytes_back(r, 8) / 1e6 / r.t_cpu_offloaded_ms:.1f}",
                      "break-even BW, 8 B": f"{break_even(r, 8):.0f} GB/s",
                      "break-even BW, 2 B": f"{break_even(r, 2):.0f} GB/s"})
    t = pd.DataFrame(t)
    t.to_csv(os.path.join(OUT, "table_transfer.csv"), index=False)
    with open(os.path.join(OUT, "table_transfer.md"), "w") as f:
        f.write("| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n")
        for _, row in t.iterrows(): f.write("| " + " | ".join(row.values) + " |\n")
    keep = ["read set", "positions / minimizer", "bytes back / base read", "CPU time offloaded (32 thr)",
            "MB back / ms CPU saved", "break-even BW, 8 B", "break-even BW, 2 B"]
    hdr = ["Read set", "Positions\nper minimizer", "Bytes back\nper base read", "CPU time saved\n(32 threads)",
           "MB back per\nms CPU saved", "Break-even BW\n8 B / position", "Break-even BW\n2 B / position"]
    v = t[keep].values
    fig, ax = plt.subplots(figsize=(12, 3.4)); ax.axis("off")
    tb = ax.table(cellText=v, colLabels=hdr, loc="center", cellLoc="center",
                  colWidths=[0.22, 0.12, 0.12, 0.13, 0.13, 0.14, 0.14])
    tb.auto_set_font_size(False); tb.set_fontsize(9.5); tb.scale(1, 2.0)
    for (i, j), c in tb.get_celld().items():
        c.set_edgecolor("#dddddd")
        if j == 0 and i > 0: c.set_text_props(ha="left"); c.PAD = 0.04
        if i == 0: c.set_text_props(color=INK, weight="bold"); c.set_facecolor("#f4f4f4"); c.set_height(c.get_height() * 1.5)
        elif v[i - 1][0].startswith("Short"): c.set_facecolor("#fff4ec")
    ax.set_title("Why short reads lose: as many positions per minimizer as ONT, but far less CPU time saved\n"
                 "per byte sent back (for sr only the lookup is offloaded; the gather is fused into a compute-bound merge)",
                 loc="left", color=INK, fontsize=10, pad=14)
    save(fig, OUT, "table_transfer")
    print(t.to_string(index=False))


if __name__ == "__main__":
    d = rows(); fig11(d); table(d)
