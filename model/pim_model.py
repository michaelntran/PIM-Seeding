#!/usr/bin/env python3
"""Analytical model of minimap2 seeding (index lookup + position gather) offloaded to UPMEM PIM.

Inputs (all measured by us):
  results/buckets_<job>/buckets.<set>.<preset>.csv  per-index-bucket lookups / kept seeds / kept hits (slurm/06)
  results/split_scale_<job>/stages.csv                CPU stage times at 32 threads (slurm/05)
Hardware parameters: UPMEM, as characterized in PrIM (Gomez-Luna et al., arXiv 2105.03814v6):
  350 MHz DPU, 24 tasklets (>=11 fill the 14-stage pipeline -> ~1 instr/cycle), 64 MB MRAM / DPU,
  MRAM DMA latency = alpha + 0.5 cycles/B (alpha 77 read / 61 write), random fine-grained MRAM access 72.58 MB/s
  per DPU, host transfers measured per rank (64 DPUs): CPU->DPU 6.68 GB/s, DPU->CPU 4.74 GB/s, and NOT simultaneous
  across ranks in the SDK they used (Sec. 3.4, 5.1.1).

PIM kernel modeled (bucket-partitioned index, one DPU owns ~6.4 of the 16,384 minimap2 buckets):
  host sketches reads, sends each minimizer (8 B: bucket-local key + query index) to the DPU owning its bucket;
  each DPU tasklet probes the bucket's hash table in MRAM (key + value DMAs), applies the occurrence cutoff,
  DMAs the position list (n x 8 B, <=2 KB per DMA) and streams hits back (8 B each) plus a 4 B count per lookup;
  host builds anchors from returned positions and runs the (unchanged) radix sort / heap merge, chaining, alignment.
"""
import argparse, glob, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

F_DPU = 350e6
N_DPU = 2560
DPU_PER_RANK = 64
H2D_RANK, D2H_RANK = 6.68e9, 4.74e9           # B/s per rank (PrIM Sec. 3.4)
BETA = 0.5                                     # cycles / byte
# DMA-engine occupancy per small transfer: optimistic = calibrated to PrIM's random-access rate
# (72.58 MB/s of 8 B accesses -> 38.6 cycles each, i.e. fixed part ~34.6); pessimistic = full read latency alpha=77
ALPHA_OCC = {"opt": 34.6, "pess": 77.0}
ALPHA_W = 61.0
INSTR_LOOKUP = {"opt": 40, "pess": 120}        # hash, probe, compare, bookkeeping per minimizer
INSTR_HIT = {"opt": 2, "pess": 8}              # per returned position
PROBES = {"opt": 1.2, "pess": 2.0}             # khash probes per lookup (load factor <= 0.77)
# Host<->DPU transfer cases (B/s, whole system): one rank at a time at PrIM's per-rank rate; full-system parallel
# transfers as measured by UPMEM Unleashed (arXiv 2510.15927, Fig. 11: 40 ranks, DPU->CPU ~11-12, CPU->DPU ~23-25 GB/s);
# and the idealized linear scaling of the per-rank rate to all 40 ranks.
XFER = {"serial": (H2D_RANK, D2H_RANK), "measured": (24e9, 11.5e9), "parallel": (40 * H2D_RANK, 40 * D2H_RANK)}
# uPIMulator runs (slurm/13_seed_sim.sbatch): 6 original + 30 held-out DPUs (mode 0), and the two encodings
SIM_RUNS = ["results/seed_sim_8880266", "results/seed_sim_8881576", "results/seed_sim_enc"]
POS_BYTES = "results/position_bytes.csv"     # model/position_bytes.py over all exported DPUs
# case -> (kernel mode, bytes-per-position column of POS_BYTES). Modes 1/2 are byte-at-a-time encoders; 3/4 are the
# optimized ones (split u32 + high-byte packing; LEB128 in 32-bit arithmetic), same or near-same bytes, fewer cycles.
ENC = {"sim": (0, "raw"), "sim_pack5": (1, "pack5"), "sim_varint": (2, "varint"),
       "sim_split5": (3, "split5"), "sim_varint_fast": (4, "varint")}


def sim_params(run_dirs, pos_bytes):
    """Per preset: DPU cycles = a * lookups + b_mode * positions, and DPU->CPU bytes per position, for each encoding.
    a, b_0: least squares over all 16-tasklet raw-mode runs of that preset. b_mode = b_0 + extra cycles per position,
    measured on DPUs simulated in both raw and that mode. Bytes per position: hits-weighted mean over exported DPUs."""
    from upim_runs import load, fit
    s = load([d for d in run_dirs if os.path.isdir(d)])
    s = s[(s.tasklets == 16) & (s.compiler == "lanhin")]
    base = fit(s[s["mode"] == 0])
    pb = pd.read_csv(pos_bytes) if pos_bytes and os.path.exists(pos_bytes) else None
    out = {}
    for p, (a, b0, err, n) in base.items():
        print(f"sim {p}: cycles = {a:.1f} x lookups + {b0:.2f} x positions  (raw; {n} DPUs, mean |err| {err:.1%})")
        for case, (mode, col) in ENC.items():
            if mode == 0:
                b, nbytes = b0, 8.0
            else:
                r = s[(s.preset == p) & (s["mode"] == mode)].merge(
                    s[(s.preset == p) & (s["mode"] == 0)][["dpu", "cycles"]], on="dpu", suffixes=("", "_raw"))
                if r.empty or pb is None:
                    continue
                b = b0 + ((r.cycles - r.cycles_raw).sum() / r.hits.sum())
                g = pb[pb.preset == p]; nbytes = float((g[col] * g.hits).sum() / g.hits.sum())
                print(f"    {case}: +{b - b0:.2f} cycles/position, {nbytes:.2f} B/position")
            out[(p, case)] = (a, b, nbytes)
    return out


def dpu_cycles(b, case):
    """Per-bucket DPU cycles: max(instruction cycles, DMA-engine occupancy); tasklets overlap the two."""
    a = ALPHA_OCC[case]
    look, kept_multi, dma2k, hits = b["lookups"], b["kept_multi_seeds"], b["kept_dma2k"], b["kept_hits"]
    # probe: key read (8 B) per probe; value read (8 B) when found
    dma = look * PROBES[case] * (a + BETA * 8) + b["found"] * (a + BETA * 8)
    # gather position lists for kept multi-occurrence seeds (singletons live in the hash value)
    dma += dma2k * a + kept_multi * 0 + (hits - (b["kept_seeds"] - kept_multi)) * 8 * BETA
    # stream results back to MRAM output buffer in 2 KB blocks
    out_bytes = hits * 8 + look * 4
    dma += (out_bytes / 2048.0) * ALPHA_W + out_bytes * BETA
    instr = look * INSTR_LOOKUP[case] + hits * INSTR_HIT[case]
    return np.maximum(instr, dma), instr, dma


def assign(buckets, n_dpu, how):
    if how == "rr":            # static: bucket i -> DPU i mod N (what an index-time layout would do)
        return buckets.index.values % n_dpu
    order = np.argsort(-buckets["cyc"].values)   # LPT: best case if load were known ahead of time
    load = np.zeros(n_dpu); out = np.empty(len(buckets), int)
    for i in order:
        j = load.argmin(); out[i] = j; load[j] += buckets["cyc"].values[i]
    return out


def cpu_times(stage_dirs):
    d = pd.concat([pd.read_csv(os.path.join(x, "stages.csv"), header=None, names=["preset", "mode", "stage", "metric", "value"])
                   for x in stage_dirs])
    d = d[d["mode"].str.match(r"(sim|real)_scale_t32$") & (d["metric"] == "time_s")]
    d["set"] = d["mode"].str.split("_").str[0]
    return d.pivot_table(index=["set", "preset"], columns="stage", values="value", aggfunc="first")


def model(bdir, stage_dirs, threads=32, smx=274.0, sim_runs=SIM_RUNS, pos_bytes=POS_BYTES):
    cpu = cpu_times(stage_dirs)
    rows, per_dpu = [], {}
    sp = sim_params(sim_runs, pos_bytes) if sim_runs else {}
    for f in sorted(glob.glob(os.path.join(bdir, "buckets.*.csv"))):
        s, p = re.match(r".*buckets\.(sim|real)\.(.+)\.csv$", f).groups()
        b = pd.read_csv(f).set_index("bucket")
        c = cpu.loc[(s, p)]
        wall = lambda x: c.get(x, 0.0) / threads                 # summed CPU-seconds -> wall at 32 threads
        gather = "anchor_gather" if p != "sr" else None          # sr: fused gather+merge stays on host (conservative)
        t_cpu_off = wall("seed_lookup") + (wall(gather) if gather else 0.0)
        t_total = wall("frag_total")
        h2d_bytes = b["lookups"].sum() * 8
        cases = ["opt", "pess"] + [cs for cs in ENC if (p, cs) in sp]
        for case in cases:
            if case in ENC:
                a_l, a_h, nbytes = sp[(p, case)]
                cyc = a_l * b["lookups"] + a_h * b["kept_hits"]
                instr = dma = np.zeros(len(b))
            else:
                cyc, instr, dma = dpu_cycles(b, case); nbytes = 8.0
            d2h_bytes = b["kept_hits"].sum() * nbytes + b["lookups"].sum() * 4
            b["cyc"] = cyc
            for how in ("rr", "lpt"):
                dpu = np.bincount(assign(b, N_DPU, how), weights=cyc, minlength=N_DPU)
                if how == "rr": per_dpu[(s, p, case)] = dpu
                t_kernel = dpu.max() / F_DPU
                for xfer, (bw_h2d, bw_d2h) in XFER.items():
                    t_h2d, t_d2h = h2d_bytes / bw_h2d, d2h_bytes / bw_d2h
                    t_pim = t_h2d + t_kernel + t_d2h
                    new_total = t_total - t_cpu_off + t_pim
                    align = wall("align")
                    rows.append(dict(set=s, preset=p, dpu_case=case, assign=how, xfer=xfer,
                                     lookups=int(b["lookups"].sum()), kept_hits=int(b["kept_hits"].sum()),
                                     h2d_MB=h2d_bytes / 1e6, d2h_MB=d2h_bytes / 1e6,
                                     dpu_mean_ms=1e3 * dpu.mean() / F_DPU, dpu_max_ms=1e3 * t_kernel,
                                     imbalance=dpu.max() / dpu.mean(), dma_bound_frac=float((dma > instr).mean()),
                                     t_h2d_ms=1e3 * t_h2d, t_d2h_ms=1e3 * t_d2h, t_pim_ms=1e3 * t_pim,
                                     t_cpu_offloaded_ms=1e3 * t_cpu_off, t_cpu_total_ms=1e3 * t_total,
                                     seed_speedup=t_cpu_off / t_pim,
                                     e2e_pim=t_total / new_total,
                                     e2e_smx=t_total / (t_total - align + align / smx),
                                     e2e_smx_pim=t_total / (new_total - align + align / smx)))
    return pd.DataFrame(rows), per_dpu


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buckets_dir"); ap.add_argument("stage_dirs", nargs="+")
    ap.add_argument("--out", default="figures/out")
    ap.add_argument("--sim-runs", nargs="*", default=SIM_RUNS, help="uPIMulator run dirs for the sim cases (none to skip)")
    ap.add_argument("--pos-bytes", default=POS_BYTES, help="bytes per position per encoding (model/position_bytes.py)")
    a = ap.parse_args()
    df, per_dpu = model(a.buckets_dir, a.stage_dirs, sim_runs=a.sim_runs, pos_bytes=a.pos_bytes)
    df.to_csv(os.path.join(a.out, "pim_model.csv"), index=False)
    np.save(os.path.join(a.out, "pim_per_dpu.npy"), per_dpu, allow_pickle=True)
    pd.set_option("display.width", 250)
    cols = ["set", "preset", "dpu_case", "assign", "xfer", "dpu_max_ms", "imbalance", "t_h2d_ms", "t_d2h_ms", "t_pim_ms",
            "t_cpu_offloaded_ms", "seed_speedup", "e2e_pim", "e2e_smx", "e2e_smx_pim"]
    print(df[cols].round(3).to_string(index=False))
