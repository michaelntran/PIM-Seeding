"""Load uPIMulator SEED runs (slurm/13_seed_sim.sbatch output dirs) into one table, and fit DPU cost models.

Run dir name: <preset>_dpu<id>_t<tasklets>[_m<mode>]; each holds stats.txt (export counts), log.txt (uPIMulator counters),
optionally compiler.txt. mode: 0 raw u64 positions, 1 packed 5 B, 2 delta + LEB128 varint.
"""
import glob, os, re
import numpy as np
import pandas as pd

ORIG_DPUS = {66, 2326, 323, 2442, 1229, 680}   # first six simulated DPUs (busiest + typical per preset)


def load(dirs):
    rows = []
    for d0 in dirs:
        for d in sorted(glob.glob(os.path.join(d0, "*_t*"))):
            m = re.search(r"_t(\d+)(?:_m(\d))?$", d)
            if not m or not os.path.exists(f"{d}/log.txt"):
                continue
            st = pd.read_csv(f"{d}/stats.txt", sep="\t").iloc[0]
            lg = dict(l.strip().split(": ") for l in open(f"{d}/log.txt") if ": " in l)
            g = lambda k: float(next((v for kk, v in lg.items() if kk.endswith(k)), 0))   # absent counter = 0
            comp = open(f"{d}/compiler.txt").read().strip() if os.path.exists(f"{d}/compiler.txt") else "lanhin"
            rows.append(dict(preset=st.preset, dpu=int(st.dpu), tasklets=int(m.group(1)), mode=int(m.group(2) or 0),
                             compiler=comp, run=os.path.basename(d0), lookups=st.queries, hits=st.hits,
                             probes=st.probes_per_lookup, cycles=g("_logic_cycle"), instr=g("_num_instructions"),
                             run_cyc=g("_breakdown_run"), dma=g("_breakdown_dma"), etc=g("_breakdown_etc"),
                             bp=g("_backpressure"), mram_rd=g("_read_bytes"), mram_wr=g("_write_bytes")))
    s = pd.DataFrame(rows)
    # the same (preset, dpu, tasklets, mode) may have been rerun; keep the first
    return s.drop_duplicates(["preset", "dpu", "tasklets", "mode"]).reset_index(drop=True)


def fit(s, by_preset=True):
    """cycles = a * lookups + b * positions, least squares (no intercept). Returns {preset or '*': (a, b, mean |rel err|)}."""
    out = {}
    groups = s.groupby("preset") if by_preset else [("*", s)]
    for p, g in groups:
        A, y = g[["lookups", "hits"]].values.astype(float), g["cycles"].values
        c = np.linalg.lstsq(A, y, rcond=None)[0]
        out[p] = (c[0], c[1], float(np.abs(A @ c / y - 1).mean()), len(g))
    return out
