# PIM-Seeding: processing-in-memory for minimap2 seeding

CMSC818J final project. Can UPMEM-style processing-in-memory (PIM) speed up the **seeding** stage of the
[minimap2](https://github.com/lh3/minimap2) read aligner, and what would that add on top of an alignment
accelerator such as SMX (reported 274× alignment speedup)?

The project has three parts:
1. **Profiling** minimap2 v2.28 on simulated and real (GIAB HG002) short, HiFi and ONT reads.
2. **Modeling** seeding on 2,560 UPMEM DPUs.
3. **Simulating** the PIM seeding kernel cycle by cycle in [uPIMulator](https://github.com/VIA-Research/uPIMulator).

## Main findings

- **Seed lookup is latency-bound, not bandwidth-bound.** It is the only memory-side stage on the roofline (fig 3), but uses about 10% of single-thread DRAM bandwidth and about 20% at 32 threads (figs 3, 7). Random, dependent index probes keep only about 4 cache misses in flight. Thousands of independent DRAM banks with many threads each, which is what PIM provides, address exactly this.
- **Once alignment is accelerated, seeding becomes a large share of the remaining runtime** (figs 4, 5).
- **On the DPUs, the seeding kernel is cheap.** The slowest of 2,560 DPUs takes 12–41 ms, versus 74–568 ms of 32-thread CPU time for the same work (real reads; figs 9, 12). Kernel cycles come from uPIMulator on 36 real-workload DPUs; per-read-type fits are within 1.3–2.9% on average (fig 14a).
- **Sending positions back to the CPU decides the outcome.** Seeding speedup at the measured full-system DPU→CPU bandwidth (11.5 GB/s, from UPMEM Unleashed):

  | Real HG002 reads | Seeding speedup (raw positions) | Best DPU-side encoding (simulated) | End-to-end, SMX only | End-to-end, SMX + PIM |
  |---|---|---|---|---|
  | PacBio HiFi | **2.4×** | none helps (raw is best) | 3.03× | **3.33×** |
  | ONT | **1.2×** | 1.5× (split-packed, ≈5 B) | 1.73× | **1.81×** (1.89× packed) |
  | Illumina short reads | 0.24× (slower) | none helps (≤ 0.25×) | 1.30× | 1.09× |

- **Compressing positions on the DPU mostly doesn't pay off** (figs 11, 14b). Positions can't shrink below about 4 B, since a minimizer's few hits are spread across the whole genome. Encoding also costs the 350 MHz, 32-bit DPU 23–142 extra cycles per position (8–11 to copy it raw), so the bottleneck moves from the bus back to the DPU.
- **PIM changes what limits seeding** (figs 15–17 vs fig 3).
  - On the CPU, lookup + gather is random-access bound. At 32 threads it moves 34–42 GB/s, 70–87% of the 48 GB/s random-access roof we measured (`profiling/mlp_chase.c`), though only 15–19% of STREAM.
  - Per unit (fig 18): one core reaches 8–10% of its DRAM roof on seed lookup; one DPU reaches a median 59–64% of its roof (MRAM for ONT and short reads, pipeline for HiFi). With transfers included, every read type sits on the 11.5 GB/s host-link roof.
  - Fig 17 puts both machines on one axis (seed positions per second): each sits near its own limit, and PIM wins only where it sends fewer bytes per position over its link than the CPU pulls from DRAM (HiFi).
- **Short reads lose** because their preset keeps very repetitive minimizers. About 43 positions come back per lookup, while only the lookup itself is offloaded. Fig 11 and `figures/out/table_transfer.md` show the bandwidth each read type needs to break even.

![PIM vs CPU seeding time](figures/out/fig9_pim_breakdown.png)
![Speedup vs host transfer bandwidth](figures/out/fig11_pim_bandwidth.png)

The full experiment log is [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): setup, every job, results and caveats.

## Figures (`figures/out/`)

| Figure | Shows | From |
|---|---|---|
| fig1 | Per-stage runtime breakdown | profiling (E2) |
| fig2 | Per-stage IPC, cache misses, DRAM fills | hardware counters (E3) |
| fig3 | Instruction roofline of minimap2 stages | E3 + STREAM (E4) |
| fig4, fig5 | Amdahl projection: seeding speedup with and without SMX | E2 |
| fig6 | Anchor stage split (gather / sort / heap merge) | E7 |
| fig7 | Thread scaling, 1–32 threads | E8 |
| fig8 | Simulated vs real reads | E7–E9 |
| fig9 | PIM vs CPU seeding time (transfer in / kernel / transfer out) | model + uPIMulator |
| fig10 | End-to-end speedup with SMX and PIM | model + uPIMulator |
| fig11 | Seeding speedup vs DPU→CPU bandwidth, raw and encoded positions | model + uPIMulator |
| fig12 | Simulated vs modeled kernel time per DPU; cycle breakdown | uPIMulator (E11) |
| fig13 | Kernel time and IPC vs tasklets per DPU | uPIMulator (E12) |
| fig14 | (a) kernel-fit validation on 30 held-out DPUs; (b) cost of DPU-side position encodings | uPIMulator (E13, E15) |
| fig15 | Roofline of the seeding kernel on one DPU | uPIMulator (E11, E12) |
| fig16 | CPU and PIM instruction rooflines side by side (compare with fig3), real reads, lookup + gather; CPU random-access roofs | E7, E8, E16 + model + uPIMulator |
| fig17 | Work roofline: CPU and PIM on one axis (seed positions per second), one panel per read type | E8, E16 + model + uPIMulator |
| fig18 | One CPU core vs one DPU, each against its own roofs: the core is latency-bound (8–10% of its DRAM roof), each DPU runs at 59–64% of its limit | E7, E16 + uPIMulator |

## Repository layout

```
profiling/   minimap2 v2.28 instrumentation patch (stage timers, perf_event counters, per-bucket counters), counter check,
             mlp_chase.c (random-access roofs)
pim/         export_dpu.c (one DPU's share of the index + its real-read queries)
             upimulator-870d916.patch (uPIMulator without Docker + the SEED seeding kernel)
model/       pim_model.py: 2,560-DPU model (opt / pess / uPIMulator-calibrated kernel, raw or encoded positions; 3 host-transfer cases)
             upim_runs.py (load uPIMulator runs, fit DPU cost), position_bytes.py (bytes per position per encoding)
figures/     plotting scripts; figures/out/ holds the figures and tables
slurm/       Slurm jobs run on the UMIACS Nexus cluster (numbered in run order) + config.sh
results/     measured outputs used by the figures (stage times, counters, bucket stats, uPIMulator logs)
docs/        EXPERIMENTS.md: experiment log
```

Not in the repo: reads, indexes, raw cluster logs, and the `third_party/` source trees (minimap2, uPIMulator). The patch files recreate the source trees.

## Reproducing

**Figures only** (from the committed `results/`, needs Python with numpy, pandas, matplotlib):

```bash
python model/pim_model.py results/buckets_8658073 results/split_scale_8650709 results/split_scale_8651574
python figures/plot_prelim.py results/profile_8646175 --hw-repeats results/repeat_8646559   # figs 1-5
python figures/plot_split_scale.py results/split_scale_8650709 results/split_scale_8651574  # figs 6-8
python figures/plot_pim_model.py && python figures/plot_pim_bw.py                           # figs 9-11, table
python figures/plot_upim.py results/seed_sim_8880266 results/seed_sim_888034{7,8,9} results/seed_sim_88803{50,51} \
    results/seed_sim_8881576 results/seed_sim_enc                                           # figs 12-14
python figures/plot_pim_roofline.py --cpu results/split_scale_8650709 --mlp results/mlp_chase_8882772 \
    results/seed_sim_8880266 results/seed_sim_888034{7,8,9} results/seed_sim_88803{50,51} results/seed_sim_8881576  # figs 15-18
```

**Experiments** (x86-64 Linux with Slurm; paths and partition are set in `slurm/config.sh`):

1. Recreate the instrumented minimap2 at `third_party/minimap2`: `git clone --branch v2.28 https://github.com/lh3/minimap2`, then `git apply profiling/minimap2-v2.28-prof.patch`.
2. Profiling:
   - `slurm/00_setup_login.sh` (tools, minimap2 builds, STREAM, GRCh38);
   - `01_prep_data` (indexes, simulated reads);
   - `04_get_real_reads.sh` (GIAB HG002 subsets);
   - `02`, `03`, `05` (profiling runs);
   - `06` (per-bucket counts for the model).
3. uPIMulator:
   - `10_upimulator_fetch.sh` (clones uPIMulator, applies `pim/upimulator-870d916.patch`, installs Go, and unpacks a community UPMEM compiler image with Apptainer);
   - `11_upimulator_smoke` (PrIM VA check);
   - `12_seed_export` (per-DPU inputs);
   - `13_seed_sim` (array of single-DPU simulations; `TASKLETS=`, `CASES=` and `UPIM_SEED_MODE=` (position encoding 0–4) override the defaults).
4. CPU random-access roofs: `14_mlp_chase` (builds and runs `profiling/mlp_chase.c`).

**Toolchain note.** The UPMEM SDK download site no longer serves the SDK, so uPIMulator's own Docker build fails. uPIMulator only needs the SDK's compiler (`dpu-upmem-dpurte-clang`). We use the one in the Docker Hub image `lanhin/upmem:1.1` (SDK 2023.1.0), unpacked as an Apptainer sandbox. The patch makes uPIMulator call it through `$DPU_CC` instead of Docker.

## Hardware parameters and sources

- **CPU baseline:** 2 × AMD EPYC 7313 (Zen 3, 32 cores); STREAM triad 26.9 GB/s (1 thread), 217 GB/s (32 threads).
- **UPMEM DPU parameters and per-rank host transfer rates** (6.68 GB/s CPU→DPU, 4.74 GB/s DPU→CPU): Gómez-Luna et al., *Benchmarking a New Paradigm: An Experimental Analysis of a Real Processing-in-Memory Architecture* (PrIM), arXiv 2105.03814.
- **Full-system (40-rank) host transfer bandwidth:** *UPMEM Unleashed: Software Secrets for Speed*, arXiv 2510.15927, Fig. 11.
- **Cycle-level DPU simulator:** Hyun et al., *Pathfinding Future PIM Architectures by Demystifying a Commercial PIM Technology* (uPIMulator), HPCA 2024, arXiv 2308.00846.
- **Real reads:** Genome in a Bottle HG002 (NIST HiSeq 2500, PacBio Sequel II HiFi, ONT ultra-long R9.4.1).

## Limitations

- **The PIM result is a model calibrated by simulation, not a hardware measurement.**
  - DPU kernel cycles come from uPIMulator on 36 DPUs with their full real workloads, fitted per read type and scaled to 2,560 DPUs.
  - Host-transfer time uses published bandwidth measurements. Those used large, equal-sized transfers, so they are likely optimistic for this workload.
- **Short-read lists over 1,000 positions are dropped.** The DPU kernel applies minimap2's main occurrence cutoff (`mid_occ`). minimap2 also rescues some longer lists depending on context within the read; a single DPU can't see that context. The full-system model uses minimap2's actual kept-hit counts.
- **SMX is not reimplemented here.** Its alignment speedup is taken as reported.
- **The toolchain is pinned to SDK 2023.x.** uPIMulator's runtime does not build with the SDK 2024.2 compiler, so no second-compiler cross-check was possible.
