# Experiment log: profiling minimap2 seeding for PIM offload

Status as of 2026-11-30. Raw outputs are in `results/<job>/`, figures in `figures/out/`.

## 1. Setup

### Hardware (UMIACS Nexus, `cbcb` partition)
| | |
|---|---|
| Nodes | `cbcb15` (E0–E6), `cbcb18` (E7–E9 real reads), `cbcb06` (E7–E9 simulated). All are the same model, reserved with `--constraint=EPYC-7313 --exclusive` |
| CPU | 2 × AMD EPYC 7313 (Zen 3, 16 cores each, SMT off → 32 hardware threads), ~3.6 GHz measured under load |
| Caches | 32 KiB L1D + 512 KiB L2 per core; 32 MiB L3 per 4-core CCD (256 MiB total) |
| Memory topology | 8 NUMA nodes (4 cores each); kernel AutoNUMA page migration on (`numa_balancing=1`) |
| Memory bandwidth (STREAM Triad, measured) | 26.9 GB/s with 1 thread; 217 GB/s with 32 threads |

### Software
- minimap2 **v2.28** (commit 8170693), built with `-O3 -g`. There are two binaries: stock and instrumented.
  The instrumentation is in `profiling/minimap2-v2.28-prof.patch`.
- The tools (samtools, wgsim, pbsim3, seqkit, numactl) come from a user-space micromamba environment.
  See `slurm/00_setup_login.sh`.

### Reference and indexes
- **Reference:** GRCh38 no-alt analysis set from NCBI (3.1 Gb, includes decoys/EBV).
- **Indexes:** one per preset, built with stock minimap2: `sr` (8.7 GB), `map-hifi` (5.8 GB), `map-ont` (7.3 GB).
  Each index is far larger than the 256 MiB L3, so random index accesses go to DRAM.

### Read sets
| Set | Preset | How produced | Size |
|---|---|---|---|
| Simulated short reads | `sr` | wgsim, 2×150 bp, 0.1% error, from chr1–22,X,Y | 200k pairs (60 Mb) |
| Simulated "HiFi-like" | `map-hifi` | pbsim3 errhmm (SEQUEL model), mean 15 kb, **99.9% accuracy** | 10,298 reads (154 Mb) |
| Simulated ONT | `map-ont` | pbsim3 errhmm (ONT model), mean 10 kb, 93% accuracy | 12,446 reads (124 Mb) |
| **Real Illumina** (new) | `sr` | GIAB HG002, NIST HiSeq 2500 2×148 bp, flowcell `H8VC6ADXX` lane 1 (pairs 1.0M–1.2M) | 200k pairs (59 Mb), mean Q33.7 |
| **Real PacBio HiFi** (new) | `map-hifi` | GIAB HG002, Sequel II CCS 15–20 kb chemistry 2, cell `m64011_190830_220126` (first 150 Mb) | 8,109 reads, N50 18.6 kb, mean Q31.4 |
| **Real ONT** (new) | `map-ont` | GIAB HG002, ultra-long R9.4.1 / Guppy 3.4.5 (reads ≥1 kb, first 150 Mb) | 24,386 reads, N50 9.3 kb, mean Q8.4 |

`slurm/04_get_real_reads.sh` builds the real sets. It streams only the start of each GIAB file instead of downloading the whole thing.

### Instrumentation (what is measured)
- **Stage timers** sit at stage boundaries in `map.c`. Times are summed CPU time across worker threads.

  | Stage | What it covers |
  |---|---|
  | `sketch` | `mm_sketch`, minimizer computation |
  | `seed_lookup` | `mm_collect_matches`: hash probe per minimizer; returns pointers into the index position array |
  | `seed_anchor_sort` | turns hits into anchors (reads every position) and sorts them |
  | `chain` | all `mg_lchain_dp` / `mg_lchain_rmq` calls |
  | `align` | `mm_align_skeleton` (ksw2, enabled with `-c`) |
  | `other` | fragment total minus the above |

- **New sub-timers** split `seed_anchor_sort` into:
  - `anchor_gather`: the loop that reads each position;
  - `anchor_radix_sort`: the sort;
  - `anchor_heap_merge`: used by `sr`, whose fused gather-and-heap-merge cannot be split.
- **Hardware counters** come from in-process `perf_event_open`, user mode only, because the `perf` tool isn't installed. Events:
  - cycles
  - instructions
  - L1D read misses
  - cache misses
  - raw `0x4844`: Zen 3 *LsAnyFillsFromSys* (MemIo local + remote), i.e. L1D fills that came from DRAM
- **Counter validation** (`profiling/hwcheck.c`): a 1 GiB random pointer chase reads ≈0.97 DRAM fills per load at ≈92 ns per load, which confirms the event counts DRAM accesses.
  - Caveat: lines brought in by the L2 hardware prefetcher are not counted. Streaming stages are therefore undercounted, and their roofline intensity is an upper bound.
  - Random lookups are counted correctly.
- **Correctness check:** the instrumented binary's PAF output is byte-identical to stock minimap2 for all three presets.

## 2. Experiments run

| ID | Job | What | Conditions |
|---|---|---|---|
| E0 | 8646175 | Hardware-counter validation (pointer chase vs sequential) | 1 thread |
| E1 | 8646175 | PAF identity check, stock vs instrumented | small subsets, 8 threads |
| E2 | 8646175 | Stage-time breakdown, all presets | 1 thread and 32 threads, not pinned |
| E3 | 8646175 | Per-stage IPC, L1D MPKI, DRAM fills/kilo-instr | 1 thread |
| E4 | 8646175 | STREAM bandwidth roofs | 1 thread and 32 threads |
| E5 | 8646447 | 3 repeats of E3 | not pinned: **bimodal**, see below |
| E6 | 8646559 | 3 repeats of E3 | pinned with `numactl --cpunodebind=0 --membind=0` |
| E7 | 8650709 (real), 8651574 (sim) | Anchor gather vs sort split, simulated + real reads, 3 repeats | 1 thread, pinned |
| E8 | 8650709 (real), 8651574 (sim) | Thread sweep, 1/2/4/8/16/32 threads, with HW counters | memory interleaved over all 8 NUMA nodes |
| E10 | 8658073 | Per-bucket lookup/hit counts for the PIM model (separate counting build, timing not used) | 16 threads, sim + real |
| E11 | 8880266 | uPIMulator: SEED kernel on the busiest + typical DPU per preset, full real-read workload | 1 DPU, 16 tasklets, real |
| E12 | 8880347–51 | uPIMulator tasklet sweep (1, 4, 8, 11, 24) on the busiest DPU per preset | 1 DPU, real |
| E13 | 8881576 | uPIMulator on 30 held-out random DPUs (fit validation) | 1 DPU, 16 tasklets, real |
| E14 | 8881438 | SDK 2024.2.0 compiler cross-check (fails to build uPIMulator's runtime) | — |
| E15 | 8881882–85 | Four DPU-side position encodings on the six original DPUs | 1 DPU, 16 tasklets, real |
| E16 | 8882772 | CPU random-access roofs: `profiling/mlp_chase.c`, 1–32 threads × 1–32 independent pointer chains over 4 GiB | 1 thread pinned to node 0; 1–32 threads interleaved |
| E9 | 8651574 | PAF identity on the full simulated read sets with the new timers: **identical** for all presets | 32 threads |

The simulated-read part of job 8650709 failed because of a path bug in the job script (`datasr_1.fq`). Its identity check compared two empty outputs, so that file is renamed `checks_INVALID_sim_paths_broken.csv`. The simulated runs were redone in 8651574, and the check now rejects empty output.

## 3. What we learned so far (simulated reads)

**Where the time goes.** Medians of 3 pinned 1-thread runs, in seconds:

| Preset | Lookup | Anchor build | Chain | Align | Total | Seeding share | Align share |
|---|---|---|---|---|---|---|---|
| sr | 1.14 | 5.32 | 12.19 | 4.11 | 28.13 | 23% | 15% |
| HiFi-like | 1.69 | 2.30 | 5.69 | 25.07 | 37.27 | 11% | 67% |
| ONT | 2.66 | 26.03 | 27.01 | 17.34 | 76.42 | 38% | 23% |

At 32 threads the seeding share is 15% (HiFi), 28% (sr) and 42% (ONT).

**Seed lookup is latency-bound, not bandwidth-bound.**
- It runs at **0.26–0.35 IPC**; every other stage runs at 1.3–5.
- It takes **27–29 DRAM fills per 1,000 instructions**; every other stage takes under 1.5.
- Its achieved bandwidth is only **2.0–2.7 GB/s**, about 10% of single-thread STREAM.
- So the core is stalled on dependent random DRAM accesses. More bandwidth would not help.
- That matches the PIM model: many independent memory banks, each with nearby compute and many threads to hide latency.

**The hash lookup is only part of the random access.** minimap2's lookup returns a *pointer*. The random reads of genome positions happen afterwards, in anchor build: 230M anchors from 8.4M minimizers for 200k short-read pairs. A PIM design must therefore return anchors, not pointers. E7 measures how much of anchor build is gathering and how much is sorting.

**Amdahl's law with SMX** (simulated reads; fig4's solid curves assume the whole anchor stage, sort included, moves to PIM, and its dashed curves assume lookup only; the in-between lookup + gather case is in section 4). We assume SMX's 274× alignment speedup (SMX §9.3).

| Preset | SMX only | Seeding share after SMX | SMX + 10× PIM seeding | Limit (seeding free) |
|---|---|---|---|---|
| HiFi-like | 2.82× | 41% | 4.47× | 4.78× |
| ONT | 1.27× | 53% | 2.42× | 2.70× |
| sr | 1.18× | 32% | 1.66× | 1.74× |

Our 2.82× for SMX only on HiFi is consistent with SMX's own 3.3–4.1×. They measured a 70–76% alignment share; ours is 65–67%.

**NUMA placement matters as much as anything else.**
- Unpinned 1-thread runs were bimodal: HiFi lookup took 17 s in two runs and 3.9 s in the third.
- Instructions and user cycles were identical across those runs. The difference was kernel time from AutoNUMA migrating the 5.7 GB index between memory nodes.
- Pinning made runs repeat to within 1%. Pinned lookup was about 2× faster than the best unpinned run, because remote-node DRAM latency is higher.
- This is a direct demonstration that seeding is sensitive to memory latency and data placement.

## 4. Results of E7–E9 (figures 6–8)

**E8: thread scaling (fig7). Seeding is latency-bound at every thread count.**
- One seed lookup costs **190–320 ns of thread time** whether 1 or 32 threads run, for both simulated and real reads. That is about 2–3 dependent DRAM accesses per minimizer.
- DRAM bandwidth during lookup grows in proportion to the number of threads, from 1.1–1.5 GB/s at 1 thread to **38–49 GB/s at 32 threads**. That is only about 20% of the 217 GB/s STREAM limit, so the bottleneck is how many misses can be in flight, not bandwidth.
- Anchor gather shows the same pattern at 17–31 ns per anchor, reaching 22–31 GB/s at 32 threads for HiFi and ONT.

**E7: anchor build split (fig6). Most of the anchor stage is sorting, which is not memory-bound.**

Times are % of mapping time at 1 thread, median of 3. DRAM fills are per kilo-instruction.

| | Lookup | Gather | Radix sort | DRAM fills (lookup / gather / sort) | IPC (lookup / gather / sort) |
|---|---|---|---|---|---|
| HiFi sim | 4.5% | 2.0% | 4.3% | 26 / 7.8 / 0.00 | 0.33 / 0.83 / 1.71 |
| HiFi real | 2.0% | 1.1% | 2.6% | 25 / 7.5 / 0.01 | 0.35 / 0.88 / 1.68 |
| ONT sim | 3.2% | 7.8% | 26.6% | 28 / 3.1 / 0.00 | 0.43 / 1.23 / 1.57 |
| ONT real | 3.6% | 6.2% | 19.8% | 37 / 3.5 / 0.01 | 0.32 / 1.15 / 1.63 |
| sr sim / real | 4.0 / 2.6% | 18.7 / 17.2% (gather + heap merge fused) | — | 25–27 / 0.4 | 0.37 / 1.9–2.0 |

- **Only the lookup is strongly DRAM-bound.** Gather is moderately DRAM-bound. The radix sort, and sr's fused gather-and-merge, are compute- or cache-bound.
- **The PIM-friendly share of runtime is smaller than fig4 assumed.** fig4 assumed the whole anchor stage would move to PIM. The parts that are clearly DRAM-bound (lookup + gather) are **3–6% (HiFi), 10–11% (ONT) and 3–4% (sr)** of 1-thread runtime.
- **Design implication.** With a hash-bucket partition, each DPU's anchors are scattered across the genome, so the host must still do a global sort. With a **reference-position partition**, each DPU owns a contiguous genome range, so it could return anchors already sorted, and the host would only concatenate them. That would bring the sort, up to 20–27% for ONT, into the PIM-offloadable share. This trade-off (load balance and replicated minimizers vs. removing the host sort) is a key design question for the final project.

**E7: simulated vs real reads (fig8, `figures/out/sim_vs_real_amdahl.csv`).**

| Preset | Set | Align share | SMX only | SMX + 10× PIM (lookup + whole anchor stage) | SMX + 10× PIM (lookup + gather only) |
|---|---|---|---|---|---|
| sr | sim / real | 15% / 24% | 1.17× / 1.32× | 1.54× / 1.73× | 1.22× / 1.36× |
| HiFi | sim / real | 67% / 69% | 3.01× / 3.16× | 4.26× / 3.77× | 3.66× / 3.47× |
| ONT | sim / real | 23% / 44% | 1.29× / 1.78× | 2.29× / 3.37× | 1.48× / 2.11× |

- **Real reads shift time toward alignment.** Real ONT (R9.4.1, Q8) spends 44% in alignment vs 23% simulated, and real HiFi spends more in chaining.
- **The SMX-alone HiFi projection on real reads (3.16×) nearly matches SMX's reported 3.3–4.1×.**
- **The pipeline is unchanged on real reads.** Seeding's microarchitectural behavior (IPC, DRAM fills) is the same on real and simulated reads.

## 4b. Preliminary PIM result: analytical model (E10, job 8658073)

There is no PIM kernel yet. Instead, `model/pim_model.py` combines measured workload numbers with UPMEM hardware figures published in PrIM (Gómez-Luna et al., arXiv 2105.03814v6).

**What is measured.** A separate counting build of minimap2 (`-DMM_BUCKET_STATS`, `slurm/06_bucket_stats.sbatch`) records, for each of the 16,384 index buckets: lookups, kept seeds, kept positions, and how many 2 KB reads the gather needs. CPU times come from the 32-thread runs in E8.

**Modeled design.**
- Buckets go to 2,560 DPUs round-robin; packing buckets by load is shown as a best case.
- The host sends 8 B per minimizer.
- Each DPU probes its hash table in its own memory, gathers the positions, and returns 8 B per position plus a 4 B count per lookup.
- The host keeps the sort and heap merge.

**Hardware figures, from PrIM.**
- 350 MHz DPUs, at about 1 instruction per cycle once ≥11 tasklets are running.
- DPU memory access cost α + 0.5 cycles/B. α is calibrated to PrIM's random-access rate (optimistic) or set to 77 cycles (pessimistic).
- 40–120 instructions per lookup.
- Host↔DPU transfers: 6.68 GB/s (CPU→DPU) and 4.74 GB/s (DPU→CPU) per 64-DPU rank, measured by PrIM. Ranks are either **serialized**, as PrIM observed, or **all 40 in parallel** (idealized).

**Results** (figures 9 and 10; full table in `figures/out/pim_model.csv`). Seeding speedup is for the offloaded lookup + gather versus 32 CPU threads.

| | Transfers serialized across ranks | Transfers parallel across ranks | SMX only | SMX + PIM (parallel) |
|---|---|---|---|---|
| HiFi (sim / real) | 1.1 / 1.0× | 8.6–18 / 7.7–14× | 2.83 / 3.03× | 3.72 / 3.49× |
| ONT (sim / real) | 0.44 / 0.51× | 8.2–11 / 10–12× | 1.27 / 1.73× | 1.55 / 2.23× |
| sr (sim / real) | 0.16 / 0.11× | 2.8–3.0 / 1.5–1.6× | 1.16 / 1.30× | 1.22 / 1.32× |

**Takeaways.**
- **DPU compute is not the bottleneck.** The slowest DPU takes 4–35 ms, versus 65–570 ms of 32-thread CPU time for the same work.
- **Returning positions to the CPU dominates.** The DPU→CPU transfer of positions, 8 B each (230M of them for 200k short-read pairs), sets the result. With PrIM's measured serialized rank transfers, PIM seeding is *slower* than the CPU for ONT and short reads. With parallel rank transfers it is 8–18× faster for long reads.
- **Load imbalance is moderate, from hot buckets.** The slowest DPU carries 1.9–7.3× the average load; for real short reads it is 7.3×. The bucket is the smallest unit of assignment, so packing buckets by load helps only partly.
- **Design implications for the final project:**
  - shrink what comes back: compressed or delta-coded positions, or filtering and chaining on the DPU so only promising anchors return;
  - transfer to ranks in parallel;
  - split hot buckets (a larger `-b`, or replicating hot buckets).
- **Caveats.**
  - This is a model, not a simulation: DPU instruction counts are estimated.
  - It assumes no overlap between CPU work and PIM transfers.
  - The 32-thread CPU time is summed thread time ÷ 32.
  - The uPIMulator kernel (section 5) is meant to validate this model.

## 4c. Cycle-level simulation of the PIM kernel (E11–E15, uPIMulator)

**Toolchain.** uPIMulator (VIA-Research, commit 870d916, Go version) simulates one UPMEM DPU cycle by cycle and checks every output byte against a reference.
- Its own Docker setup no longer works: it downloads the UPMEM SDK from `sdk-releases.upmem.com`, which no longer serves it, and its prebuilt images were never published.
- uPIMulator only needs the SDK's compiler (`dpu-upmem-dpurte-clang -S`). We take it from the Docker Hub image `lanhin/upmem:1.1` (SDK 2023.1.0; uPIMulator targets 2023.2.0), unpacked with Apptainer.
- Our changes are in `pim/upimulator-870d916.patch` (no Docker, plus the SEED benchmark).
- PrIM's VA benchmark passes on this toolchain.

**Kernel (`benchmark/SEED`).** One DPU holds its share of the bucket-partitioned GRCh38 index (bucket mod 2,560, as in the model).
- The index is an open-addressing hash table with Fibonacci hashing. Plain bit slicing gave over 3,000 probes per ONT lookup, because minimizer hashes are skewed toward small values.
- 16 tasklets each DMA blocks of query minimizers, probe the table (one 16 B DMA per probe), and drop lists longer than `mid_occ`. They then DMA each position list straight into a 1 KB WRAM buffer, which is streamed back to MRAM.
- `pim/export_dpu.c` builds each DPU's input from the real `.mmi` and real HG002 reads, sketched exactly as minimap2 does. Per-DPU lookup counts match the counting build exactly for HiFi and ONT.

**E11 (job 8880266): busiest and typical DPU per read type, 16 tasklets.** All six runs pass uPIMulator's byte-exact output check.

| DPU | Lookups | Positions | Simulated kernel | Model range (opt–pess) | IPC |
|---|---|---|---|---|---|
| HiFi busiest (2326) | 24,778 | 21,252 | 11.8 ms | 6.7–17.9 ms | 0.60 |
| HiFi typical (66) | 5,835 | 19,735 | 3.0 ms | 2.0–4.8 ms | 0.60 |
| ONT busiest (2442) | 31,011 | 223,626 | 16.0 ms | 13.6–28.5 ms | 0.55 |
| ONT typical (323) | 11,402 | 212,011 | 10.6 ms | 8.5–14.5 ms | 0.39 |
| sr busiest (680) | 4,963 | 435,155 | 15.0 ms | (not comparable) | 0.12 |
| sr typical (1229) | 3,088 | 46,247 | 2.3 ms | (not comparable) | 0.45 |

- **The model's range held** for all four HiFi and ONT DPUs (fig 12).
- **About 100–130 instructions per lookup**, close to the pessimistic guess of 120.
- **IPC is 0.4–0.6, not the ~1 the model assumed.** HiFi DPUs are compute-bound; ONT and short-read DPUs spend 20–88% of cycles waiting on MRAM DMA.
- **Fit:** cycles ≈ 129.8 × lookups + 9.99 × positions (all six within ±17%). E13 tests it on 30 held-out DPUs. The model now uses per-read-type fits over all 12 simulated DPUs of each type (`sim` case in `model/pim_model.py`), applied to every DPU's real per-bucket counts.
- **Short-read caveat.** The kernel drops lists longer than `mid_occ` (1,000). minimap2 also rescues some lists of up to 4,095 positions, depending on their context within the read, which a single DPU cannot see. So the busiest short-read DPU returns 435K positions where minimap2 kept 1.26M. The full-system model uses minimap2's real counts, which is conservative.

**Full system** (2,560 DPUs; figs 9–11 use the `sim` case with per-read-type fits from E13). A third transfer case, **measured**, uses 11.5 GB/s DPU→CPU and 24 GB/s CPU→DPU, from UPMEM Unleashed's (arXiv 2510.15927, Fig. 11) 40-rank measurements.

| Real reads | Kernel (slowest DPU) | Seeding speedup at 1 rank / measured / ideal ×40 | SMX only | SMX + PIM, measured | SMX + PIM, ideal |
|---|---|---|---|---|---|
| HiFi | 11.8 ms | 1.06 / **2.41** / 10.7× | 3.03× | **3.33×** | 3.52× |
| ONT | 25.5 ms | 0.51 / **1.22** / 10.8× | 1.73× | **1.81×** | 2.23× |
| sr | 40.8 ms | 0.11 / **0.24** / 1.30× | 1.30× | **1.09×** | 1.32× |

The conclusion from section 4b stands with a simulated kernel: DPU compute is 12–41 ms against 74–568 ms of CPU time, and the DPU→CPU transfer of positions decides the outcome. (An earlier version of fig 11 assumed 2 B delta-coded positions, free on the DPU, giving 5.2× for HiFi and 3.8× for ONT. E15 shows both assumptions are wrong.)

**E12: tasklet sweep** (jobs 8880347–51; 1, 4, 8, 11, 16, 24 tasklets on the busiest DPU per read type; fig 13). All runs pass the output check, including 24 tasklets, so WRAM fits.

| Busiest DPU | 1 tasklet | 4 | 8 | 11 | 16 | 24 | Gain 1→16 |
|---|---|---|---|---|---|---|---|
| HiFi (2326) | 81.3 ms | 21.0 | 12.4 | 11.9 | 11.8 | 11.7 | 6.9× |
| ONT (2442) | 108.1 ms | 30.1 | 18.9 | 17.2 | 16.0 | 15.2 | 6.7× |
| sr (680) | 34.9 ms | 16.4 | 15.1 | 15.1 | 15.0 | 15.0 | 2.3× |

- **Tasklets hide DMA latency, as on real UPMEM.** HiFi saturates at about 11 tasklets, PrIM's pipeline-depth figure, at an IPC of about 0.6.
- **ONT keeps gaining slightly up to 24 tasklets**, because it has more DMA waits per lookup.
- **sr plateaus by 4 tasklets.** Its busiest DPU spends its time copying 435K positions (about 7 MB in and out of MRAM), so it is limited by the DPU's MRAM bandwidth rather than latency. More threads cannot help; only returning fewer positions would.
- **16 tasklets, as used for the model, is within 5% of the best for all three.**

**E13: kernel-fit validation on held-out DPUs** (job 8881576; 10 random DPUs per read type, seed 818, full real workloads, raw mode, 16 tasklets; fig 14a). All 30 pass the output check.
- The six-DPU fit predicts the 30 held-out DPUs with **5.9% mean error** (max 19.5%, bias −2.6%). ONT is 1.7% mean error, sr 4.2%, HiFi 11.8% (underpredicted).
- The HiFi typical DPUs probe more (1.7–2.3 probes per lookup against 1.2 in the fit set), so one global per-lookup cost does not fit them.
- **Per-read-type fits over all 12 DPUs of each type** have 1.3–2.9% mean error:

  | | Cycles per lookup | Cycles per position |
  |---|---|---|
  | HiFi | 159.7 | 8.2 |
  | ONT | 100.1 | 11.4 |
  | sr | 96.2 | 10.9 |

  These are what the model uses.
- A mode-0 control rerun of HiFi DPU 2326 reproduced the instruction count exactly (2,490,253). Cycles differed by 0.1%, which is uPIMulator's run-to-run variation.

**E14: second compiler (cross-check), not possible.** The SDK 2024.2.0 compiler (Docker image `mcianciara/upmem:rocky9.2`) cannot build uPIMulator's bundled 2023-era runtime (`use of undeclared identifier 'NR_THREADS'` and similar). The toolchain is effectively pinned to a 2023.x compiler, which matches the 2023.2.0 that uPIMulator was validated with.

**E15: compressing positions on the DPU** (jobs 8881882–85; four encodings on the six original DPUs; `model/position_bytes.py` over all 36 exported DPUs; figs 10, 11, 14b). All 24 runs pass the byte-exact output check.
- **Measured size.** Lists are sorted, but a minimizer's few occurrences are spread across the 3.1 Gb genome. The median gap between consecutive positions is 30–110 M for HiFi and ONT, and only 2–8% of gaps fit in 16 bits. The information-theoretic floor for about 20 positions over 3.1 Gb is about 3.7 B each. So **2 B per position is not achievable**.

  | Bytes per position (hits-weighted, 12 DPUs per read type) | Raw | Packed (40 bits) | Split-packed | Delta + LEB128 varint |
  |---|---|---|---|---|
  | HiFi | 8 | 5 | 5.56 | 4.41 |
  | ONT | 8 | 5 | 5.06 | 4.19 |
  | sr | 8 | 5 | 5.07 | 3.15 |

- **Encoders simulated** (compile-time `SEED_MODE`; mode 0 compiles to the original kernel):
  - mode 1: packed, byte stores;
  - mode 2: delta + varint in 64-bit arithmetic;
  - mode 3: split packing: u32 low words, then high bytes, padded to 4 B per list;
  - mode 4: delta + varint with a 32-bit fast path.
- **Extra DPU cycles per returned position** (raw costs 8–11):

  | | Mode 1 | Mode 2 | Mode 3 | Mode 4 |
  |---|---|---|---|---|
  | HiFi | +78 | +163 | +61 | +142 |
  | ONT | +42 | +125 | +33 | +95 |
  | sr | +32 | +74 | +23 | +55 |

  HiFi looks worst per position because the per-lookup header is written byte by byte and HiFi returns few positions per lookup.
- **Full system at the measured 11.5 GB/s** (real reads; seeding speedup):

  | | Raw | Split-packed | Fast varint |
  |---|---|---|---|
  | HiFi | **2.41×** | 1.79× | 1.20× |
  | ONT | 1.22× | **1.52×** | 1.27× |
  | sr | 0.24× | 0.25× | 0.21× |

- **Takeaway.** Encoding moves the bottleneck from the bus back onto the DPU: the slowest DPU's kernel grows from 12–41 ms to 50–240 ms.
  - Only ONT, with many positions per lookup, gains: split packing takes end-to-end SMX + PIM from 1.81× to 1.89×.
  - With ideal ×40 transfers, compression makes every read type slower.
  - These encoders are straightforward; a hand-tuned one might be 2–4× cheaper, which would still leave varint marginal.
- **uPIMulator quirk.** Padding the output with a byte loop or a variable 64-bit shift mask gave wrong bytes: always 8 pad bytes, and a mask that had no effect. Fixed-offset stores plus `(of + 7) & ~7` work. We patched the simulator's output check to report the first differing byte (`UPIM_DUMP_DIR`) to find this.

Regenerate:
```
.venv/bin/python model/pim_model.py results/buckets_8658073 results/split_scale_8650709 results/split_scale_8651574
.venv/bin/python figures/plot_pim_model.py && .venv/bin/python figures/plot_pim_bw.py
.venv/bin/python figures/plot_upim.py results/seed_sim_8880266 results/seed_sim_888034{7,8,9} results/seed_sim_88803{50,51} results/seed_sim_8881576 results/seed_sim_enc
.venv/bin/python figures/plot_pim_roofline.py --cpu results/split_scale_8650709 --mlp results/mlp_chase_8882772 results/seed_sim_8880266 results/seed_sim_888034{7,8,9} results/seed_sim_88803{50,51} results/seed_sim_8881576
```

**Rooflines (figs 15–18), to compare with fig 3.** `figures/plot_pim_roofline.py`; numbers in `figures/out/pim_roofline.csv` (figs 15–16) and `figures/out/work_roofline.csv` (fig 17). Figs 16–17 use the **real HG002 reads** and the same work on both machines: seed lookup + position gather. For sr, the CPU's gather is fused with the heap merge and stays on the host, so its CPU point is the lookup only (as in the model).

- **CPU random-access roofs (E16).** `mlp_chase` walks K independent pointer chains per thread through a 4 GiB array; 64 B per access.

  | | 1 chain (pure latency) | Best |
  |---|---|---|
  | 1 thread, pinned to node 0 | 0.65 GB/s (98 ns per access) | 12.6 GB/s (32 chains) |
  | 32 threads, interleaved | 9.4 GB/s (217 ns average, mostly remote) | **48 GB/s** (8 chains; more chains lose) |

  Random-access throughput tops out at 48 GB/s, about 22% of STREAM's 217 GB/s.
- **Fig 15, one DPU.** Roofs: the pipeline (1 instr/cycle × 350 MHz) and MRAM bandwidth (628 MB/s, PrIM). Points: the 36 simulated DPUs at 16 tasklets, using uPIMulator's instruction and MRAM byte counters, plus the 1→24 tasklet sweep.
  - ONT and sr DPUs run **close to the MRAM bandwidth roof** (median 64%; 0.09–0.6 instructions per MRAM byte). The tasklets hide latency (fig 13), so a DPU is bandwidth-bound.
  - HiFi DPUs (about 1–2 instructions per byte) sit at about 60% of the pipeline roof (IPC about 0.6).
- **Fig 16, CPU and PIM instruction rooflines side by side.** Separate panels because x86 and DPU instructions are different units.
  - **(a) CPU.** At 1 thread (pinned, E7), lookup + gather moves 1.6–2.4 GB/s: 2.5–3.6 misses in flight on average (vs the 0.65 GB/s dependent-chain roof), 13–19% of what one core can sustain with enough independent chains.
  - At 32 threads (E8) it moves **34–42 GB/s: 70–87% of the measured 48 GB/s random-access roof**, though only 15–19% of STREAM. So the multicore CPU is close to its practical limit for random access. "20% of STREAM" overstated its headroom: more threads or software prefetching could gain at most about 1.15–1.4×.
  - **(b) PIM.** The 2,560-DPU kernel alone (slowest DPU) reaches 26–147 DPU-GIPS, 10–28% of the aggregate roof; the gap is load imbalance across DPUs. Including transfers, every read type sits on the **11.5 GB/s host-link roof** (10.1–11.1 GB/s achieved).
- **Fig 18, one CPU core vs one DPU** (real reads; numbers in `figures/out/core_vs_dpu_roofline.csv`). This is the per-unit view, so it pairs one pinned thread with one DPU; whole-system comparisons use 32 threads (figs 16–17).
  - **One core:** seed lookup sits left of the ridge point (0.42–0.63 instructions per DRAM byte), in the memory-bound region, at **8–10% of the 26.9 GB/s DRAM roof** (2.0–2.7 GB/s). It is above the one-dependent-chain line (0.65 GB/s) but far below what one core sustains with 32 independent chains (12.6 GB/s): about 3 misses in flight, so it is latency-bound.
  - **One DPU (16 tasklets):** sr and ONT run at a median **64% of the MRAM roof**, and HiFi at **59% of the pipeline roof** (55–76% across all 36 DPUs). The tasklet sweep shows how: with 1 tasklet a DPU is also far below its roof, and 11–24 tasklets bring it to the limit.
  - The point for the report: each DPU uses its memory 6–8× closer to its roof than a CPU core uses DRAM. Whole-system speed is a separate question (figs 16–17): 32 CPU cores together reach 70–87% of the CPU's random-access roof, and the PIM system is capped by the DPU→CPU link.
- **Fig 17, work roofline: CPU and PIM on one axis, one panel per read type.** y = seed positions delivered per second; x = positions per byte moved at each level. Bandwidth roofs convert exactly (bytes/s × positions/byte). Compute roofs are peak instruction rate ÷ measured instructions per position, so they describe this code rather than the hardware.

  | | Positions | x86 / DPU instr per position | CPU, 32 thr | PIM kernel only | PIM incl. transfers | Speedup |
  |---|---|---|---|---|---|---|
  | sr | 374 M | 4.3 / 2.9 | 5.0 G/s | 9.2 G/s | 1.2 G/s | 0.24× |
  | HiFi | 67 M | 90 / 26 | 0.41 G/s | 5.7 G/s | 0.98 G/s | **2.41×** |
  | ONT | 606 M | 58 / 5.8 | 1.07 G/s | 23.8 G/s | 1.30 G/s | 1.22× |

  - The speedups match the model's headline numbers.
  - **The CPU sits just under its random-access roof, and PIM sits just under its host-link roof (88–97%).** Both lines are diagonals of the same kind, and the host link's (11.5 GB/s) is lower than the CPU's (48 GB/s). PIM wins only when it moves fewer bytes per position across its limiting link than the CPU moves through DRAM: HiFi (0.094 vs 0.011 positions per byte). Short reads lose because the CPU already reaches about 0.12 positions per DRAM byte, the same as PIM's host link, and has the higher roof.

## 5. What is still needed (12/1–12/18)
1. ~~**PIM toolchain.**~~ Done (section 4c).
2. **Decide how to partition the index** between hash buckets and reference position (see E7). Prototype both and measure load balance, replication, and host sort time.
3. **Seed-hit statistics** for the transfer model: hits per minimizer after `mid_occ`, bytes per read in each direction, and how many index buckets each read touches.
4. **PIM seeding kernel:**
   - partition the 2^14 index buckets across DPUs (~3 MB per DPU for 2,560 DPUs);
   - the host sketches and routes minimizers; DPU tasklets probe MRAM and gather positions;
   - return `mm128_t` anchors;
   - check that anchors match the CPU's exactly, read by read.
5. **Simulation and scaling model:**
   - SDK simulator for correctness; uPIMulator for cycle-level timing of an average-load DPU and the most-loaded DPU;
   - analytic scaling to 2,560 DPUs, including host↔DPU transfer time and load imbalance.
6. **Final figures:**
   - PIM seeding speedup vs number of DPUs;
   - PIM time breakdown (transfer-in, kernel, transfer-out);
   - end-to-end bars: baseline, PIM, SMX, and PIM + SMX;
   - bytes moved over the CPU memory bus;
   - area and energy estimates from published UPMEM numbers.
7. **Optional strengthening:**
   - R10.4.1 ONT reads (GIAB 2023.05, ~Q20), since the current real ONT set is older R9.4.1 at ~Q8;
   - a second CPU (EPYC 7502, Zen 2), to show the bottleneck is not specific to one machine.
