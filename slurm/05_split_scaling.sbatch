#!/bin/bash
#SBATCH --job-name=split_scale
#SBATCH --partition=cbcb
#SBATCH --account=cbcb
#SBATCH --qos=highmem
#SBATCH --constraint=EPYC-7313
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log
# (1) anchor build split into gather vs sort, 1 thread, NUMA-pinned, 3 reps, simulated + real HG002 reads
# (2) thread sweep 1..32 with HW counters (memory interleaved across all NUMA nodes)
set -uo pipefail
source $SLURM_SUBMIT_DIR/config.sh; activate_env
OUT=$RES/raw/split_scale_$SLURM_JOB_ID; mkdir -p $OUT; cd $OUT
cat /proc/sys/kernel/numa_balancing > numa_balancing.txt; lscpu > lscpu.txt
SETS="sim"; [ -s $DATA/real/real_ont.fq ] && SETS="sim real"; SETS=${ONLY_SETS:-$SETS}
reads_for() { # set preset
  local d=$DATA/; [ $1 = real ] && d=$DATA/real/real_
  case $2 in sr) echo "${d}sr_1.fq ${d}sr_2.fq";; map-hifi) echo ${d}hifi.fq;; map-ont) echo ${d}ont.fq;; esac; }
run() { # tag threads numactl-args set preset errfile
  MM_PROF=1 MM_PROF_HW=1 MM_PROF_OUT=$OUT/stages.csv MM_PROF_TAG=$5,$1 \
    numactl $3 /usr/bin/time -v $MM_PROF_BIN -t $2 -c -x $5 $DATA/GRCh38.$5.mmi $(reads_for $4 $5) 2> $6 | md5sum | cut -c1-32; }
# 0. output identity vs stock (new timers must not change results)
for p in $PRESETS; do
  a=$($MM_STOCK -t 32 -c -x $p $DATA/GRCh38.$p.mmi $(reads_for sim $p) 2>/dev/null | md5sum | cut -c1-32)
  b=$(run check 32 --interleave=all sim $p check.$p.err)
  e=$(echo -n | md5sum | cut -c1-32)  # md5 of empty output: a failed run must not count as identical
  echo "$p,paf_identical,$([ $a = $b ] && [ $a != $e ] && echo yes || echo NO)" >> checks.csv
done
# 1. gather/sort split, 1 thread, pinned to NUMA node 0
for s in $SETS; do for rep in 1 2 3; do for p in $PRESETS; do
  run ${s}_t1_r$rep 1 "--cpunodebind=0 --membind=0" $s $p split.$s.$p.r$rep.err > /dev/null
done; done; done
# 2. thread sweep
for s in $SETS; do for p in $PRESETS; do for T in 1 2 4 8 16 32; do
  run ${s}_scale_t$T $T --interleave=all $s $p scale.$s.$p.t$T.err > /dev/null
done; done; done
echo done
