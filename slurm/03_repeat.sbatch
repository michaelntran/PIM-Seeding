#!/bin/bash
#SBATCH --job-name=repeat
#SBATCH --partition=cbcb
#SBATCH --account=cbcb
#SBATCH --qos=highmem
#SBATCH --constraint=EPYC-7313
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
# Repeat 1-thread runs (timers + HW counters) N times per preset to quantify run-to-run variance.
set -uo pipefail
source $SLURM_SUBMIT_DIR/config.sh; activate_env
OUT=$RES/raw/repeat_$SLURM_JOB_ID; mkdir -p $OUT; cd $OUT
# PIN=numa (default): bind CPU+memory to NUMA node 0 so the index is local and AutoNUMA has nothing to migrate
PIN=""; [ "${PIN_MODE:-numa}" = numa ] && PIN="numactl --cpunodebind=0 --membind=0"
echo "pin: ${PIN:-none}" > pin.txt; cat /proc/sys/kernel/numa_balancing > numa_balancing.txt
grep -E "AnonHugePages|HugePages_Total" /proc/meminfo > meminfo_start.txt
reads_for() { case $1 in sr) echo "$DATA/sr_1.fq $DATA/sr_2.fq";; map-hifi) echo $DATA/hifi.fq;; map-ont) echo $DATA/ont.fq;; esac; }
for rep in 1 2 3; do
  for p in $PRESETS; do
    MM_PROF=1 MM_PROF_HW=1 MM_PROF_OUT=$OUT/stages.csv MM_PROF_TAG=$p,t1hw_r$rep \
      $PIN /usr/bin/time -v $MM_PROF_BIN -t 1 -c -x $p $DATA/GRCh38.$p.mmi $(reads_for $p) > /dev/null 2> r$rep.$p.err
  done
done
echo done
