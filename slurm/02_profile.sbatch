#!/bin/bash
#SBATCH --job-name=profile
#SBATCH --partition=cbcb
#SBATCH --account=cbcb
#SBATCH --qos=highmem
#SBATCH --constraint=EPYC-7313
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.log
# Per preset: (1) correctness check stock vs instrumented, (2) 1-thread stage timers,
# (3) 1-thread stage timers + HW counters, (4) all-core stage timers. Plus HW-counter check and STREAM.
set -uo pipefail
source $SLURM_SUBMIT_DIR/config.sh; activate_env
NT=$SLURM_CPUS_PER_TASK; OUT=$RES/raw/profile_$SLURM_JOB_ID; mkdir -p $OUT; cd $OUT
lscpu > lscpu.txt; hostname > host.txt
echo "node=$(hostname) threads=$NT"

# HW counter sanity check (validates DRAM-fill event on this CPU)
MM_PROF=1 MM_PROF_HW=1 MM_PROF_TAG=hwcheck MM_PROF_OUT=hwcheck.csv $PROJ/bin/hwcheck 27 2> hwcheck.txt

reads_for() { case $1 in sr) echo "$DATA/sr_1.fq $DATA/sr_2.fq";; map-hifi) echo $DATA/hifi.fq;; map-ont) echo $DATA/ont.fq;; esac; }
small_for() { case $1 in sr) head -n 40000 $DATA/sr_1.fq > s1.fq; head -n 40000 $DATA/sr_2.fq > s2.fq; echo "s1.fq s2.fq";;
                         *) seqkit head -n 300 $(reads_for $1) > s_$1.fq; echo s_$1.fq;; esac; }
PROF="MM_PROF=1 MM_PROF_OUT=$OUT/stages.csv"

for p in $PRESETS; do
  IDX=$DATA/GRCh38.$p.mmi; R=$(reads_for $p)
  echo "== $p  $(date)"
  # (1) correctness: instrumented output must equal stock output
  S=$(small_for $p)
  $MM_STOCK    -t 8 -c -x $p $IDX $S > stock.$p.paf 2>/dev/null
  MM_PROF=1 $MM_PROF_BIN -t 8 -c -x $p $IDX $S > prof.$p.paf 2>/dev/null
  if cmp -s stock.$p.paf prof.$p.paf; then echo "$p,paf_identical,yes" >> checks.csv; else echo "$p,paf_identical,NO" >> checks.csv; fi
  # (2) 1 thread, timers only
  env $PROF MM_PROF_TAG=$p,t1 /usr/bin/time -v $MM_PROF_BIN -t 1 -c -x $p $IDX $R > /dev/null 2> t1.$p.err
  # (3) 1 thread, timers + HW counters
  env $PROF MM_PROF_HW=1 MM_PROF_TAG=$p,t1hw $MM_PROF_BIN -t 1 -c -x $p $IDX $R > /dev/null 2> t1hw.$p.err
  # (4) all cores
  env $PROF MM_PROF_TAG=$p,t$NT /usr/bin/time -v $MM_PROF_BIN -t $NT -c -x $p $IDX $R > /dev/null 2> tN.$p.err
done
# STREAM bandwidth roofs: 1 thread and all threads
OMP_NUM_THREADS=1   $PROJ/bin/stream > stream_t1.txt
OMP_NUM_THREADS=$NT OMP_PROC_BIND=spread OMP_PLACES=cores $PROJ/bin/stream > stream_tN.txt
echo "done $(date); results in $OUT"
