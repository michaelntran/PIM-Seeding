#!/bin/bash
#SBATCH --job-name=mlp_chase
#SBATCH --partition=cbcb
#SBATCH --account=cbcb
#SBATCH --qos=highmem
#SBATCH --constraint=EPYC-7313
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.log
# CPU random-access (latency) roof: T threads x K independent pointer chains over a 4 GiB array (>> 2 x 128 MB L3).
#  pinned_t1.csv     1 thread, NUMA node 0 (matches the pinned 1-thread runs of figs 3 / 16)
#  interleave.csv    1..32 threads, memory interleaved over all 8 NUMA nodes (matches the E8 32-thread runs)
set -uo pipefail
source $SLURM_SUBMIT_DIR/config.sh; activate_env
OUT=$RES/raw/mlp_chase_$SLURM_JOB_ID; mkdir -p $OUT; cd $OUT
gcc -O2 -pthread $SRC/profiling/mlp_chase.c -o mlp_chase || exit 1
lscpu > lscpu.txt; cat /proc/sys/kernel/numa_balancing > numa_balancing.txt
cat /sys/kernel/mm/transparent_hugepage/enabled > thp.txt 2>/dev/null
CH=1,2,4,8,16,32
numactl --cpunodebind=0 --membind=0 ./mlp_chase 29 1 $CH > pinned_t1.csv
numactl --interleave=all ./mlp_chase 29 1,2,4,8,16,32 $CH > interleave.csv
echo done
