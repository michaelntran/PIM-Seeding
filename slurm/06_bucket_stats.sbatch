#!/bin/bash
#SBATCH --job-name=bucket_stats
#SBATCH --partition=cbcb
#SBATCH --account=cbcb
#SBATCH --qos=high
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log
# Per-index-bucket lookup/hit counts (input to the PIM load-balance + transfer model). Timing not used.
set -uo pipefail
source $SLURM_SUBMIT_DIR/config.sh; activate_env
OUT=$RES/raw/buckets_$SLURM_JOB_ID; mkdir -p $OUT; cd $OUT
reads_for() { local d=$DATA/; [ $1 = real ] && d=$DATA/real/real_
  case $2 in sr) echo "${d}sr_1.fq ${d}sr_2.fq";; map-hifi) echo ${d}hifi.fq;; map-ont) echo ${d}ont.fq;; esac; }
for s in sim real; do for p in $PRESETS; do
  MM_PROF=1 MM_PROF_OUT=$OUT/counts.csv MM_PROF_TAG=$p,$s MM_BUCKET_OUT=$OUT/buckets.$s.$p.csv \
    $PROJ/bin/minimap2-bkt -t 16 -c -x $p $DATA/GRCh38.$p.mmi $(reads_for $s $p) 2> $s.$p.err | wc -l > $s.$p.nlines
  [ -s buckets.$s.$p.csv ] || echo "MISSING buckets.$s.$p.csv" >&2
done; done
# per-bucket index footprint (bytes) for MRAM capacity: hash table + position array
echo done
