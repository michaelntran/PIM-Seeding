#!/bin/bash
#SBATCH --job-name=seed_export
#SBATCH --partition=cbcb
#SBATCH --account=cbcb
#SBATCH --qos=high
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
# Export the busiest and a median DPU (round-robin bucket->DPU, 2,560 DPUs; chosen from results/buckets_8658073
# with the pessimistic model) for each preset, real HG002 reads, as uPIMulator SEED inputs.
set -euo pipefail
source $SLURM_SUBMIT_DIR/config.sh; activate_env
U=$PROJ/upim; OUT=$U/seed_inputs; mkdir -p $OUT
# minimap2 library from a clean copy of our (instrumented) tree; instrumentation is off unless MM_PROF is set
B=$U/mm2build; rm -rf $B; cp -r $SRC/third_party/minimap2 $B; make -C $B clean >/dev/null; make -C $B -j8 libminimap2.a >/dev/null
gcc -O2 -I$B -o $U/bin/export_dpu $SRC/pim/export_dpu.c $B/libminimap2.a -lz -lm -lpthread
R=$DATA/real
# override with DPUS_HIFI / DPUS_ONT / DPUS_SR (comma-separated DPU ids); PRESETS_RUN limits presets
declare -A DPUS=([map-hifi]=${DPUS_HIFI:-2326,66} [map-ont]=${DPUS_ONT:-2442,323} [sr]=${DPUS_SR:-680,1229})
declare -A READS=([map-hifi]="$R/real_hifi.fq" [map-ont]="$R/real_ont.fq" [sr]="$R/real_sr_1.fq $R/real_sr_2.fq")
for p in ${PRESETS_RUN:-map-hifi map-ont sr}; do
  /usr/bin/time -v $U/bin/export_dpu $p $DATA/GRCh38.$p.mmi $OUT/$p 2560 ${DPUS[$p]} ${READS[$p]} 2> $OUT/$p.log || { tail $OUT/$p.log; exit 1; }
  grep '^\[export\]' $OUT/$p.log; grep -E "Elapsed|Maximum resident" $OUT/$p.log
done
cat $OUT/*/dpu*/stats.txt | awk 'NR==1 || !/^preset/' > $OUT/stats.tsv; column -t $OUT/stats.tsv
