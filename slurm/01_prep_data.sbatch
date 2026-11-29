#!/bin/bash
#SBATCH --job-name=prep
#SBATCH --partition=cbcb
#SBATCH --account=cbcb
#SBATCH --qos=high
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log
# Build per-preset indexes and simulate reads (sr / HiFi-like / ONT-like).
set -euo pipefail
source $SLURM_SUBMIT_DIR/config.sh; activate_env
cd $DATA
samtools faidx GRCh38.fa
samtools faidx GRCh38.fa chr20 > chr20.fa
# primary chromosomes only for read simulation (skip unplaced/EBV/decoys)
samtools faidx GRCh38.fa $(printf "chr%s " {1..22} X Y) > GRCh38.primary.fa
for p in $PRESETS; do [ -s GRCh38.$p.mmi ] || $MM_STOCK -t 16 -x $p -d GRCh38.$p.mmi GRCh38.fa; done
# short reads: 200k pairs, 2x150
[ -s sr_1.fq ] || wgsim -S 11 -N 200000 -1 150 -2 150 -e 0.001 -r 0.001 GRCh38.primary.fa sr_1.fq sr_2.fq > /dev/null
# long reads with pbsim3 error models (HiFi approximated as 99.9% accurate CLR; label as such)
catfq() { for f in $1_*; do case $f in *.fq.gz|*.fastq.gz) zcat $f;; *.fq|*.fastq) cat $f;; esac; done; }
MODEL_DIR=$(dirname $(find $ENVP -name "ERRHMM-ONT.model" | head -1))
mkdir -p pbsim_ont pbsim_hifi
[ -s ont.fq ] || (cd pbsim_ont && pbsim --strategy wgs --method errhmm --errhmm $MODEL_DIR/ERRHMM-ONT.model \
    --depth 0.04 --length-mean 10000 --accuracy-mean 0.93 --seed 11 --genome ../GRCh38.primary.fa --prefix ont >/dev/null 2>&1 && catfq ont > ../ont.fq)
[ -s hifi.fq ] || (cd pbsim_hifi && pbsim --strategy wgs --method errhmm --errhmm $MODEL_DIR/ERRHMM-SEQUEL.model \
    --depth 0.05 --length-mean 15000 --length-sd 3000 --accuracy-mean 0.999 --seed 11 --genome ../GRCh38.primary.fa --prefix hifi >/dev/null 2>&1 && catfq hifi > ../hifi.fq)
seqkit stats sr_1.fq ont.fq hifi.fq
