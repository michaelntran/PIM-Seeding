#!/bin/bash
# Run on the LOGIN node (compute nodes may lack internet). Streams only the first part of each
# GIAB HG002 file (no full download) and keeps a read subset comparable in size to the simulated sets.
set -euo pipefail
source "$(dirname "$0")/config.sh"; activate_env
G=https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/data/AshkenazimTrio/HG002_NA24385_son
R=$DATA/real; mkdir -p $R; cd $R
# Illumina HiSeq 2500, 2x148 bp (NIST homogeneity run). Skip the first 1M pairs (edge tiles), keep 200k.
IL=$G/NIST_HiSeq_HG002_Homogeneity-10953946/HG002_HiSeq300x_fastq/140528_D00360_0018_AH8VC6ADXX/Project_RM8391_RM8392/Sample_2A1
for e in 1 2; do
  [ -s real_sr_$e.fq ] || { curl -sL $IL/2A1_CGATGT_L001_R${e}_001.fastq.gz | gzip -dc 2>/dev/null | awk 'NR>4000000 && NR<=4800000' > real_sr_$e.fq || true; }
done
# PacBio Sequel II CCS/HiFi 15-20 kb (chemistry 2). Keep ~150 Mb (similar to the simulated HiFi set).
HF=$G/PacBio_CCS_15kb_20kb_chemistry2/reads/m64011_190830_220126.fastq.gz
[ -s real_hifi.fq ] || { curl -sL $HF | gzip -dc 2>/dev/null | awk '{print} NR%4==2{b+=length($0)} NR%4==0 && b>=150e6{exit}' > real_hifi.fq || true; }
# ONT ultra-long, R9.4.1 / Guppy 3.4.5. Keep reads >=1 kb until ~150 Mb.
ON=$G/Ultralong_OxfordNanopore/guppy-V3.4.5/HG002_ONT-UL_GIAB_20200204.fastq.gz
[ -s real_ont.fq ] || { curl -sL $ON | gzip -dc 2>/dev/null | seqkit seq -m 1000 2>/dev/null | awk '{print} NR%4==2{b+=length($0)} NR%4==0 && b>=150e6{exit}' > real_ont.fq || true; }
seqkit stats -a -T real_*.fq | cut -f1,4,5,7,13 | column -t
