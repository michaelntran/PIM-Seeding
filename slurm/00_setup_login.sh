#!/bin/bash
# Run ONCE on the login node (light work only: installs + downloads + builds).
set -euo pipefail
source "$(dirname "$0")/config.sh"
mkdir -p $PROJ/bin $DATA $RES/raw $PROJ/third_party
cd $PROJ
# 1. micromamba (user-space package manager, no root needed)
if [ ! -x bin/micromamba ]; then curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba; fi
export MAMBA_ROOT_PREFIX=$PROJ/mamba
[ -d $ENVP ] || bin/micromamba create -y -p $ENVP -c conda-forge -c bioconda python=3.11 numpy pandas samtools wgsim pbsim3 seqkit zlib
# 2. minimap2: stock v2.28 and our instrumented fork (synced from the Mac in $SRC/third_party/minimap2)
[ -d third_party/minimap2-stock ] || git clone -q --branch v2.28 --depth 1 https://github.com/lh3/minimap2.git third_party/minimap2-stock
(cd third_party/minimap2-stock && make -j8 CFLAGS="-g -O3 -Wall" >/dev/null 2>&1 && cp minimap2 $MM_STOCK)
rm -rf third_party/minimap2-prof && cp -r $SRC/third_party/minimap2 third_party/minimap2-prof
(cd third_party/minimap2-prof && make clean >/dev/null && make -j8 CFLAGS="-g -O3 -Wall" >/dev/null 2>&1 && cp minimap2 $MM_PROF_BIN)
gcc -O2 -I third_party/minimap2-prof $SRC/profiling/hwcheck.c third_party/minimap2-prof/mm_prof.c -o $PROJ/bin/hwcheck
# 3. STREAM
[ -d third_party/STREAM ] || git clone -q --depth 1 https://github.com/jeffhammond/STREAM.git third_party/STREAM
(cd third_party/STREAM && gcc -O3 -march=x86-64-v3 -mcmodel=medium -fopenmp -DSTREAM_ARRAY_SIZE=200000000 -DNTIMES=10 stream.c -o $PROJ/bin/stream)
# 4. GRCh38 no-alt analysis set
cd $DATA
REF_URL=https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/001/405/GCA_000001405.15_GRCh38/seqs_for_alignment_pipelines.ucsc_ids/GCA_000001405.15_GRCh38_no_alt_analysis_set.fna.gz
[ -s GRCh38.fa ] || { wget -q -O GRCh38.fa.gz $REF_URL && gunzip GRCh38.fa.gz; }
echo "setup done"; ls -la $PROJ/bin
