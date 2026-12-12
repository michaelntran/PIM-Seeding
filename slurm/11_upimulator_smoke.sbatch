#!/bin/bash
#SBATCH --job-name=upim_smoke
#SBATCH --partition=cbcb
#SBATCH --account=cbcb
#SBATCH --qos=high
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log
# Go/no-go check for the uPIMulator toolchain: build the simulator, then compile + link + simulate
# PrIM VA and BS on 1 DPU with 16 tasklets (small inputs). Prereq: bash slurm/10_upimulator_fetch.sh
set -uo pipefail
source $SLURM_SUBMIT_DIR/config.sh
U=$PROJ/upim; UR=$U/uPIMulator/golang/uPIMulator
COMPILER=${COMPILER:-mcianciara}
export PATH=$U/env/bin:$PATH UPIM_NO_DOCKER=1 DPU_CC=$U/bin/dpucc-$COMPILER
export GOCACHE=$U/gocache GOPATH=$U/gopath
[ -x "$DPU_CC" ] || { echo "missing $DPU_CC (run 10_upimulator_fetch.sh)"; exit 1; }
OUT=$RES/raw/upim_smoke_$SLURM_JOB_ID; mkdir -p $OUT
echo "compiler wrapper: $DPU_CC"; $DPU_CC --version | head -1

echo "== build uPIMulator"; (cd $UR/script && python3 build.py) || exit 1
ls -la $UR/build/uPIMulator || exit 1

run() {  # benchmark data_prep_param
  local b=$1 n=$2 bin=$OUT/bin_$1; rm -rf $bin; mkdir -p $bin
  echo "== $b (data_prep_params=$n)"
  /usr/bin/time -v $UR/build/uPIMulator --root_dirpath $UR --bin_dirpath $bin --benchmark $b \
    --num_channels 1 --num_ranks_per_channel 1 --num_dpus_per_rank 1 --num_tasklets 16 \
    --data_prep_params $n --num_simulation_threads $SLURM_CPUS_PER_TASK > $OUT/$b.stdout 2> $OUT/$b.stderr
  echo "exit=$?"; tail -5 $OUT/$b.stderr | grep -E "Elapsed|Maximum resident" ; grep -E "logic_cycle|num_instructions|breakdown_dma|breakdown_run" $OUT/$b.stdout | head -8
}
run VA 1024
run BS 4096
echo done
