#!/bin/bash
#SBATCH --job-name=seed_sim
#SBATCH --partition=cbcb
#SBATCH --account=cbcb
#SBATCH --qos=high
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%A_%a.log
#SBATCH --array=0-5
# Cycle-level simulation (uPIMulator) of the SEED kernel on one DPU, one array task per (preset, DPU).
# Override: TASKLETS=16 COMPILER=mcianciara UPIM_SEED_MODE=0/1/2  CASES="map-hifi/dpu66" (space-separated, replaces the default list)
set -uo pipefail
source $SLURM_SUBMIT_DIR/config.sh
U=$PROJ/upim; UR=$U/uPIMulator/golang/uPIMulator
CASES=(${CASES:-map-hifi/dpu66 map-hifi/dpu2326 map-ont/dpu323 map-ont/dpu2442 sr/dpu1229 sr/dpu680})
C=${CASES[$SLURM_ARRAY_TASK_ID]}; [ -n "$C" ] || exit 0
T=${TASKLETS:-16}; COMPILER=${COMPILER:-lanhin}   # SDK 2024.2 (mcianciara) cannot build uPIMulator's 2023 runtime
OUT=$RES/raw/seed_sim_${SLURM_ARRAY_JOB_ID}/${C/\//_}_t$T${UPIM_SEED_MODE:+_m$UPIM_SEED_MODE}; mkdir -p $OUT  # UPIM_SEED_MODE: 0 raw, 1 packed 5 B, 2 delta+varint
# private copy of the uPIMulator tree (it compiles into <root>/benchmark/build on every run)
W=${TMPDIR:-/tmp}/upim_$SLURM_JOB_ID; rm -rf $W; mkdir -p $W; rsync -a --exclude build $UR/ $W/root/
# build the simulator from this copy (never reuse a prebuilt binary: the Go side holds the SEED reference)
export GOCACHE=$U/gocache GOPATH=$U/gopath; (cd $W/root/script && PATH=$U/env/bin:$PATH python3 build.py) || exit 1
S=$U/containers/$COMPILER; CL=$(sed -n 's/.* \(\/[^ ]*dpu-upmem-dpurte-clang\) .*/\1/p' $U/bin/dpucc-$COMPILER)
printf '#!/bin/bash\nexec apptainer exec --no-home --bind %s:/root/uPIMulator --bind %s:%s %s %s "$@"\n' $W/root $PROJ $PROJ $S $CL > $W/dpucc; chmod +x $W/dpucc
export PATH=$U/env/bin:$PATH UPIM_NO_DOCKER=1 DPU_CC=$W/dpucc UPIM_SEED_DIR=$U/seed_inputs/$C UPIM_DUMP_DIR=$OUT
echo "case=$C tasklets=$T compiler=$COMPILER"; cat $UPIM_SEED_DIR/stats.txt
mkdir -p $W/bin
/usr/bin/time -v $W/root/build/uPIMulator --root_dirpath $W/root --bin_dirpath $W/bin --benchmark SEED \
  --num_channels 1 --num_ranks_per_channel 1 --num_dpus_per_rank 1 --num_tasklets $T \
  --data_prep_params 0 --num_simulation_threads $SLURM_CPUS_PER_TASK > $OUT/stdout.txt 2> $OUT/stderr.txt
rc=$?; echo "exit=$rc"; grep -E "Elapsed|Maximum resident" $OUT/stderr.txt; tail -3 $OUT/stderr.txt
echo $COMPILER > $OUT/compiler.txt; cp $UPIM_SEED_DIR/stats.txt $OUT/; cp $W/bin/log.txt $W/bin/options.txt $OUT/ 2>/dev/null
sort $OUT/log.txt 2>/dev/null | grep -E "logic_cycle|num_instructions|breakdown|backpressure|read_bytes|write_bytes"
rm -rf $W
exit $rc
