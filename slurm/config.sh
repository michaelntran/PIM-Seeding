# Cluster-specific settings (filled in after probing the cluster). Sourced by every script.
export PROJ=${PROJ:-/fs/cbcb-lab/mpop/michael_tran/pim-seed}   
export SRC=$PROJ/src                                    # rsync target for this repo
export DATA=$PROJ/data
export RES=$PROJ/results
export ENVP=$PROJ/env                                   # micromamba env prefix
export MM_STOCK=$PROJ/bin/minimap2-stock
export MM_PROF_BIN=$PROJ/bin/minimap2-prof
export PRESETS="sr map-hifi map-ont"
activate_env() { export MAMBA_ROOT_PREFIX=$PROJ/mamba; eval "$($PROJ/bin/micromamba shell hook -s bash)"; micromamba activate $ENVP; }
