#!/bin/bash
# Run on the LOGIN node (needs internet; light work, niced). Sets up everything uPIMulator needs:
#   1. uPIMulator (VIA-Research, commit 870d916) + our patch pim/upimulator-870d916.patch
#      (no Docker: CMake runs on the host and calls $DPU_CC; upstream's Dockerfile downloads the
#       UPMEM SDK from sdk-releases.upmem.com, which no longer serves it)
#   2. Go + CMake + Ninja in a micromamba env ($U/env)
#   3. Community UPMEM SDK images (Docker Hub) unpacked as apptainer *sandboxes*, so files under
#      /root inside the image are readable by us; we only use their dpu-upmem-dpurte-clang to emit assembly.
#   4. $U/bin/dpucc-<name> wrappers + a probe of each image's compiler version.
# Usage:  bash slurm/10_upimulator_fetch.sh
set -euo pipefail
source "$(dirname "$0")/config.sh"
U=$PROJ/upim; mkdir -p $U/containers $U/apptainer_cache $U/bin
export APPTAINER_CACHEDIR=$U/apptainer_cache APPTAINER_TMPDIR=$U/apptainer_cache
UR=$U/uPIMulator/golang/uPIMulator

echo "== 1. uPIMulator"
[ -d $U/uPIMulator/.git ] || git clone -q https://github.com/VIA-Research/uPIMulator.git $U/uPIMulator
git -C $U/uPIMulator checkout -q 870d916
if git -C $U/uPIMulator diff --quiet; then git -C $U/uPIMulator apply $SRC/pim/upimulator-870d916.patch; echo "patch applied"
else echo "patch already applied (tree modified)"; fi

echo "== 2. Go/CMake/Ninja env"
export MAMBA_ROOT_PREFIX=$PROJ/mamba
[ -x $U/env/bin/go ] || nice -n 19 $PROJ/bin/micromamba create -y -q -p $U/env -c conda-forge "go>=1.21.5" cmake ninja python=3.11
$U/env/bin/go version

echo "== 3. UPMEM compiler images (sandbox)"
declare -A IMG=([mcianciara]=docker://mcianciara/upmem:rocky9.2 [lanhin]=docker://lanhin/upmem:1.1)
for n in "${!IMG[@]}"; do
  S=$U/containers/$n
  [ -d $S ] || nice -n 19 apptainer build --sandbox --fix-perms $S ${IMG[$n]} > $U/containers/$n.build.log 2>&1 \
    || { echo "  $n: build FAILED (see $U/containers/$n.build.log)"; continue; }
  mkdir -p $S/root/uPIMulator
  CL=$(apptainer exec $S bash -c 'for d in $(command -v dpu-upmem-dpurte-clang 2>/dev/null) /root/upmem*/bin/dpu-upmem-dpurte-clang /opt/upmem*/bin/dpu-upmem-dpurte-clang /usr/share/upmem*/bin/dpu-upmem-dpurte-clang /usr/bin/dpu-upmem-dpurte-clang; do [ -x "$d" ] && { echo $d; break; }; done' 2>/dev/null || true)
  if [ -z "$CL" ]; then echo "  $n: no dpu-upmem-dpurte-clang found"; continue; fi
  echo "  $n: $CL"; apptainer exec $S $CL --version 2>&1 | head -2 | sed 's/^/     /'
  cat > $U/bin/dpucc-$n <<EOF
#!/bin/bash
exec apptainer exec --no-home --bind $UR:/root/uPIMulator --bind $PROJ:$PROJ $S $CL "\$@"
EOF
  chmod +x $U/bin/dpucc-$n
done
ls -la $U/bin
echo "Next: sbatch slurm/11_upimulator_smoke.sbatch   (optionally COMPILER=lanhin)"
