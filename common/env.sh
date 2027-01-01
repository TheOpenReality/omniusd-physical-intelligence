# Source from Bash. All generated files and caches stay in a separate workspace.
: "${THEOMNIUSD_WORKDIR:?Set THEOMNIUSD_WORKDIR to an absolute path for external inputs and outputs}"
if [[ $THEOMNIUSD_WORKDIR != /* ]]; then
  echo 'THEOMNIUSD_WORKDIR must be an absolute path' >&2
  return 2
fi
export OMNI_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export BASE="$THEOMNIUSD_WORKDIR"
export VLA_ENV="${VLA_ENV:-$BASE/vla}" SIM_ENV="${SIM_ENV:-$BASE/simenv}"
export V="$VLA_ENV/bin" SIMPY="$SIM_ENV/bin/python"
export KIT="${KIT:-$SIM_ENV/lib/python3.11/site-packages/isaacsim}"
export DOJO="$BASE" ROBODOJO_ROOT="${ROBODOJO_ROOT:-$BASE/RoboDojo}"
export X5_ROBOT_DIR="${X5_ROBOT_DIR:-$ROBODOJO_ROOT/Assets/Robots/x5}"
export ROBOT="$X5_ROBOT_DIR" USDROOT="${USDROOT:-$BASE/assets/TheOmniUSD-100k}"
export L="$BASE/outputs" OUT="$BASE/outputs/pickup" PI="$BASE/outputs/pi05_check"
export TMPDIR="$BASE/cache/tmp" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$OMNI_REPO/common/pickup:$OMNI_REPO/common/x5${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR" "$L"

# Isolate simulator imports from the Python environment used by the data reader.
function omni_sim_paths() {
  export PATH="$SIM_ENV/bin:$PATH"
  export PYTHONPATH="$ROBODOJO_ROOT:$ROBODOJO_ROOT/XPolicyLab:$PYTHONPATH"
  export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
  export XDG_CACHE_HOME="$BASE/cache/isaac" WARP_CACHE_PATH="$BASE/cache/warp"
  export TORCH_HOME="$BASE/cache/torch" PXR_WORK_THREAD_LIMIT=8
  export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
}
function run_isaac() (
  omni_sim_paths
  cd "$ROBODOJO_ROOT" || exit 1
  exec "$SIMPY" -Bu "$@"
)
function usd_python() (
  local libs=("$KIT"/extscache/omni.usd.libs-*)
  local pythonlibs="$(dirname "$(readlink -f "$SIMPY")")/../lib"
  export PYTHONPATH="${libs[0]}:$PYTHONPATH"
  export LD_LIBRARY_PATH="${libs[0]}/bin:${libs[0]}/bin/deps:$KIT/kit:$pythonlibs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  PXR_WORK_THREAD_LIMIT=2 "$SIMPY" -Bu "$@"
)
function usd_schema_python() (
  local schema=("$KIT"/extscache/omni.usd.schema.physx-*)
  export PYTHONPATH="${schema[0]}:$PYTHONPATH"
  export LD_LIBRARY_PATH="${schema[0]}/bin:${schema[0]}/plugins${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PXR_PLUGINPATH_NAME="${schema[0]}/plugins/PhysxSchema/resources"
  usd_python "$@"
)
