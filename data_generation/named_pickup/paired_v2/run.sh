#!/usr/bin/env bash
# One process owns this run root. Use non-overlapping rosters on different GPUs.
set -eo pipefail
if (( $# < 4 || $# > 6 )); then
  echo "Usage: bash run.sh NEW_RUN_DIR SEED FIRST_TABLE COUNT [GPU=0] [WAVES=2]" >&2
  exit 2
fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/../../../common/env.sh"
export GEN="$(dirname "$here")"
X5_FFMPEG="${X5_FFMPEG:-$("$V/python" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')}"
export X5_FFMPEG
if [[ ${PYTHONOPTIMIZE:-0} != 0 ]]; then echo "Python assertions are required for quality gates" >&2; exit 1; fi
root=$(realpath -m "$1")
"$V/python" -B "$GEN/restore.py" --verify
seed=$2
first=$3
count=$4
gpu=${5:-0}
waves=${6:-2}
[[ $seed =~ ^[1-9][0-9]*$ && $first =~ ^[1-9][0-9]*$ && $count =~ ^[1-9][0-9]*$ &&
   $gpu =~ ^[0-9]+$ && $waves =~ ^[1-9][0-9]?$ ]] || { echo "Use decimal integer arguments" >&2; exit 2; }
[[ "$root" != "$(realpath "$PI")" ]] || { echo "Use a fresh run root" >&2; exit 2; }
mkdir -p "$root"
exec 9>"$root/.paired.lock"
flock -n 9 || { echo "Run already locked" >&2; exit 2; }
gfx=${X5_GRAPHICS_DIR:-$PI/prompt_swap/graphics}
if [[ -d "$gfx" ]]; then
  export LD_LIBRARY_PATH="$gfx:${LD_LIBRARY_PATH:-}"
  if [[ ! -e /etc/vulkan/icd.d/nvidia_icd.json && ! -e /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
    export VK_ICD_FILENAMES="$gfx/nvidia_icd.json"
  fi
fi
"$V/python" -B -c 'import ctypes
for lib in ("libGL.so.1", "libX11.so.6", "libXt.so.6", "libvulkan.so.1"):
    ctypes.CDLL(lib)'
roster="$PI/named9000"
export PI="$root"
EXP_PLAN_SHA256=$("$V/python" -Bu "$here/prepare.py" "$root" "$roster" "$seed" "$first" "$count")
export EXP_PLAN_SHA256 GPU_ID="$gpu" OMNI_NODE="x5v2_${seed}_${first}" PICKUP_LANE="x5v2_${seed}_${first}"
export PICKUP_EVAL_GPU="$gpu" PICKUP_TASKS=10 PICKUP_THREADS=0 PICKUP_DISPATCH=native
d="$PI/named9000"
export PYTHONPATH="$GEN/named9000:$GEN:$PYTHONPATH"
function run_x5_stage() (
  if [[ $1 != "$here/propose.py" ]]; then
    # Isaac uses global device indices. Expose at least devices 0 through GPU.
    export GPU_ID=$(seq -s, 0 "$gpu")
  fi
  run_isaac "$1"
)
for ((w=0; w<waves; w++)); do
  pending=()
  for ((i=first; i<first+count; i++)); do
    printf -v sid 'S%03d' "$i"
    [[ -s "$d/scenes/$sid/accepted.json" ]] || pending+=("$i")
  done
  (( ${#pending[@]} )) || break
  export NAMED_TABLES=$(IFS=,; echo "${pending[*]}")
  export EXP_ATTEMPT=$((30 + 10*w)) EXP_TOKEN="wave_${w}_$$_$RANDOM"
  printf 'tables=%s wave=%d log=%s\n' "$NAMED_TABLES" "$w" "$d/logs"
  # A partial wave exits 2. Only render if any pair is awaiting a first render.
  if "$V/python" -B "$here/report.py" resume; then
    echo "Resuming a completed physics pass"
  else
    [[ $? == 3 ]] || exit 1
    planning=false
    for i in "${pending[@]}"; do
      printf -v sid 'S%03d' "$i"
      [[ -s "$d/scenes/$sid/planned_$EXP_ATTEMPT" ]] || planning=true
    done
    if $planning; then
      run_x5_stage "$here/propose.py" >"$d/logs/plan_$EXP_TOKEN.log" 2>&1
    fi
    run_x5_stage "$GEN/named9000/solver.py" >"$d/logs/physics_$EXP_TOKEN.log" 2>&1 || [[ $? == 2 ]]
  fi
  if "$V/python" -B "$here/report.py" pending; then
    run_x5_stage "$here/render_worker.py" >"$d/logs/rtx_$EXP_TOKEN.log" 2>&1 || [[ $? == 2 ]]
  else
    [[ $? == 3 ]] || exit 1
  fi
  "$V/python" -Bu "$here/report.py" record
done
"$V/python" -Bu "$here/report.py" require
"$V/python" -Bu "$here/export_pair.py"
pack="$d/dataset$((count * 2))"
"$V/python" -Bu "$GEN/named9000/reader.py" "$pack"
"$V/python" -Bu "$here/report.py" certify
