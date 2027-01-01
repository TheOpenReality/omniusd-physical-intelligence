#!/usr/bin/env bash
# One physical episode, one dedicated external operator. Run from a fresh Bash shell.
set -eo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$here/../../common/env.sh"
omni_sim_paths
set -u
channel="${1:?Pass a channel from plan.json, e.g. J01 or A01}"
[[ "$channel" =~ ^([JO]0[1-3]|A(0[1-9]|[12][0-9]|3[0-6]))$ ]] || exit 2
: "${RUA_WORK:?Set RUA_WORK to an initialized run directory}"
: "${RUA_MODEL:?Record the operator model}" "${RUA_EFFORT:?Record the reasoning effort}"
RUA_WORK="$(cd "$RUA_WORK" && pwd -P)"
export RUA_WORK
export RUA_ASSET_CONFIG="${RUA_ASSET_CONFIG:-$RUA_WORK/assets.json}"
export JUSTRUA_ROOT="${JUSTRUA_ROOT:-$BASE/JustRUA}"
export JUSTRUA_DEPTHPRO_CHECKPOINT="${JUSTRUA_DEPTHPRO_CHECKPOINT:-$BASE/DepthPro-hf}"
export OPEN_RUA_ROOT="${OPEN_RUA_ROOT:-$BASE/uni-robot-agent}"
export RUA_POLICY_DEPS="${RUA_POLICY_DEPS:-$BASE/policy_deps}"
export PYTHONPATH="$OPEN_RUA_ROOT:$PYTHONPATH"
export HF_HUB_DISABLE_TELEMETRY=1 UV_OFFLINE=1
for path in "$SIMPY" "$RUA_WORK/plan.json" "$RUA_ASSET_CONFIG" "$OPEN_RUA_ROOT/uni_robot_agent/session.py" \
            "$JUSTRUA_ROOT/policy/JustRUA/policy.py" "$X5_ROBOT_DIR/ARX.usd" "$X5_ROBOT_DIR/X5A.urdf"; do
    [[ -f "$path" ]] || { echo "Missing input $path" >&2; exit 1; }
done
cd "$RUA_WORK"
mkdir -p logs .cache/kit
# Reuse compiled shaders across consecutive runs. Give concurrent workers distinct lanes.
export RUA_KIT_LANE="${RUA_KIT_LANE:-gpu-${GPU_ID:-0}}"
[[ "$RUA_KIT_LANE" =~ ^[[:alnum:]_-]+$ ]] || exit 2
exec 9>".cache/kit/$RUA_KIT_LANE.lock"
flock -n 9 || { echo "Kit lane $RUA_KIT_LANE is busy" >&2; exit 1; }
log="logs/$channel.log"
echo "Channel $channel · log $RUA_WORK/$log"
set -C
"$SIMPY" -Bu "$here/sim/experiment.py" --out "$RUA_WORK" --channel "$channel" > "$log" 2>&1 || {
    tail -30 "$log" >&2
    exit 1
}
