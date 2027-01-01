#!/usr/bin/env bash
# Run once per fresh ACT_PICKUP directory. The input is a line-separated list of asset IDs.
set -euo pipefail
source "$(dirname "$0")/../../policies/act/env.sh"
mapfile -t objects < "$1"
[[ ${#objects[@]} -eq 30 ]] || { echo "Expected 30 TheOmniUSD IDs" >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT"
mkdir "$OUT"/{plan,actions,audit,raw,replay,video,rgb_cache,logs,ledgers,candidates}
usd_python "$ACT_COLLECT/ycb.py"
usd_python "$GEN/inventory.py"
for group in target test omni; do
    names=("${objects[@]}")
    if [[ $group != omni ]]; then
        mapfile -t names < <("$V/python" -c 'import sys,json;print(*["ycb_"+x for x in json.load(open(sys.argv[1]))[sys.argv[2]]],sep="\n")' "$ACT_COLLECT/ycb_suite.json" "$group")
    fi
    usd_python "$GEN/grasp.py" "${names[@]}"
    run_isaac "$ACT_COLLECT/batch.py" "$group" --count 20 --names "${names[@]}"
done
run_isaac "$ACT_COLLECT/execute.py" raw
"$V/python" -B "$GEN/audit.py" '*'
run_isaac "$ACT_COLLECT/execute.py" replay
"$V/python" -B "$GEN/audit.py" '*' --replay
run_isaac "$ACT_COLLECT/execute.py" render
"$V/python" -B "$GEN/images.py" '*'
usd_python "$GEN/silhouette.py" ycb_reference
"$V/python" -B "$ACT_COLLECT/splits.py"
