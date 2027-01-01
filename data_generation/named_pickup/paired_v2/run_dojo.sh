#!/usr/bin/env bash
# Same paired collector, with a fixed RoboDojo scene in the RGB playback stage.
set -eo pipefail
export X5_APPEARANCE=dojo
exec bash "$(dirname "${BASH_SOURCE[0]}")/run.sh" "$@"
