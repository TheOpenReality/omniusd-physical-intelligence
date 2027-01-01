"""Run-local artifacts stay outside the source tree."""
import os
from pathlib import Path

WORK = Path(os.environ['THEOMNIUSD_WORKDIR']).expanduser().resolve()
FULL = WORK / 'outputs/iw_full'
BOWLS = WORK / 'outputs/intern_bowls'
UPSTREAM = Path(os.environ.get('INTERNW0_ROOT', WORK / 'InternW0-Delta')).resolve()
