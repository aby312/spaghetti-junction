#!/bin/bash
# Everything after the survey: bash go.sh [from: net|points|roads|layers|build]. Low priority; about 2 minutes from layers on.
cd "$(dirname "$0")"; export PYTHONUTF8=1; PY="nice -n 15 /c/py/shared/Scripts/python.exe -u"; F=${1:-net}; set -e; mkdir -p out2
case $F in net) $PY src/net.py; esac
case $F in net|points) $PY src/points.py; esac
case $F in net|points|roads) $PY src/roads.py --plain; $PY src/lanes.py; $PY src/roads.py; $PY src/check_roads.py; esac
case $F in net|points|roads|layers) $PY src/layers.py; esac
[ -e /c/Data/spaghetti-nz-2/town.pkl ] || $PY src/town.py
$PY src/build.py; $PY src/check.py || echo "check.py found faults"; $PY src/surface.py
