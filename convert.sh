#!/bin/bash
# The original-AC track made into an EVO one and checked, without the game: [BUILT=<folder>] bash convert.sh -> C:/Data/spaghetti-nz-2/built/spaghetti_nz
cd "$(dirname "$0")"; T=spaghetti_nz; C="D:/Data/scenic-drive-nz/acecm/root/data/bundle/tools/aceconv.exe"; B=${BUILT:-C:/Data/spaghetti-nz-2/built}; export BUILT=$B; G="D:/SteamLibrary/steamapps/common/Assetto Corsa EVO/content.kspkg"; mkdir -p $B
[ -e $B/$T ] && mv $B/$T C:/Data/spaghetti-nz-2/built_before_$(date +%s)
[ -z "${LAPTOP:-}" ] && tasklist | grep -q -i aceconv && { echo "another conversion is running"; exit 1; }
I=C:/Data/spaghetti-nz-2/to_convert; mkdir -p $I; rm -rf "$I/$T"; cp -r out2/ac/$T $I/          # a copy: the converter keeps the file open, and the next build could not write it
if [ -n "${LAPTOP:-}" ]; then bash C:/py/tools/laptop_convert/laptop_convert.sh $I/$T $B $T; else nice -n 15 "$C" track $I/$T $B --id $T > out2/conv.log 2>&1; fi || { echo "convert failed"; tail -8 out2/conv.log; exit 1; }
PYTHONUTF8=1 nice -n 15 /c/py/shared/Scripts/python.exe src/evo_look.py fresh || { echo "look failed"; exit 1; }
PYTHONUTF8=1 /c/py/shared/Scripts/python.exe src/cams_awake.py $B/$T && PYTHONUTF8=1 /c/py/shared/Scripts/python.exe src/cams_check.py $B/$T || { echo "cameras not set"; exit 1; }          # F3 cameras follow the car
PYTHONUTF8=1 /c/py/shared/Scripts/python.exe src/limits.py $B/$T && PYTHONUTF8=1 /c/py/shared/Scripts/python.exe src/limits.py $B/$T ramps || { echo "limits not written"; exit 1; }          # the converter widens the drivers' limits in places
PYTHONUTF8=1 /c/py/shared/Scripts/python.exe src/zones.py cut || { echo "pit zones failed"; exit 1; }
PYTHONUTF8=1 /c/py/shared/Scripts/python.exe src/share.py $B/$T || { echo "too many collision shapes, or not shared"; exit 1; }          # one copy for all layouts: the game crashes above 12,000
nice -n 15 "$C" check-track $B/$T "$G" > out2/conv_check.log 2>&1 & nice -n 15 "$C" game-check $B/$T "$G" --rules-only > out2/conv_game.log 2>&1 & wait
tail -12 out2/conv_check.log | cut -c1-300; echo ---; tail -12 out2/conv_game.log | cut -c1-300
# the third camera set belongs in the 'No Game Mode' row only, as on Hampton Downs, where it works; the checker calls that an error; collision meshes are in the track's own scene file (src/share.py), as at Monza
grep -q -E '[0-9]+ errors' out2/conv_check.log && ! grep ERROR out2/conv_check.log | grep -v -E 'vr_cameras_[a-z]*.scene is in no Race row|the layout container has no collision meshes' | grep -q . && grep -q '^0 predicted failure' out2/conv_game.log || { echo 'NOT GOOD: the checks found errors'; exit 1; }
PYTHONUTF8=1 /c/py/shared/Scripts/python.exe src/zones.py
