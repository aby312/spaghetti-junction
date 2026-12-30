#!/bin/bash
# The original-AC track made into an EVO one and checked, without the game: bash convert.sh -> C:/Data/spaghetti-nz/built/spaghetti_nz
cd "$(dirname "$0")"; T=spaghetti_nz; C="D:/Data/scenic-drive-nz/acecm/root/data/bundle/tools/aceconv.exe"; B=C:/Data/spaghetti-nz/built; G="D:/SteamLibrary/steamapps/common/Assetto Corsa EVO/content.kspkg"; mkdir -p $B
[ -e $B/$T ] && mv $B/$T C:/Data/spaghetti-nz/built_before_$(date +%s)
I=C:/Data/spaghetti-nz/to_convert; mkdir -p $I; cp -r out/ac/$T $I/          # a copy: the converter keeps the file open, and the next build could not write it
nice -n 15 "$C" track $I/$T $B --id $T > out/conv.log 2>&1 || { echo "convert failed"; tail -8 out/conv.log; exit 1; }
PYTHONUTF8=1 nice -n 15 /c/py/shared/Scripts/python.exe src/evo_look.py fresh || { echo "look failed"; exit 1; }
nice -n 15 "$C" check-track $B/$T "$G" > out/conv_check.log 2>&1 & nice -n 15 "$C" game-check $B/$T "$G" --rules-only > out/conv_game.log 2>&1 & wait
tail -12 out/conv_check.log | cut -c1-300; echo ---; tail -12 out/conv_game.log | cut -c1-300
