# Spaghetti Junction: instructions for agents
Auckland's Central Motorway Junction at true scale, a free roam track for Assetto Corsa EVO and the original game.

- Python: `C:/py/shared/Scripts/python.exe`. No new venv; ask before installing a package.
- Data: `C:/Data/spaghetti-nz` (survey 1.3 GB, pictures made from it, the EVO build). Results in `out/`. Both git-ignored and rebuildable: `python src/fetch.py`, then `bash go.sh`.
- True metres, NZTM2000 with the origin at E 1756800, N 5919400; heights NZVD2016. Blender-style axes: x east, y north, z up.
- Writer, materials and the file reader are borrowed from `C:/Projects/scenic-drive-nz/src` (read only from here).
- **Run `src/check.py` after every build.** It drives every lane of all 46 km on paper: holes, steps, walls in the lanes, headroom.
- Look before you convert: `src/look.py` draws any place in seconds, a conversion takes 15 minutes. Walls, barriers and the ground's edge all come from the lines of `src/rims.py`; change them there, not piece by piece.
- Two roads can lie side by side or over one another at different heights. A height read off the 1 m ground within 2 m of an edge may be the other road's.
- **The original game's own copy:** `ORIGINAL=1 python src/build.py` writes `out/original` (pit surface, seven pit boxes on Grafton, a pit line for Freeroam), `ORIGINAL=1 python src/pit_check.py` tests its pits, `python src/pack.py original` packs it. `out/ac` is for the converter only.
- `evo_look.py` works on a copy of what the converter made (`C:/Data/spaghetti-nz/look_before`), so it can be run again and again.
- Never write inside a Steam game folder without the owner's yes.
- Google Earth and Street View are not a source (`docs/films.md`). Films are for looking only.
- Run at low priority (`nice -n 15`), nothing on the graphics card while a game is open.
- **This repository is public.** Nothing private in code, docs or commit messages; commit with the no-reply address (`git config user.email` is set here).
