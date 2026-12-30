# Spaghetti Junction
Auckland's Central Motorway Junction as a free roam track: 46 km of motorway, ramps, viaducts, Victoria Park Tunnel and the city streets that join them, from laser survey data. No dead ends: every exit leads back to an entrance, and a made-up turnaround joins the carriageways where a motorway leaves the map.

| Step | Command | Makes |
|---|---|---|
| Survey data, 1.3 GB | `python src/fetch.py` (needs `osm/roads.json`) | `C:/Data/spaghetti-nz` |
| Everything after that | `bash go.sh` (or from a later step: `bash go.sh layers`, `bash go.sh build`) | `out/ac/spaghetti_nz`, checked |
| Look from the driver's seat, no game | `python src/look.py out.jpg road,station ...` | `out/` |
| Look at the lanes over the photo | `python src/see.py x y half out.jpg lanes` | `out/` |
| EVO version, 7 to 15 minutes | `ACECONV_THREADS=8 bash convert.sh`, or with `BUILT=<folder>` in front | `C:/Data/spaghetti-nz/built`, or that folder |
| The look in EVO, tuned after a conversion | `python src/evo_look.py` (1 minute) | materials, trees, tunnel lamps, haze, sun |

Two layouts: **freeroam**, everything open, the driving line a grand tour of 17.5 km; **grafton**, a drift loop of 1.04 km (Stanley Street, hairpin, Grafton Road, Port ramp). The paving at the hairpin and inside the corner into the Port ramp is wider than the roads in the map (`PADS` in `src/layers.py`).

How it works: `net.py` picks the roads off OpenStreetMap; `roads.py` finds the right level for each at every 2 m from the laser points; `lanes.py` slides them onto the painted lines of the photo; `layers.py` makes one ground and 44 decks; `rims.py` draws the exact edge of the seal, with the height of the road on one side and of the land on the other; `build.py` turns that into meshes; `routes.py` adds starts, the computer drivers' line and the map.

Made up or by rule, not surveyed: turnarounds, piers, lamp posts, gantry places and layout, arrow boards, patches and tyre marks on the seal, building fronts, kinds of tree, tunnel depth (as deep as the land above needs).

Credits: LINZ, Auckland Council and Regional Software Holdings Limited, survey data and aerial photos, CC BY 4.0. (c) OpenStreetMap contributors, ODbL. Poly Haven, CC0.

**State, 30 December 2026:** the first build was driven for one lap in EVO by the game's own driver; this one has new walls, barriers, decks, seal and light, and has not been seen in a game yet. `src/check.py` still lists small faults at lane edges. The mesh writer, materials and some textures come from another project of mine that is not public, so this does not build on another computer as it stands. A game track, not a map: do not judge the real roads by it.
