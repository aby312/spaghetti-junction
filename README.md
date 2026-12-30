# Spaghetti Junction

Auckland's Spaghetti Junction as a track for Assetto Corsa EVO and the original Assetto Corsa. 46 km of motorway, ramps and city streets, and a 1 km drift loop. It's an alpha.

## Build

It needs Python, laser and photo data (about 1.3 GB), and some code of mine that isn't public, so it won't build on another PC as it is.

- `python src/fetch.py` gets the data
- `bash go.sh` builds and checks the original game's version
- `bash convert.sh` makes the EVO version

## Credits

- Laser survey, heights and aerial photos: LINZ Data Service and OpenTopography, licensed by Auckland Council and Regional Software Holdings Limited, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed by me.
- Roads and buildings: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, ODbL.
- Textures: [Poly Haven](https://polyhaven.com) and [ambientCG](https://ambientcg.com), CC0.

It's a game track, not a map.
