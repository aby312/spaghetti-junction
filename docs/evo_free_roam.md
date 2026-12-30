# How EVO 0.10 does Free Roam (read from the installed game, 30 Dec 2026)
Read only; nothing here has been tried yet.

- **The mode** is one row in `system\track_containers.table`: `event_name` Freeroam, `is_cruise` true, `max_drivers` 24, `layout_name` Freeroam, and a list of containers. The first one, `PlatformCruiseGameMode.scene`, holds only zones (petrol stations, event starts).
- **Where cars start** is `system\freeroam_spawns.table`, 413 rows, one list for the whole game: `guid`, `name`, `poi_type` (ParkingLot, GasStation, Landmark, CarGarage...), `is_enabled`, `is_default`, `spawns_wp` (a list of places). **No track name in it:** a second free roam map would be offered the Eifel's places, and ours would show up in the Eifel. Not known how the game would take that.
- **Roads** are `spline` actors in `roads.scene` with widths and lane types at markers (`SplineData.Road`), junctions are `Intersection` actors that join road ends lane by lane. Navigation and "roads visited" use them.
- **Traffic** drives on `traffic.roadcache` (255 MB for the Eifel): message `ComputedRoadData`; for every lane a key (road guid, lane index, left, reverse) and packed points of ten floats: distance, position, up, direction. The Eifel has 1,328 lanes and 24,368 links through junctions. Our roads could be written this way.
- ACECM installs track and container rows; it does not write the spawn list. That would need `install.py`-style appending to `content.kspkg`: ask the owner first.
- EvoForge's site says its free roam lists converted tracks that ship a `data/traffic.json`: not checked.
