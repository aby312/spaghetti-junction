"""Do the pit zones of the EVO build lie over a race lane? A car inside one counts as in the pits. [BUILT=<folder>] python src/zones.py [cut] [one zones file, for grafton]
cut: the converter's zones are 14 m wide round the pit line and reach over the road at its ends; they are cut back to the edge of the race lanes, as Hampton Downs does."""
import os, pathlib, sys
import numpy as np
from matplotlib.path import Path
sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); from kspkg import message
R = pathlib.Path(os.environ.get('BUILT', 'C:/Data/spaghetti-nz-2/built')) / 'spaghetti_nz/containers'; bad = 0; CUT = 'cut' in sys.argv; sys.argv = [q for q in sys.argv if q != 'cut']
for lay, f in (('freeroam', 'tour'), ('ramps', 'ramps'), ('grafton', 'grafton')):
    F = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 and lay == 'grafton' else R / f'pitlane_zones_{lay}.scene'
    if not F.exists(): print(lay, 'has no pit zones'); continue
    m = message('SceneData')(); m.ParseFromString(F.read_bytes()); t = np.load(f'C:/Data/spaghetti-nz-2/{f}.npz'); p, w = t['p'], t['half']; d = np.roll(p, -1, 0) - np.roll(p, 1, 0); d /= np.hypot(*d.T)[:, None]; n = np.c_[-d[:, 1], d[:, 0]]; o = np.linspace(-1, 1, 21); q = (p[:, None] + n[:, None] * (o * w[:, None])[..., None]).reshape(-1, 2); off = np.abs(np.tile(o, len(p)) * np.repeat(w, 21)); found = 0
    if CUT:
        from shapely.geometry import LineString, Polygon
        from shapely.ops import unary_union
        lane = unary_union([LineString([p[i], p[(i + 1) % len(p)]]).buffer(max(w[i], w[(i + 1) % len(p)]) + .6, 6) for i in range(len(p))])
        for a in m.scene_actors:
            if not a.actor.HasField('zones') or 'safety' in a.name: continue
            for g in a.actor.zones.data.geometrics:
                P = np.array([[c.position.x, -c.position.z] for c in g.points]); H = np.array([c.position.y for c in g.points]); old = Polygon(P).buffer(0); new = old.difference(lane)
                if new.equals(old) or old.intersection(lane).area < .01: continue
                new = max(getattr(new, 'geoms', [new]), key=lambda s: s.area).simplify(.15); Q = np.array(new.exterior.coords)[:-1]; ring = np.array(old.exterior.coords); Q = Q if Polygon(P).exterior.is_ccw == new.exterior.is_ccw else Q[::-1]; first = type(g.points[0])(); first.CopyFrom(g.points[0]); del g.points[:]; lost = old.area - new.area
                for v in Q: c = g.points.add(); c.CopyFrom(first); c.position.x, c.position.z = float(v[0]), float(-v[1]); c.position.y = float(H[np.hypot(*(P - v).T).argmin()])
                print(f'{lay} {a.name}: {lost:.0f} of {old.area:.0f} square metres cut away')
        F.write_bytes(m.SerializeToString())
    for a in m.scene_actors:
        for g in a.actor.zones.data.geometrics if a.actor.HasField('zones') else ():
            P = np.array([[c.position.x, -c.position.z] for c in g.points]); found += 1; k = Path(P).contains_points(q); at = np.unique(np.flatnonzero(k) // 21); near = off[k].min() if k.any() else 99; print(f'{lay} {a.name}: {len(P)} corners, over {k.sum()} race places, {len(at) * 2} m of road' + (f', from {near:.1f} m beside the driving line' if k.any() else '')); bad += bool(k.any()) and 'safety' not in a.name
    assert found, 'no zones read'
print('ZONES CLEAR' if not bad else 'ZONES OVER THE ROAD')
