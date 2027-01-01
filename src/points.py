"""Laser points of ground and bridge decks near the roads, and a photo reader: python src/points.py -> DATA/points.npz (x, y, z, i, k; k = 2 ground, 17 deck)"""
import glob, pickle, functools
from concurrent.futures import ProcessPoolExecutor
import numpy as np, laspy, rasterio
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree
from paths import DATA, OX, OY
NEAR = 40.


def dense(p, step=2.):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; q = np.linspace(0, s[-1], max(int(s[-1] / step), 1) + 1); return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def bridges(far=90., least=12.):
    """Every bridge for cars, trains or walkers that comes within `far` metres of a driven road, whole, as points: with only the 40 m round the roads Grafton Bridge ended in the air."""
    import json; from pyproj import Transformer; T = Transformer.from_crs(4326, 2193, always_xy=True); N = cKDTree(np.vstack([dense(w['p'], 5.) for w in pickle.load(open(DATA / 'net.pkl', 'rb'))])); out = []
    for w in json.load(open(DATA / 'osm/roads.json', encoding='utf8'))['elements']:
        t = w.get('tags', {})
        if w['type'] != 'way' or t.get('bridge', 'no') == 'no' or not (t.get('highway') or t.get('railway')): continue
        x, y = T.transform([q['lon'] for q in w['geometry']], [q['lat'] for q in w['geometry']]); p = dense(np.c_[np.array(x) - OX, np.array(y) - OY], 3.)
        if 3. * len(p) >= least and N.query(p)[0].min() < far: out.append(p)
    return np.vstack(out)


def one(f):
    t = cKDTree(np.vstack([dense(w['p'], 5.) for w in pickle.load(open(DATA / 'net.pkl', 'rb'))])); l = laspy.read(f); k = np.asarray(l.classification); m = (k == 2) | (k == 17); p = np.c_[np.asarray(l.x)[m] - OX, np.asarray(l.y)[m] - OY]
    n = t.query(p, distance_upper_bound=NEAR)[0] < NEAR; b = (k[m] == 17) & ~n; n[b] = cKDTree(BR).query(p[b], distance_upper_bound=14.)[0] < 14.; return p[n].astype('f4'), np.asarray(l.z)[m][n].astype('f4'), np.asarray(l.intensity)[m][n], k[m][n].astype('u1')


BR = None
def start(b): global BR; BR = b


@functools.cache
def sheets(): return [rasterio.open(f) for f in sorted(glob.glob(str(DATA / 'photo/*.tiff')))]


def photo(x0, y0, x1, y1, res=.15):
    """Aerial photo of a box in local metres, north up, RGB."""
    w, h = int(round((x1 - x0) / res)), int(round((y1 - y0) / res)); im = np.zeros((h, w, 3), 'u1')
    for s in sheets():
        b = s.bounds; a, c, d, e = max(b.left - OX, x0), max(b.bottom - OY, y0), min(b.right - OX, x1), min(b.top - OY, y1)
        if a >= d or c >= e: continue
        i0, i1, j0, j1 = round((a - x0) / res), round((d - x0) / res), round((y1 - e) / res), round((y1 - c) / res)
        if i1 > i0 and j1 > j0: im[j0:j1, i0:i1] = np.moveaxis(s.read(window=from_bounds(a + OX, c + OY, d + OX, e + OY, s.transform), out_shape=(3, j1 - j0, i1 - i0), resampling=rasterio.enums.Resampling.average), 0, 2)
    return im


if __name__ == '__main__':
    with ProcessPoolExecutor(6, initializer=start, initargs=(bridges(),)) as ex: R = list(ex.map(one, sorted(glob.glob(str(DATA / 'laz/*.laz')))))
    p, z, i, k = (np.concatenate(a) for a in zip(*R)); np.savez(DATA / 'points.npz', p=p, z=z, i=i, k=k); print(len(z), 'points,', (k == 17).sum(), 'on bridge decks')
