"""Buildings and trees near the roads: python src/town.py -> DATA/town.pkl
Outlines from OpenStreetMap, roof heights from the laser's building points (class 6), trees from its high plants (class 5): one tree for each crown top."""
import glob, json, pickle, urllib.parse, urllib.request
from concurrent.futures import ProcessPoolExecutor
import cv2, laspy, numpy as np
from matplotlib.path import Path
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
from paths import DATA, OX, OY
from points import dense
FAR, TREES = 330., 95.                              # metres from a road: buildings, trees
Q = '[out:json][timeout:180];(way["building"](-36.8860,174.7360,-36.8075,174.7830);relation["building"](-36.8860,174.7360,-36.8075,174.7830);way["man_made"="tower"](-36.8860,174.7360,-36.8075,174.7830););out body geom;'


def fetch():
    f = DATA / 'osm/buildings.json'
    if not f.exists():
        b = urllib.request.urlopen(urllib.request.Request('https://overpass-api.de/api/interpreter', urllib.parse.urlencode(dict(data=Q)).encode(), {'User-Agent': 'track-builder/1.0'}), timeout=200).read(); json.loads(b); f.write_bytes(b)
    return json.loads(f.read_text(encoding='utf8'))['elements']


def one(f):
    """Of one laser file: building points near the roads on a 1 m raster (highest), and crowns."""
    l = laspy.read(f); k = np.asarray(l.classification); m = (k == 6) | (k == 5) | (k == 2); x, y, z, k = np.asarray(l.x)[m] - OX, np.asarray(l.y)[m] - OY, np.asarray(l.z)[m], k[m]; x0, y0 = np.floor(l.header.mins[0] - OX), np.floor(l.header.mins[1] - OY); s = (722, 482); i = ((y - y0).astype(int).clip(0, 721), (x - x0).astype(int).clip(0, 481)); r = np.full(s, -99., 'f4'); b = k == 6; np.maximum.at(r, (i[0][b], i[1][b]), z[b]); v = np.full(s, -99., 'f4'); b = k == 5; np.maximum.at(v, (i[0][b], i[1][b]), z[b]); return int(x0), int(y0), r, v


if __name__ == '__main__':
    T = Transformer.from_crs(4326, 2193, always_xy=True); N = pickle.load(open(DATA / 'net.pkl', 'rb')); t = cKDTree(np.vstack([dense(w['p'], 5.) for w in N])); B = []
    for e in fetch():
        rings = [e['geometry']] if e['type'] == 'way' else [m['geometry'] for m in e.get('members', []) if m.get('role') == 'outer' and 'geometry' in m]
        for g in rings:
            x, y = T.transform([q['lon'] for q in g], [q['lat'] for q in g]); p = np.c_[np.array(x) - OX, np.array(y) - OY]
            if len(p) > 3 and t.query(p)[0].min() < FAR: B.append(dict(id=e['id'], p=p[:-1] if np.allclose(p[0], p[-1]) else p, tags=e.get('tags', {})))
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(one, sorted(glob.glob(str(DATA / 'laz/*.laz')))))
    x0, y0 = min(r[0] for r in R), min(r[1] for r in R); w, h = max(r[0] for r in R) + 482 - x0, max(r[1] for r in R) + 722 - y0; roof, veg = np.full((h, w), -99., 'f4'), np.full((h, w), -99., 'f4')
    for a, b, r, v in R: s = np.s_[b - y0:b - y0 + 722, a - x0:a - x0 + 482]; roof[s] = np.maximum(roof[s], r); veg[s] = np.maximum(veg[s], v)
    n = 0
    for b in B:
        lo, hi = np.floor(b['p'].min(0)).astype(int), np.ceil(b['p'].max(0)).astype(int); m = np.zeros((hi[1] - lo[1] + 1, hi[0] - lo[0] + 1), 'u1'); cv2.fillPoly(m, [np.round(b['p'] - lo).astype('i4')], 1); y, x = np.nonzero(m); y, x = y + lo[1] - y0, x + lo[0] - x0; k = (y >= 0) & (y < h) & (x >= 0) & (x < w); z = roof[y[k], x[k]]; z = z[z > -50]; b['z'] = float(np.percentile(z, 75)) if len(z) > 5 else None; b['top'] = float(np.percentile(z, 97)) if len(z) > 5 else None; n += b['z'] is not None
    L = np.load(DATA / 'layers.npz')['G0'] if (DATA / 'layers.npz').exists() else None; from layers import X0, Y0, NX, NY
    ys, xs = np.mgrid[0:h, 0:w]; gy, gx = np.clip(ys + y0 - Y0, 0, NY - 1), np.clip(xs + x0 - X0, 0, NX - 1); up = np.where(veg > -50, veg - L[gy, gx], 0).clip(0, 40); s = gaussian_filter(up, 1.); top = (s == maximum_filter(s, 7)) & (s > 2.2); ty, tx = np.nonzero(top); p = np.c_[tx + x0 + .5, ty + y0 + .5]; d = t.query(p)[0]; k = d < TREES; p, hh = p[k], up[ty, tx][k]
    pickle.dump(dict(buildings=B, trees=np.c_[p, hh]), open(DATA / 'town.pkl', 'wb')); print(len(B), 'buildings,', n, 'with a surveyed roof;', len(p), 'trees, typical height', round(float(np.median(hh)), 1), 'm; tallest roofs', sorted([(round(b['top']), b['tags'].get('name', '')) for b in B if b['top']], reverse=True)[:8])
