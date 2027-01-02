"""What is where: roads, surfaces and pictures, shared by the builder and the checks."""
import functools, pickle, sys
import cv2, numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from paths import DATA
from layers import X0, Y0, NX, NY, PADS, PITS, LOT, SEA, where
from roads import LANE, STEP, STREET
from points import photo
R = pickle.load(open(DATA / 'roads2.pkl', 'rb')); N = pickle.load(open(DATA / 'net.pkl', 'rb')); D = [d for d in pickle.load(open(DATA / 'decks.pkl', 'rb')) if d['m'].any()]; _z = np.load(DATA / 'layers.npz'); G, ROAD, UNDER, G0 = (_z[k] for k in ('G', 'road', 'under', 'G0'))
BIG = ('motorway', 'motorway_link')
cat = lambda f: np.concatenate([f(r) for r in R])
SC, SH, SX, SW, ST, SN, SL = (cat(lambda r, k=k: r[k]) for k in ('c', 'h', 'x', 'w', 't', 'n', 'lev')); SR = np.concatenate([[i] * len(r['c']) for i, r in enumerate(R)]); SG = cat(lambda r: np.gradient(r['h'], STEP)); SI = cat(lambda r: np.arange(len(r['c']))); SLAN = cat(lambda r: np.array([N[o]['lanes'] for o in r['own']])); SKIND = cat(lambda r: np.array([N[o]['kind'] in BIG for o in r['own']])); TREE = cKDTree(SC)
RANK = SLAN * 1000 + SKIND * 10000 - SR                # who keeps its paint where two roads run into one another


def seal(r):
    """Width of the lanes alone at every station."""
    w = np.array([N[o]['lanes'] * LANE.get(N[o]['kind'], STREET) for o in r['own']], float); from scipy.ndimage import gaussian_filter1d as G1; return G1(w, 6., mode='nearest')


SLW = cat(seal)


def turnland():
    """1 where the ground belongs to a made-up turnaround: the photo shows the real motorway there, lines and all."""
    f = DATA / 'turnland.npy'; src = DATA / 'roads2.pkl'
    if not f.exists() or f.stat().st_mtime < src.stat().st_mtime:
        t = cat(lambda r: np.array([N[o]['name'].startswith('Turn') for o in r['own']])); m = np.ones((NY, NX), 'u1'); c = np.round(SC[t] - (X0, Y0)).astype(int); c = c[((c >= 0) & (c < (NX, NY))).all(1)]; m[c[:, 1], c[:, 0]] = 0; d = cv2.distanceTransform(m, cv2.DIST_L2, 5); np.save(f, np.clip((62 - d) / 14, 0, 1).astype('f4'))
    return np.load(f)


TURNLAND = turnland(); WET = cv2.morphologyEx((np.abs(G0 - SEA) < .015).astype('u1'), cv2.MORPH_OPEN, np.ones((9, 9), 'u1'))                # the harbour


def within(p, z, margin=0., skip=None, lanes=False, rank=None, k=28, flat=.8, only=None):
    """Which points lie on the seal of some road at their own height. margin > 0: that far outside too; skip: road index of each point, not to count; rank: only roads that outrank it."""
    d, j = TREE.query(p, k, distance_upper_bound=13.); ok = np.isfinite(d); j = np.where(ok, j, 0); e = p[:, None] - SC[j]; u, v = (e * ST[j]).sum(2), (e * SN[j]).sum(2); h = SH[j] + SG[j] * u + SX[j] * v; ok &= (np.abs(u) < STEP * .75) & (np.abs(v) < (SLW if lanes else SW)[j] / 2 + margin) & (np.abs(h - z[:, None]) < flat)
    if skip is not None: ok &= SR[j] != np.asarray(skip)[:, None]
    if rank is not None: ok &= RANK[j] > np.asarray(rank)[:, None]
    if only is not None: ok &= only[j]
    return ok.any(1)


def between(p, q): i, j, k = where(R, p, q); return R[i], np.arange(j, k + 1)


def onpad(p, more=0.): return np.any([np.hypot(*(np.atleast_2d(p) - c).T) < r + more for c, r in PADS], 0)


def ground(p): return map_coordinates(G, [p[:, 1] - Y0, p[:, 0] - X0], order=1, mode='nearest')
def deck(d, p): return map_coordinates(d['h'], [p[:, 1] - d['o'][1], p[:, 0] - d['o'][0]], order=1, mode='nearest')


def top(p, z):
    """Height of the built surface nearest to z at p: ground or a deck."""
    b = ground(p); e = np.abs(b - z); b = b.copy()
    for d in D:
        x, y = p[:, 0] - d['o'][0], p[:, 1] - d['o'][1]; H, W = d['m'].shape; m = (x > 0) & (y > 0) & (x < W - 1) & (y < H - 1)
        if not m.any(): continue
        i = np.flatnonzero(m); i = i[d['m'][np.round(y[i]).astype(int), np.round(x[i]).astype(int)]]; h = deck(d, p[i]); k = np.abs(h - z[i]) < e[i] + .03; b[i[k]] = h[k]; e[i[k]] = np.abs(h - z[i])[k]
    return b


@functools.cache
def noise(seed, s=512): q = np.random.default_rng(seed).normal(size=(s, s)).astype('f4'); q = cv2.GaussianBlur(q, (0, 0), 2, borderType=cv2.BORDER_WRAP if 0 else cv2.BORDER_REFLECT); return q / q.std()


def soft(X, Y, size, seed): return cv2.remap(np.tile(noise(seed), (2, 2)), ((X / size) % 512).astype('f4'), ((Y / size) % 512).astype('f4'), cv2.INTER_LINEAR)


def ribbons(x0, y0, n, res, lev, z=None, big=None, grow=0.):
    """Mask of the seal of the roads of one level in a picture whose top left is x0, y0 (north up), soft at the edge."""
    m = np.zeros((n[0], n[1]), 'u1'); s = 16; lo = np.array([x0, y0 - n[0] * res]) - 14; hi = np.array([x0 + n[1] * res, y0]) + 14
    for i, r in enumerate(R):
        k = ((r['c'] > lo) & (r['c'] < hi)).all(1) & np.isin(r['lev'], lev)
        if z is not None: k &= np.abs(z(r['c']) - r['h']) < .9
        if big is not None: k &= np.isin(np.arange(len(k)), np.flatnonzero([(N[o]['kind'] in BIG) == big for o in r['own']]))
        k = np.convolve(k, np.ones(3), 'full')[1:-1] > 0
        for q in np.split(np.flatnonzero(k), np.flatnonzero(np.diff(np.flatnonzero(k)) > 1) + 1):
            if len(q) < 2: continue
            a = r['c'][q] + r['n'][q] * (r['w'][q] / 2 + grow)[:, None]; b = r['c'][q] - r['n'][q] * (r['w'][q] / 2 + grow)[:, None]; P = np.concatenate([np.stack([a[:-1], a[1:], b[1:], b[:-1]], 1)]); P = np.stack([(P[..., 0] - x0) / res, (y0 - P[..., 1]) / res], -1)
            for c in np.round(P * s).astype('i4'): cv2.fillConvexPoly(m, c, 255, cv2.LINE_AA, 4)
    if 0 in lev and z is None:
        for (px, py), pr in PADS: cv2.circle(m, (int(round((px - x0) / res * s)), int(round((y0 - py) / res * s))), int(round((pr + grow) / res * s)), 255, -1, cv2.LINE_AA, 4)
    return m.astype('f4') / 255


def paint(x0, y0, w, h, res, d=None):
    """The look of a surface from above, sRGB: the aerial photo, with every drivable road repainted as clean seal, and what lies under a deck made up."""
    n = (int(round(h / res)), int(round(w / res))); im = photo(x0, y0 - h, x0 + w, y0, res).astype('f4'); none = im.max(2) < 1; X, Y = np.meshgrid(x0 + (np.arange(n[1]) + .5) * res, y0 - (np.arange(n[0]) + .5) * res); im[none] = (92, 100, 74)
    if d is None:                                          # under a deck the photo shows the deck
        c = np.zeros((int(h) + 5, int(w) + 5), 'f4'); a, b = int(np.floor(x0)) - 2, int(np.floor(y0 - h)) - 2
        for q in D: _over(c, a, b, q)
        c = cv2.remap(cv2.dilate(c, np.ones((3, 3))), (X - a).astype('f4'), (Y - b).astype('f4'), cv2.INTER_LINEAR)[..., None]; bare = np.stack([78 + 9 * soft(X, Y, .9, 4), 72 + 8 * soft(X, Y, .9, 4), 62 + 7 * soft(X, Y, .9, 4)], -1); im = im * (1 - c) + bare * c
    if d is None:
        t = cv2.remap(TURNLAND, (X - X0).astype('f4'), (Y - Y0).astype('f4'), cv2.INTER_LINEAR, borderValue=0)[..., None]
        if t.any(): v = 1 + .13 * soft(X, Y, 6., 5) + .09 * soft(X, Y, .5, 6); im = im * (1 - t) + np.stack([88 * v, 98 * v, 58 * v], -1) * t
    if d is None:                                          # water: the photo has boats' wakes, glare and sheet edges in it
        t = cv2.remap(WET.astype('f4'), (X - X0).astype('f4'), (Y - Y0).astype('f4'), cv2.INTER_LINEAR, borderValue=1)[..., None]
        if t.any(): v = 1 + .06 * soft(X, Y, 9., 14) + .04 * soft(X, Y, .8, 15); im = im * (1 - t) + np.stack([46 * v, 74 * v, 78 * v], -1) * t
    m = ribbons(x0, y0, n, res, (0,) if d is None else (0, 1), (lambda p: deck(d, p)) if d is not None else None, grow=.75)
    if d is None and m.any(): q_ = int(3.2 / res) | 1; m = np.maximum(m, cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (q_, q_))))          # the point between two roads that part is seal too, not a smear of photo
    if m.any():                                            # new seal: dark, with the slow light and dark of the photo and the marks of traffic
        g = im.mean(2); s = 2.5 / res; b = cv2.GaussianBlur(np.minimum(g, 110) * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3); f = (b / 66).clip(.88, 1.14); v = 63 * f * (1 + .035 * soft(X, Y, 1.7, 1) + .03 * soft(X, Y, .28, 2)) ; f_, red = worn(X, Y, res, d, m); v = v * f_; road = np.stack([v * (1. - .02 * red), v * (1 - .11 * red), v * (.99 - .17 * red)], -1); im = im * (1 - m[..., None]) + road * m[..., None]
    return im.clip(0, 255).astype('u1')


def worn(X, Y, res, d, m):
    """What traffic and road crews leave: an oily strip down the middle of a lane, wheel tracks, patches with tarred edges, seams between lanes, joints across decks, tar over cracks, black rubber on the turnarounds. Places are made up."""
    st = max(int(round(.5 / res)), 1); xs, ys = X[::st, ::st], Y[::st, ::st]; q = np.c_[xs.ravel(), ys.ravel()].astype(float); mm = m[::st, ::st].ravel() > 0; j = np.zeros(len(q), int)
    if not mm.any(): return np.ones(X.shape, 'f4'), np.zeros(X.shape, 'f4')
    dd, jj = TREE.query(q[mm], 10); lv = SL[jj]; ln = np.zeros(len(q), 'f4'); bad = (np.abs(((q[mm][:, None] - SC[jj]) * SN[jj]).sum(2)) > SW[jj] / 2 + 1.) | ((lv != 0) if d is None else (np.abs(deck(d, SC[jj].reshape(-1, 2)).reshape(jj.shape) - SH[jj]) > 1.)); j[mm] = jj[np.arange(len(jj)), np.argmin(np.where(bad, 1e6, 0) - RANK[jj] * 10. + dd, 1)]; J = cv2.resize(j.reshape(xs.shape).astype('f4'), (X.shape[1], X.shape[0]), interpolation=cv2.INTER_NEAREST).astype(int)
    ln[mm] = (~bad & (np.abs(((q[mm][:, None] - SC[jj]) * SN[jj]).sum(2)) < SLW[jj] / 2 + .1)).sum(1) > 0; ln = cv2.resize(ln.reshape(xs.shape), (X.shape[1], X.shape[0]), interpolation=cv2.INTER_LINEAR)      # inside some road's lanes
    ex, ey = X - SC[J, 0], Y - SC[J, 1]; v = ex * SN[J, 0] + ey * SN[J, 1]; s = SI[J] * STEP + ex * ST[J, 0] + ey * ST[J, 1]; lw = SLW[J] / SLAN[J]; u = (v + SLW[J] / 2) / lw; inl = (u > 0) & (u < SLAN[J]); k = np.floor(u).astype(int); a = (u - k - .5) * lw; r = SR[J]
    h = lambda *w: (np.sin(sum(np.asarray(x) * c for x, c in zip(w, (12.9898, 78.233, 37.719)))) * 43758.5453) % 1.
    f = np.ones(X.shape, 'f4') * (1 + .10 * (h(r, 3) - .5)); f *= np.where(inl, 1 - .11 * np.exp(-(a / .38) ** 2) + .05 * (np.exp(-((np.abs(a) - .82) / .24) ** 2)), 1.07 + .04 * soft(X, Y, .9, 7)) * (1 + .03 * soft(X, Y, 4., 8))
    L = 9. + 22. * h(r, k, 5); c = np.floor(s / 47. + h(r, k)); p0 = (s / 47. + h(r, k) - c) * 47.; has = inl & (h(r, k, c) < .16); e = np.minimum(np.minimum(p0 - 4., 4. + L - p0), lw / 2 - .12 - np.abs(a)); f = np.where(has & (e > 0), f * (.80 + .34 * h(c, k, r)), f); f = np.where(has & (np.abs(e) < .07), f * .62, f)
    seam = inl & (np.abs(a - lw / 2 + .2) < .07) & (soft(X, Y, 9., 9) > -.1); f = np.where(seam, f * .84, f); cr = np.abs(soft(X, Y, 1.1, 11)) < .035; f = np.where(cr & (soft(X, Y, 14., 12) > 1.35), f * .74, f)
    if d is not None: f = np.where((s % 32.) < .16, f * .5, f); f = np.where(np.abs(s % 32. - .4) < .22, f * 1.18, f)
    turn = TURNLAND[np.round(Y - Y0).astype(int).clip(0, NY - 1), np.round(X - X0).astype(int).clip(0, NX - 1)]; tr = np.clip(cv2.remap(np.tile(noise(13), (2, 2)), ((v / .055 + 3 * np.sin(s / 17.)) % 512).astype('f4'), ((s / 9.) % 512).astype('f4'), cv2.INTER_LINEAR) - .8, 0, 1.3)
    out = np.abs(v) - SLW[J] / 2 - .12; stretch = h(r, np.floor(s / 260.), 9) < .62; red = np.clip(out / .15, 0, 1) * SKIND[J] * (ln < .5) * (np.abs(v) < SW[J] / 2 + 1.) * stretch * (d is None) * (turn < .5) * (np.min([np.hypot(X - px, Y - py) - pr for (px, py), pr in PADS[:3]], 0) > 6.); return (f * (1 - .40 * tr * turn)).astype('f4').clip(.4, 1.4), red.astype('f4')        # dull brown shoulders, darker than the lanes, on much of the motorway (two drives of 2 Jan 2027)


def _over(c, a, b, q):
    x, y = q['o'][0] - a, q['o'][1] - b; H, W = q['m'].shape; i0, i1, j0, j1 = max(x, 0), min(x + W, c.shape[1]), max(y, 0), min(y + H, c.shape[0])
    if i1 > i0 and j1 > j0: c[j0:j1, i0:i1] = np.maximum(c[j0:j1, i0:i1], q['m'][j0 - y:j1 - y, i0 - x:i1 - x])
