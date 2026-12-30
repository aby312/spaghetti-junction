"""Slides every motorway and ramp sideways until its lanes lie on the painted ones in the aerial photo: python src/lanes.py -> DATA/shift.pkl, out/lanes.jpg
For each station a cut across the photo, turned into 'how much like a white line'; the lanes of the road laid over it at every offset; the smoothest good path of offsets along the road wins. Where another deck hides the road, only the smoothness counts. Run roads.py before (what is seen) and after (heights on the new line)."""
import pickle, sys
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np
from scipy.ndimage import gaussian_filter1d as G1, map_coordinates, minimum_filter1d
from paths import DATA, OUT
from roads import LANE, STEP
from points import photo
from layers import dem, look
V = np.arange(-17, 17.01, .15); S = np.arange(-3., 3.01, .15); WIDE = (3.35, 3.5, 3.65)


G_ = {}
def DEM():
    if 'g' not in G_: G_['g'] = dem()
    return G_['g']


def cut(c, n, t):
    """Lineness on the grid stations x V."""
    out = np.zeros((len(c), len(V)), 'f4'); step = 60
    for a in range(0, len(c), step):
        q = np.arange(a, min(a + step, len(c))); sub = np.arange(4) * .5; P = c[q][:, None, None] + t[q][:, None, None] * sub[None, :, None, None] + n[q][:, None, None] * V[None, None, :, None]; lo, hi = np.floor(P.reshape(-1, 2).min(0)) - 1, np.ceil(P.reshape(-1, 2).max(0)) + 1; im = photo(*lo, *hi, .15).astype('f4').min(2); x, y = (P[..., 0] - lo[0]) / .15 - .5, (hi[1] - P[..., 1]) / .15 - .5; g = map_coordinates(im, [y, x], order=1, mode='nearest'); h = g.shape; g = g.reshape(-1, len(V)); b = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((1, 7))); l = np.clip(g - b, 0, 60); l *= g > 1; out[q] = l.reshape(h).mean(1)
    return out


def one(a):
    i, r, pieces = a; big = np.array([p[0] for p in pieces]); lan = np.array([p[1] for p in pieces]); n = len(lan)
    if not big.any(): return i, np.zeros(n), np.zeros(n)
    raw = cut(r['c'], r['n'], r['t']); see = np.convolve(r['ok'].astype(float), np.ones(3) / 3, 'full')[1:-1] > .9; raw = np.clip(raw - np.median(raw, axis=1, keepdims=True), 0, 16); wide = np.maximum(np.maximum(raw, np.roll(raw, 1, 1)), np.roll(raw, -1, 1)); solid = G1(minimum_filter1d(G1(wide, .8, axis=0), 7, axis=0), 3., axis=0); dash = np.clip(G1(wide, 4., axis=0) - solid, 0, 8); solid *= (see & big)[:, None]; dash *= (see & big)[:, None]; C = np.zeros((n, len(S)))
    for k in np.unique(lan):
        m = lan == k; best = None
        for w in WIDE:
            o = (np.arange(k + 1) - k / 2) * w; j = (S[:, None] + o - V[0]) / .15; j0 = np.round(j).astype(int); ok = (j0 >= 1) & (j0 < len(V) - 1); j0 = j0.clip(1, len(V) - 2); a_, b_ = solid[m][:, j0] * ok, dash[m][:, j0] * ok; e = (a_[:, :, 0] + a_[:, :, -1]) * .5 + (b_[:, :, 1:-1].mean(2) * 1.2 - a_[:, :, 1:-1].mean(2) * .5 if k > 1 else 0); best = e if best is None else np.maximum(best, e)
        C[m] = best
    # the land's own height says where the seal ends: another carriageway beside it lies higher or lower
    z = look(DEM(), (r['c'][:, None] + r['n'][:, None] * V[None, :, None]).reshape(-1, 2)).reshape(n, -1) - r['h'][:, None] - r['x'][:, None] * V; mid = np.abs(z[:, np.abs(V) < 2]).max(1) < .35; off = (np.abs(z) > .32) & mid[:, None] & big[:, None]; off = G1(off.astype(float), 2., axis=0)
    for k in np.unique(lan): m = lan == k; f = np.abs(V[None] - S[:, None]) < k * 1.75 - .4; C[m] -= 14 * (off[m] @ f.T) / f.sum(1)
    cost = -C + .30 * S ** 2; D = np.abs(S[:, None] - S[None]); step = np.where(D < .5, 14. * D, 1e6); acc, back = np.zeros_like(cost), np.zeros(cost.shape, int); acc[0] = cost[0]
    for k in range(1, n): q = acc[k - 1][None] + step; back[k] = q.argmin(1); acc[k] = q.min(1) + cost[k]
    s = np.zeros(n, int); s[-1] = acc[-1].argmin()
    for k in range(n - 1, 0, -1): s[k - 1] = back[k][s[k]]
    v = S[s] * big; return i, G1(v, 4., mode='nearest'), C[np.arange(n), s]


if __name__ == '__main__':
    R = pickle.load(open(DATA / 'roads.pkl', 'rb')); N = pickle.load(open(DATA / 'net.pkl', 'rb')); old = pickle.load(open(DATA / 'shift.pkl', 'rb')) if (DATA / 'shift.pkl').exists() and '--again' in sys.argv else None
    J = [(i, {k: r[k] for k in ('c', 'n', 't', 'ok', 'h', 'x')}, [(N[o]['kind'] in LANE and not N[o]['name'].startswith('Turn'), N[o]['lanes']) for o in r['own']]) for i, r in enumerate(R)]
    with ProcessPoolExecutor(6) as ex: O = sorted(ex.map(one, J), key=lambda q: q[0])
    pickle.dump({tuple(R[i]['pieces']): s for i, s, _ in O}, open(DATA / 'shift.pkl', 'wb')); a = np.concatenate([s[np.array([p[0] for p in j[2]])] for (_, s, _), j in zip(O, J)]); print('moved sideways: typically', round(float(np.median(np.abs(a))), 2), 'm, over 1 m on', round(float((np.abs(a) > 1).mean() * 100)), '%, over 3 m on', round(float((np.abs(a) > 3).mean() * 100)), '%')
