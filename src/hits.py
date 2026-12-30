"""Rays straight down on the finished faces, and edges a car can fall off: shared by the build and the check."""
import numba as nb, numpy as np


@nb.njit(cache=True)
def bins(T, x0, y0, c, nx, ny, fill, start, out):
    n = 0
    for t in range(len(T)):
        a, b = T[t, :, 0], T[t, :, 1]; i0, i1, j0, j1 = int((a.min() - x0) / c), int((a.max() - x0) / c), int((b.min() - y0) / c), int((b.max() - y0) / c)
        for j in range(max(j0, 0), min(j1, ny - 1) + 1):
            for i in range(max(i0, 0), min(i1, nx - 1) + 1):
                k = j * nx + i
                if fill: out[start[k]] = t; start[k] += 1
                else: start[k + 1] += 1
                n += 1
    return n


@nb.njit(cache=True, parallel=True)
def cast(T, x0, y0, c, nx, ny, start, idx, P, lo, hi, best):
    """best: 0 = surface nearest to P's own height; 1 = lowest thing between P.z + lo and P.z + hi."""
    out = np.full(len(P), np.nan)
    for q in nb.prange(len(P)):
        x, y, z = P[q]; i, j = int((x - x0) / c), int((y - y0) / c)
        if i < 0 or j < 0 or i >= nx or j >= ny: continue
        k = j * nx + i; e = 1e9
        for s in range(start[k], start[k + 1]):
            t = T[idx[s]]; ax, ay = t[0, 0], t[0, 1]; d = (t[1, 0] - ax) * (t[2, 1] - ay) - (t[2, 0] - ax) * (t[1, 1] - ay)
            if abs(d) < 1e-9: continue
            u = ((x - ax) * (t[2, 1] - ay) - (t[2, 0] - ax) * (y - ay)) / d; v = ((t[1, 0] - ax) * (y - ay) - (x - ax) * (t[1, 1] - ay)) / d
            if u < -1e-5 or v < -1e-5 or u + v > 1.00001: continue
            h = t[0, 2] + u * (t[1, 2] - t[0, 2]) + v * (t[2, 2] - t[0, 2]) - z
            if h < lo or h > hi: continue
            w = abs(h) if best == 0 else h
            if w < e: e = w; out[q] = h
    return out


class Hit:
    def __init__(s, T, c=4.):
        s.T, s.c = T.astype('f8'), c; s.x0, s.y0 = T[:, :, 0].min() - 1, T[:, :, 1].min() - 1; s.nx, s.ny = int((T[:, :, 0].max() - s.x0) / c) + 2, int((T[:, :, 1].max() - s.y0) / c) + 2; st = np.zeros(s.nx * s.ny + 1, np.int64); n = bins(s.T, s.x0, s.y0, c, s.nx, s.ny, False, st, np.zeros(0, np.int64)); st = np.cumsum(st); s.idx = np.zeros(n, np.int64); bins(s.T, s.x0, s.y0, c, s.nx, s.ny, True, st[:-1].copy(), s.idx); s.start = st
    def __call__(s, P, lo, hi, best=0): return cast(s.T, s.x0, s.y0, s.c, s.nx, s.ny, s.start, s.idx, P.astype('f8'), lo, hi, best)


def solid_points(T, step=.35):
    """Points all over a set of faces, close enough together that a car cannot pass between them."""
    e = np.stack([np.linalg.norm(T[:, (i + 1) % 3] - T[:, i], axis=1) for i in range(3)], 1).max(1); n = np.clip(np.ceil(e / step), 1, 60).astype(int); W = []
    for k in np.unique(n): u, v = np.mgrid[0:k + 1, 0:k + 1].reshape(2, -1) / k; q = u + v <= 1.0001; u, v = u[q][:, None], v[q][:, None]; t = T[n == k]; W.append((t[:, None, 0] * (1 - u - v) + t[:, None, 1] * u + t[:, None, 2] * v).reshape(-1, 3))
    return np.concatenate(W)


def open_edges(R, H, W, step, drop=1.4, reach=2.4):
    """Per road and side: the stations where the ground falls by more than `drop` within `reach` of the seal before a wall stands in the way. H: Hit on the ground faces; W: solid_points of the walls."""
    from scipy.spatial import cKDTree
    K = cKDTree(W * (1, 1, .8)); off = np.arange(-.6, reach + .01, .3); out = {}
    for i, r in enumerate(R):
        for sd in (1, -1):
            o = r['w'][:, None] / 2 + off; P = np.concatenate([r['c'][:, None] + sd * r['n'][:, None] * o[..., None], np.repeat((r['h'] + r['x'] * sd * r['w'] / 2)[:, None, None], len(off), 1)], 2); q = P.reshape(-1, 3); fall = np.isnan(H(q, -drop, 1.2)); some = fall.reshape(len(o), -1).any(1); wall = np.zeros(len(q), bool)
            if not some.any(): continue
            k = np.repeat(some, len(off))
            for up in (.25, .5, .8): wall[k] |= K.query((q[k] + (0, 0, up)) * (1, 1, .8), distance_upper_bound=.36)[0] < .36
            F, B = fall.reshape(len(o), -1), wall.reshape(len(o), -1); a = np.where(F.any(1), F.argmax(1), 999); b = np.where(B.any(1), B.argmax(1), 999); out[i, sd] = (a < 999) & (b > a)
    return out
