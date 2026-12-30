"""Rays straight down on the finished faces: shared by the build (holes()) and the check."""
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
