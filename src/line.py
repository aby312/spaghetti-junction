"""The computer drivers' line between the walls that really stand there. The width of a road says nothing about the end of a wall where it splits: in the first race (31 Dec 2026) three of eleven cars drove into one.
room(): how far it is to the first solid thing on each side. ease(): a smooth line that is in its own lanes long before a split, and side limits that close in as early."""
import numpy as np
from scipy.sparse import diags, identity, vstack, block_diag, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.ndimage import grey_closing
from scipy.spatial import cKDTree
GAP, HOLD, SLOPE, OPEN, KEEP, STIFF, SOFT = .5, 70., .035, .12, 2.4, 2e-5, 60.    # metres: free beside a wall; full narrowness this far before it; closing in per metre before that; opening per metre after; line to edge; how hard it is held to that (less: rounder); how far ahead the line swings


def frame(p): t = np.roll(p, -1, 0) - np.roll(p, 1, 0); t /= np.hypot(*t.T)[:, None]; return t, np.c_[-t[:, 1], t[:, 0]]


def room(p, z, x, S, far=16.):
    """Left and right, to points S of solid faces between .2 and 1.7 m over the road; x: rise of the road per metre to the left."""
    t, N = frame(p); T = cKDTree(p); S = S[T.query(S[:, :2])[0] < far]; nb = T.query_ball_point(S[:, :2], far); k = np.repeat(np.arange(len(S)), [len(q) for q in nb]); i = np.fromiter((v for q in nb for v in q), int, len(k)); e = S[k, :2] - p[i]; u, v = (e * t[i]).sum(1), (e * N[i]).sum(1); h = S[k, 2] - z[i] - x[i] * v; ok = (np.abs(u) < 1.2) & (h > .2) & (h < 1.7); L, R = np.full(len(p), 99.), np.full(len(p), 99.)
    a = ok & (v > 0); np.minimum.at(L, i[a], v[a]); a = ok & (v <= 0); np.minimum.at(R, i[a], -v[a]); return L, R


def bend(p, lo, hi):
    """The least bent closed line p + N * o with lo <= o <= hi, drawn to the middle where nothing else matters."""
    n = len(p); _, N = frame(p); lo0, hi0 = lo + .3, hi - .3; ds = np.hypot(*(p - np.roll(p, 1, 0)).T).mean(); D = (diags([1., -2., 1., 1., 1.], [-1, 0, 1, n - 1, 1 - n], (n, n)) / ds ** 2).tocsr(); A = vstack([D @ diags(N[:, 0]), D @ diags(N[:, 1])]).tocsr(); b = -np.r_[D @ p[:, 0], D @ p[:, 1]]; mid = (lo + hi) / 2; keep = np.minimum(KEEP, (hi - lo) / 2); lo, hi = lo + keep, hi - keep; w0 = SOFT ** -4.; w, aim = np.full(n, w0), mid.copy(); st = np.full(n, STIFF); Q, c = A.T @ A, A.T @ b
    for _ in range(60):
        o = spsolve((Q + diags(w)).tocsc(), c + w * aim); out = (o < lo - .02) | (o > hi + .02) | (w > w0) & ((o <= lo + .02) | (o >= hi - .02)); st = np.where((o < lo - .5) | (o > hi + .5), np.minimum(st * 2, .02), st); w = np.where(out, st, w0); aim = np.where(out, np.where(o < mid, lo, hi), mid)
    return np.clip(o, np.minimum(lo0, mid), np.maximum(hi0, mid))


def early(L, ds):
    """Side limit L, seen from before: narrow HOLD metres ahead of the narrow place and closing in evenly up to there; opening evenly after it."""
    v = np.tile(L, 3); m = int(HOLD / ds)
    from scipy.ndimage import minimum_filter1d
    v = minimum_filter1d(v, m + 1, origin=-(m // 2), mode='nearest')
    for i in range(len(v) - 2, -1, -1): v[i] = min(v[i], v[i + 1] + SLOPE * ds)
    for i in range(1, len(v)): v[i] = min(v[i], v[i - 1] + OPEN * ds)
    return v[len(L):2 * len(L)]


def ease(p, z, x, half, S):
    """New line and its left and right limits."""
    ds = np.hypot(*(p - np.roll(p, 1, 0)).T).mean(); half = grey_closing(half, int(60 / ds), mode='wrap')         # a dip shorter than 60 m is the width of a road that crosses here
    L, R = room(p, z, x, S); L, R = np.minimum(half, L - GAP), np.minimum(half, R - GAP); bad = L + R < 2.4; print(f'   driving line: a wall takes room from the seal on {((L < half - .1) | (R < half - .1)).sum() * ds:.0f} m; narrowest {(L + R).min():.1f} m; under 2.4 m at', p[bad][::10].round().tolist())
    o = bend(p, -R, L); _, N = frame(p); q = p + N * o[:, None]; L, R = early(L - o, ds), early(R + o, ds); o = bend(q, -R, L); _, N = frame(q); q = q + N * o[:, None]; L, R = L - o, R + o; a, b = room(q, z, x, S)                    # once more from the finished line: a corner of a wall can lie between two directions
    return q, np.minimum(L, early(a - GAP, ds)), np.minimum(R, early(b - GAP, ds))
