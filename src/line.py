"""The computer drivers' line between the walls that really stand there. The width of a road says nothing about the end of a wall where it splits: in the first race (31 Dec 2026) three of eleven cars drove into one.
room(): how far it is to the first solid thing on each side. ease(): a smooth line that is in its own lanes long before a split, and side limits that close in as early."""
import numpy as np
from scipy.sparse import diags, identity, vstack, block_diag, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.ndimage import grey_closing, maximum_filter1d, minimum_filter1d
from scipy.spatial import cKDTree
GAP, HOLD, SLOPE, OPEN, KEEP, STIFF, SOFT = .8, 70., .035, .12, 2.4, 2e-5, 60.    # metres: free beside a wall; full narrowness this far before it; closing in per metre before that; opening per metre after; line to edge; how hard it is held to that (less: rounder); how far ahead the line swings
NARROW, ONE, LONG, LEAST = 11., 1.7, .012, 1.4                        # metres: a road under this width is driven in single file; limit on each side there; how slowly the limits close in on it, per metre; never less than this, or the game's cars do not fit


def frame(p): t = np.roll(p, -1, 0) - np.roll(p, 1, 0); t /= np.hypot(*t.T)[:, None]; return t, np.c_[-t[:, 1], t[:, 0]]


def room(p, z, x, S, far=16.):
    """Left and right, to points S of solid faces between .2 and 1.7 m over the road; x: rise of the road per metre to the left."""
    t, N = frame(p); T = cKDTree(p); S = S[T.query(S[:, :2])[0] < far]; nb = T.query_ball_point(S[:, :2], far); k = np.repeat(np.arange(len(S)), [len(q) for q in nb]); i = np.fromiter((v for q in nb for v in q), int, len(k)); e = S[k, :2] - p[i]; u, v = (e * t[i]).sum(1), (e * N[i]).sum(1); h = S[k, 2] - z[i] - x[i] * v; ok = (np.abs(u) < 1.2) & (h > .2) & (h < 1.7); L, R = np.full(len(p), 99.), np.full(len(p), 99.)
    a = ok & (v > 0); np.minimum.at(L, i[a], v[a]); a = ok & (v <= 0); np.minimum.at(R, i[a], -v[a]); return L, R


def bend(p, lo, hi, middle=None):
    """The least bent closed line p + N * o with lo <= o <= hi, drawn to the middle where nothing else matters. middle: this share of the width stays free on each side."""
    n = len(p); _, N = frame(p); lo0, hi0 = lo + .3, hi - .3; ds = np.hypot(*(p - np.roll(p, 1, 0)).T).mean(); D = (diags([1., -2., 1., 1., 1.], [-1, 0, 1, n - 1, 1 - n], (n, n)) / ds ** 2).tocsr(); A = vstack([D @ diags(N[:, 0]), D @ diags(N[:, 1])]).tocsr(); b = -np.r_[D @ p[:, 0], D @ p[:, 1]]; mid = (lo + hi) / 2; keep = (hi - lo) * middle if middle else np.minimum(KEEP, (hi - lo) / 2); lo, hi = lo + keep, hi - keep; w0 = SOFT ** -4.; w, aim = np.full(n, w0), mid.copy(); st = np.full(n, STIFF); Q, c = A.T @ A, A.T @ b
    for _ in range(60):
        o = spsolve((Q + diags(w)).tocsc(), c + w * aim); out = (o < lo - .02) | (o > hi + .02) | (w > w0) & ((o <= lo + .02) | (o >= hi - .02)); st = np.where((o < lo - .5) | (o > hi + .5), np.minimum(st * 2, .02), st); w = np.where(out, st, w0); aim = np.where(out, np.where(o < mid, lo, hi), mid)
    return np.clip(o, np.minimum(lo0, mid), np.maximum(hi0, mid))


def widths(half, ds): return grey_closing(half, int(60 / ds), mode='wrap')         # a dip shorter than 60 m is the width of a road that crosses here


def slow(p):
    """Where the line bends so much that nobody is fast: 40 m round every bend under 60 m radius."""
    a, c = np.roll(p, 4, 0), np.roll(p, -4, 0); cr = (p - a)[:, 0] * (c - p)[:, 1] - (p - a)[:, 1] * (c - p)[:, 0]; k = 2 * np.abs(cr) / np.maximum(np.hypot(*(p - a).T) * np.hypot(*(c - p).T) * np.hypot(*(c - a).T), 1e-9); return maximum_filter1d((k > 1 / 60.).astype(int), 41, mode='wrap') > 0


def early(L, ds, slope=None, calm=None):
    """Side limit L, seen from before: narrow HOLD metres ahead of the narrow place and closing in evenly up to there; opening evenly after it. calm: where cars are slow, limits may follow the walls closely."""
    v = np.tile(L, 3); m = int(HOLD / ds); w = minimum_filter1d(v, m + 1, origin=-(m // 2), mode='nearest'); sl = np.full(len(v), slope or SLOPE)
    if calm is not None: c = np.tile(calm, 3); v = np.where(c, v, w); sl = np.where(c, .25, sl)
    else: v = w
    for i in range(len(v) - 2, -1, -1): v[i] = min(v[i], v[i + 1] + sl[i] * ds)
    for i in range(1, len(v)): v[i] = min(v[i], v[i - 1] + OPEN * ds)
    return v[len(L):2 * len(L)]


def ease(p, z, x, half, S):
    """New line in the middle of the room there is, and its left and right limits. The game spreads cars that run side by side out to the limits, so on narrow roads they leave room for one."""
    ds = np.hypot(*(p - np.roll(p, 1, 0)).T).mean(); half = widths(half, ds); a, b = room(p, z, x, S); L, R = np.minimum(half, a - GAP), np.minimum(half, b - GAP); bad = L + R < 2.4; print(f'   driving line: a wall takes room from the seal on {((L < half - .1) | (R < half - .1)).sum() * ds:.0f} m; narrowest {(L + R).min():.1f} m; under 2.4 m at', p[bad][::10].round().tolist())
    one = np.where(L + R < NARROW, ONE, 99.); o = bend(p, -R, L); _, N = frame(p); q = p + N * o[:, None]; c = slow(q); L, R = early(L - o, ds, calm=c), early(R + o, ds, calm=c); o = bend(q, -R, L, .42); _, N = frame(q); q = q + N * o[:, None]; L, R = L - o, R + o; a, b = room(q, z, x, S)                    # once more from the finished line: a corner of a wall can lie between two directions
    one = early(one, ds, LONG); L, R = np.minimum(L, early(a - GAP, ds, calm=c)), np.minimum(R, early(b - GAP, ds, calm=c)); return q, np.maximum(np.minimum(L, one), np.minimum(LEAST, a - .5)), np.maximum(np.minimum(R, one), np.minimum(LEAST, b - .5))


def mend(p, z, x, half, S, taken):
    """What a car would run into along the line's edges: gaps in the walls (up to 40 m), and places where a wall steps in. Gives lines for barriers: straight across a gap, slanting 1 in 12 up to a step. taken(p, z): inside a lane of another road; own=True: of any road, or a barrier would cut the inside of a corner."""
    ds = np.hypot(*(p - np.roll(p, 1, 0)).T).mean(); n = len(p); _, N = frame(p); half = widths(half, ds); out = []
    for sd, a in zip((1, -1), room(p, z, x, S)):
        a = np.minimum(a, 30.); shut = a < half + 1.7; i0 = int(np.flatnonzero(shut)[0]); at = lambda i: i % n; free = lambda i, o, **k: not taken(p[i] + N[i] * (sd * (o + .1))[:, None], z[i] + x[i] * sd * o, **k).any(); pt = lambda i, o: np.c_[p[i] + N[i] * (sd * (o + .3))[:, None], z[i] + x[i] * sd * (o + .3)]; j = i0
        while j < i0 + n:
            if shut[at(j)]: j += 1; continue
            k = j
            while not shut[at(k)]: k += 1
            if (k - j + 1) * ds <= 40. and np.median((a - half)[at(np.arange(j, k))]) > 4.:
                i = at(np.arange(j - 1, k + 1)); o = np.linspace(a[i[0]], a[i[-1]], len(i))
                if free(i, o) and free(i, o, own=True): out.append((pt(i, o), 'gap', sd, j * ds)); a[i] = np.minimum(a[i], o); shut[i] = True
            j = k
        for j in range(n):
            w = at(np.arange(j - 3, j))
            if shut[j] and a[w].min() - a[j] > .45 and a[w].max() < half[j] + 5.:
                k = at(np.arange(j - 30, j + 1)); o = a[j] + (j - np.arange(j - 30, j + 1)) * ds / 12.; go = np.flatnonzero(o >= a[k] - .02); g = go[go < 30]; g = g[-1] if len(g) else 0
                while g > 0 and a[k[g]] - a[j] < .3: g = next((v for v in go[::-1] if v < g), 0)
                if g == 0 and o[0] < a[k[0]] - .02: continue        # no wall outside to start from
                i, q = k[g:], o[g:]
                if len(i) > 2 and free(i, q) and free(i, q, own=True): out.append((pt(i, q), 'step', sd, j * ds)); a[i] = np.minimum(a[i], q)
    return out
