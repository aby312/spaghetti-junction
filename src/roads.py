"""Every road as a smooth line with its height and cross fall on the right level: python src/roads.py -> DATA/roads.pkl
Pieces are chained into long roads (straightest way on at each junction). At every 2 m the laser gives one or more heights (ground, deck, deck above that); the cheapest path through them that no steeper road than MAXG would need is the road. Gaps under other decks are bridged from both sides."""
import collections, pickle, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d as G1
from scipy.spatial import cKDTree
from paths import DATA
from points import dense
STEP, MAXG, SKIP, HILL = 2., .13, 75, .26                     # metres, steepest road, stations a gap may be long, steepest street round the universities
LANE = dict(motorway=3.5, motorway_link=3.6); PAD = dict(motorway=3.2, motorway_link=2.)     # width of a lane; seal outside the lanes, both sides together


STREET = 3.05                                      # a city lane
def width(w): return w['lanes'] * LANE.get(w['kind'], STREET) + PAD.get(w['kind'], .8)


def seal_width(N, r): return G1(np.array([N[o]['lanes'] * LANE.get(N[o]['kind'], STREET) for o in r['own']], float), 6., mode='nearest')     # the lanes alone


def chain(N):
    """Join pieces end to end while the way on is within 35 degrees and nobody else took it; the widest roads choose first."""
    d = lambda a, b: (b - a) / max(np.hypot(*(b - a)), 1e-9); used, nxt, prv = set(), {}, {}; starts = {}
    for i, w in enumerate(N): starts.setdefault(w['n'][0], []).append(i)
    for i in sorted(range(len(N)), key=lambda i: (N[i]['kind'] != 'motorway', N[i]['kind'] != 'motorway_link', -N[i]['lanes'])):
        t = d(N[i]['p'][-2], N[i]['p'][-1]); c = [(float(t @ d(N[j]['p'][0], N[j]['p'][1])) + .02 * (N[j]['kind'] == N[i]['kind']) + .01 * (N[j]['lanes'] == N[i]['lanes']), j) for j in starts.get(N[i]['n'][-1], []) if j not in prv and j != i]
        if c and max(c)[0] > .82: j = max(c)[1]; nxt[i] = j; prv[j] = i
    out = []
    for i in list(range(len(N))):
        if i in used or (i in prv): continue
        k = [i]; used.add(i)
        while k[-1] in nxt and nxt[k[-1]] not in used: k.append(nxt[k[-1]]); used.add(k[-1])
        out.append(k)
    for i in range(len(N)):                        # rings
        if i not in used:
            k = [i]; used.add(i)
            while k[-1] in nxt and nxt[k[-1]] not in used: k.append(nxt[k[-1]]); used.add(k[-1])
            out.append(k)
    return out


def line(N, K):
    p = [N[K[0]]['p']] + [N[k]['p'][1:] for k in K[1:]]; own = np.concatenate([[K[0]] * len(p[0])] + [[k] * len(q) for k, q in zip(K[1:], p[1:])]); p = np.vstack(p); keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > .05]; p, own = p[keep], own[keep]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; n = max(int(round(s[-1] / STEP)), 3); q = np.linspace(0, s[-1], n + 1); o = own[np.searchsorted(s, q - 1e-6).clip(0, len(s) - 1)]
    c = np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]; e0, e1 = c[0].copy(), c[-1].copy()
    m = 12; a = np.vstack([2 * c[0] - c[min(m, n):0:-1], c, 2 * c[-1] - c[-2:-min(m, n) - 2:-1]]); a = G1(a, 4., axis=0); c = a[min(m, n):min(m, n) + n + 1]; c[0], c[-1] = e0, e1; return c, o


def clusters(z):
    z = np.sort(z); k = np.flatnonzero(np.diff(z) > .5) + 1; return [q for q in np.split(z, k) if len(q) >= 3]


def track(c, own, N, T, z, k, tied):
    """Height of the line at every station: (z, class), nan where no laser point lies on it."""
    n = len(c); C = []; open_ = np.cumsum([not N[o]['tunnel'] for o in own])
    for i, idx in enumerate(T.query_ball_point(c, 1.5)):
        idx = np.array(idx, int); w = N[own[i]]; e = []
        if len(idx) and not w['tunnel']:
            for q in clusters(z[idx]):
                m = np.abs(z[idx] - np.median(q)) < .4; kind = 17 if (k[idx][m] == 17).mean() > .5 else 2; e.append((float(np.median(q)), kind, .2 * ((kind == 17) != w['bridge'])))
        if len(e) == 1 and e[0][1] == 2 and tied[i]: e = [(e[0][0], 2, -20.)]        # bare ground at a junction: the road must be there
        C.append(e)
    best, back = [np.array([e[2] + .5 * i for e in C[i]]) for i in range(n)], [[None] * len(C[i]) for i in range(n)]
    low = np.full(n + 1, np.inf)                    # cheapest path that ends anywhere up to here
    for i in range(n):
        for a, (za, ka, ca) in enumerate(C[i]):
            skipcost = 0.
            for j in range(i - 1, -1, -1):
                if open_[i] - open_[j] > SKIP: break
                for b, (zb, kb, cb) in enumerate(C[j]):
                    g = abs(za - zb) / ((i - j) * STEP)
                    if g < (HILL if N[own[i]]['uni'] else MAXG) or abs(za - zb) < .15:
                        v = best[j][b] + ca + skipcost + .4 * g + 6 * max(g - .07, 0) * (i - j)
                        if v < best[i][a]: best[i][a] = v; back[i][a] = (j, b)
                if best[i][a] < low[j] + skipcost: break                                  # nothing further back can be cheaper
                skipcost += 0. if N[own[j]]['tunnel'] else .5
        low[i] = min(low[i - 1], best[i].min() if len(best[i]) else np.inf)
    end = [(best[i][a] + .5 * (n - 1 - i), i, a) for i in range(n) for a in range(len(C[i]))]
    zz, kk = np.full(n, np.nan), np.zeros(n, int)
    if end:
        _, i, a = min(end)
        while True:
            zz[i], kk[i] = C[i][a][0], C[i][a][1]
            if back[i][a] is None: break
            i, a = back[i][a]
    return zz, kk


def fit(c, zz, W, T, z):
    """Height and cross fall (rise per metre to the left) by a plane through the laser points of the lanes, 9 m either way; robust, so cars and kerbs drop out."""
    n = len(c); t = np.gradient(c, axis=0); t /= np.hypot(*t.T)[:, None]; nn = np.c_[-t[:, 1], t[:, 0]]; ok = np.isfinite(zz); s = np.arange(n) * STEP; z0 = np.interp(s, s[ok], zz[ok]); H, X, Q = z0.copy(), np.full(n, np.nan), np.full(n, np.nan); g = np.gradient(G1(z0, 3), STEP)
    for i in np.flatnonzero(ok):
        q = np.array(T.query_ball_point(c[i], max(W[i] / 2, 9.)), int); d = np.c_[T.data[q] - c[i]]; u, v = d @ t[i], d @ nn[i]; m = (np.abs(v) < min(W[i] / 2 - .5, 7.)) & (np.abs(u) < 9); r = z[q] - (z0[i] + g[i] * u); m &= np.abs(r) < .45 + .06 * np.abs(v)
        if m.sum() < 12: continue
        A = np.c_[np.ones(m.sum()), u[m], v[m]]; y = z[q][m] - z0[i]; w = np.exp(-(u[m] / 5) ** 2)
        for _ in range(4): b = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]; e = y - A @ b; w = np.exp(-(u[m] / 5) ** 2) / (1 + (e / .03) ** 2)
        if abs(b[2]) < .13 and abs(b[0]) < .5: H[i], X[i], Q[i] = z0[i] + b[0], b[2], np.median(np.abs(e))
    k = np.isfinite(X); X = np.interp(s, s[k], X[k]) if k.any() else np.zeros(n); return H, X, Q, t, nn, ok


def snap(R):
    """Every road that ends on another is eased onto its height and cross fall, over its unseen part or 40 m."""
    for r in R:
        for i in (0, -1):
            best = None
            for o in R:
                if o is r or r['nodes'][i] not in o['all']: continue
                j = int(np.argmin(np.hypot(*(o['c'] - r['c'][i]).T)))
                if np.hypot(*(o['c'][j] - r['c'][i])) < o['w'][j] / 2 + 1 and (best is None or (0 < j < len(o['c']) - 1, len(o['c'])) > best[0]): best = (0 < j < len(o['c']) - 1, len(o['c'])), o, j
            if best is None: continue
            (_, o, j), n = best, len(r['c']); ok = r['ok'] if i == 0 else r['ok'][::-1]; u = int(np.argmax(ok)) if ok.any() else n; both = not ok[:3].any() and not o['ok'][max(j - 2, 0):j + 3].any(); m = min(max(u, 20), n - 1); f = (1 - np.arange(n) / m).clip(0, 1); f = f * f * (3 - 2 * f); f = f if i == 0 else f[::-1]
            e = r['c'][i] - o['c'][j]; d = o['h'][j] + o['x'][j] * (e @ o['n'][j]) - r['h'][i]; side = np.sign(r['t'][i] @ o['t'][j]); near = abs(r['t'][i] @ o['t'][j]) > .8
            if abs(d) < 3: r['h'] = r['h'] + f * d
            if near: r['x'] = r['x'] + f * (side * o['x'][j] - r['x'][i])


def main():
    N = pickle.load(open(DATA / 'net.pkl', 'rb')); P = np.load(DATA / 'points.npz'); T, z, k = cKDTree(P['p'].astype('f8')), P['z'].astype('f8'), P['k']; R = []
    from concurrent.futures import ProcessPoolExecutor
    C = chain(N)
    with ProcessPoolExecutor(6, initializer=start, initargs=('--plain' in sys.argv,)) as ex: R = [r for r in ex.map(job, C, chunksize=2)]
    R = [r for r in R if r is not None]; L = sum(len(r['c']) for r in R) * STEP; q = np.concatenate([r['q'] for r in R]); ok = np.concatenate([r['ok'] for r in R]); print(len(C), 'roads', len(R), 'with heights,', round(L / 1e3, 1), 'km; seen by the laser', round(100 * ok.mean(), 1), '%; typical scatter', round(1000 * np.nanmedian(q), 1), 'mm, 95 % under', round(1000 * np.nanpercentile(q, 95), 1))
    snap(R); pickle.dump(R, open(DATA / 'roads.pkl', 'wb'))
    E = {}                                          # do the roads meet at the same height?
    for r in R:
        for i in (0, -1): E.setdefault(r['nodes'][i], []).append(r)
    J = [(abs(r['h'][i] - o['h'][j] - o['x'][j] * ((r['c'][i] - o['c'][j]) @ o['n'][j])), np.round(r['c'][i]).tolist()) for r in R for i in (0, -1) for o in R if o is not r for j in [int(np.argmin(np.hypot(*(o['c'] - r['c'][i]).T)))] if np.hypot(*(o['c'][j] - r['c'][i])) < o['w'][j] / 2 + 1 and r['nodes'][i] in o['all']]
    J.sort(reverse=True); print(len(J), 'joins; step at joins: median', round(np.median([j[0] for j in J]) * 100, 1), 'cm; over 30 cm:', [(round(a, 1), b) for a, b in J if a > .3][:30])
    g = [(abs(np.gradient(r['h'], STEP)).max(), np.round(r['c'][int(abs(np.gradient(r['h'], STEP)).argmax())]).tolist()) for r in R]; print('steepest', [(round(a, 3), b) for a, b in sorted(g, reverse=True)[:12]])


def start(plain=False):
    global N_, T_, Z_, K_, TIE_, SHIFT_; f = DATA / 'shift.pkl'; SHIFT_ = pickle.load(open(f, 'rb')) if f.exists() and not plain else {}
    N_ = pickle.load(open(DATA / 'net.pkl', 'rb')); P = np.load(DATA / 'points.npz'); T_, Z_, K_ = cKDTree(P['p'].astype('f8')), P['z'].astype('f8'), P['k']; c = collections.Counter(n for w in N_ for n in (w['n'][0], w['n'][-1])); TIE_ = cKDTree(np.array([p for w in N_ for n, p in ((w['n'][0], w['p'][0]), (w['n'][-1], w['p'][-1])) if c[n] > 2]))


def job(K):
    c, own = line(N_, K); s_ = SHIFT_.get(tuple(K))
    if s_ is not None and len(s_) == len(c): t = np.gradient(c, axis=0); t /= np.hypot(*t.T)[:, None]; c = c + np.c_[-t[:, 1], t[:, 0]] * s_[:, None]           # onto the painted lanes, src/lanes.py
    zz, kk = track(c, own, N_, T_, Z_, K_, TIE_.query(c)[0] < 1.1 + (0 if s_ is None else np.abs(s_).max() * 0)); W = np.array([width(N_[o]) for o in own]); W = G1(W, 6., mode='nearest')
    if np.isfinite(zz).sum() < 2: return None
    h, x, q, t, n, ok = fit(c, zz, W, T_, Z_); h = G1(h, 2.5, mode='nearest') if len(h) > 12 else h; x = G1(x, 5., mode='nearest')
    return dict(c=c, own=own, h=h, x=x, q=q, w=W, t=t, n=n, ok=ok, k=kk, pieces=K, nodes=(N_[K[0]]['n'][0], N_[K[-1]]['n'][-1]), all={a for i in K for a in (N_[i]['n'][0], N_[i]['n'][-1])})


if __name__ == '__main__': main()
