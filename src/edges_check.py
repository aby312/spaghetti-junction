"""Has every edge of a motorway, ramp or bridge something solid beside it? python src/edges_check.py [list]
Goes along both sides of every driven road, every 2 m, from the lane's edge outwards, and says what comes first:
 solid      a barrier, wall or rail between 45 and 85 cm over the road
 joins      lanes of a road that runs the same way at the same height: they merge or part there
 junction   lanes of a city street or a crossing road at the same height
 inside     paved ground of the made-up pads, or under a tunnel's roof (its walls are tested as solid)
 OPPOSITE   lanes that run the other way, with nothing between: missing
 OPEN       nothing solid within REACH metres: missing
City streets are counted apart: they have kerbs, and barriers only on bridges and beside drops."""
import os, re, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world as W; from hits import solid_points
from scipy.spatial import cKDTree
REACH, FINE = 9., .25


def walls():
    from paths import OUT, ID; sys.modules.pop('paths')
    sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); import check_ac
    me = check_ac.read(OUT / 'ac' / ID / f'{ID}.kn5')[4]; return solid_points(np.concatenate([(V[I][:, :, [0, 2, 1]] * (1, -1, 1)).astype(float) for n, V, I, *_ in me if re.match(r'\d+WALL_(?!bank|pole|box)', n)]))


def classify(S, roads=None):
    """-> rows: road, station, side, what, metres past the lane edge, x, y; motorway or ramp, on a deck."""
    K = cKDTree(S); out = []; o = np.arange(-.3, REACH, FINE)
    for i, r in enumerate(W.R):
        if roads is not None and i not in roads: continue
        n = len(r['c']); lw = W.seal(r) / 2; big = np.array([W.N[q]['kind'] in W.BIG for q in r['own']]); turn = np.array([W.N[q]['name'].startswith('Turn') for q in r['own']])
        for sd in (1, -1):
            v = sd * (lw[:, None] + o); P = r['c'][:, None] + r['n'][:, None] * v[..., None]; z = r['h'][:, None] + r['x'][:, None] * v; Q = P.reshape(-1, 2); zz = z.ravel()
            d = np.min([K.query(np.c_[Q, zz + a], distance_upper_bound=.4)[0] for a in (.45, .65, .85)], 0).reshape(n, -1); hit = d < .3
            dd, j = W.TREE.query(Q, 20, distance_upper_bound=14.); ok = np.isfinite(dd); j = np.where(ok, j, 0); e = Q[:, None] - W.SC[j]; u, w = (e * W.ST[j]).sum(2), (e * W.SN[j]).sum(2); h = W.SH[j] + W.SG[j] * u + W.SX[j] * w; k0 = np.repeat(np.arange(n), len(o)); mine = (W.SR[j] == i) & (np.abs(W.SI[j] - k0[:, None]) < 40)
            ok &= ~mine & (np.abs(u) < 1.5) & (np.abs(w) < W.SLW[j] / 2 + .1) & (np.abs(h - zz[:, None]) < 1.3); c = (W.ST[j] * r['t'][k0][:, None]).sum(2); same = (ok & (c > .5)).any(1).reshape(n, -1); opp = (ok & (c < -.5) & W.SKIND[j]).any(1).reshape(n, -1); other = (ok & ~(c > .5) & ~((c < -.5) & W.SKIND[j])).any(1).reshape(n, -1); pad = W.onpad(Q, .5).reshape(n, -1)
            for k in range(n):
                f = lambda m: int(m[k].argmax()) if m[k].any() else 999
                q = [(f(hit), 'solid'), (f(same), 'joins'), (f(opp), 'OPPOSITE'), (f(other), 'junction'), (f(pad), 'inside')]; a, what = min(q, key=lambda t: t[0])
                if a == 999: what, a = 'OPEN', len(o) - 1
                out.append((i, k * 2, sd, what, float(o[a]), *P[k, 1], bool(big[k]), int(r['lev'][k]), bool(turn[k])))
    return out


def runs_of(rows, what):
    g = collections.defaultdict(list)
    for q in rows:
        if q[3] == what: g[q[0], q[2]].append(q)
    out = []
    for (i, sd), L in g.items():
        s = np.array([q[1] for q in L]); cut = np.flatnonzero(np.diff(s) > 2) + 1
        for p in np.split(np.arange(len(L)), cut): out.append((len(p) * 2, i, sd, L[p[0]][1], L[p[-1]][1], [round(v) for v in L[p[len(p) // 2]][5:7]], L[p[0]][8]))
    return sorted(out, reverse=True)


if __name__ == '__main__':
    A = classify(walls())
    for nm, f in (('motorway and ramps', lambda q: q[7]), ('city streets', lambda q: not q[7])):
        B = [q for q in A if f(q)]; c = collections.Counter(q[3] for q in B); t = len(B); print(f'{nm}: {t * 2 / 1e3:.1f} km of edge;', ', '.join(f'{k} {v * 2 / 1e3:.2f} km ({v / t:.1%})' for k, v in c.most_common()))
        if 'city' in nm: B = [q for q in B if q[8] == 1]; print('   of it on bridges:', collections.Counter(q[3] for q in B))
        for w in ('OPPOSITE', 'OPEN'):
            L = runs_of(B, w); print(f'   {w}: {len(L)} stretches;', 'longest: m, road, side, from, to, middle, level'); [print('     ', *q) for q in L[:(400 if 'list' in sys.argv else 16)]]
