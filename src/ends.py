"""Drives straight on past the end of every road until something solid stops the car or the ground ends: python src/ends.py -> the places where it would fall."""
import re, sys
from world import *
from hits import Hit, solid_points


def ends(R, H, wall, far=9., step=.25):
    """(road, 'start' or 'end', metres across, x, y, z) of every line that leaves the ground: nothing within 1.2 m below, and no wall before it."""
    from scipy.spatial import cKDTree
    K = cKDTree(wall * (1, 1, .6)); P, T, I = [], [], []
    for i, r in enumerate(R):
        for e, s, nm in ((0, -1, 'start'), (len(r['c']) - 1, 1, 'end')):
            o = np.arange(-r['w'][e] / 2 + .9, r['w'][e] / 2 - .89, .4)
            for a in (-.6, -.3, 0., .3, .6): t = s * r['t'][e] * np.cos(a) + r['n'][e] * np.sin(a); P.append(np.c_[r['c'][e] + r['n'][e] * o[:, None], r['h'][e] + r['x'][e] * o]); T.append(np.tile(t, (len(o), 1))); I += [(i, nm, round(float(v), 1)) for v in o]
    P, T = np.vstack(P), np.vstack(T); go = np.ones(len(P), bool); out = []
    for k in range(int(far / step)):
        j = np.flatnonzero(go); q = P[j].copy(); q[:, :2] += T[j] * step; d = np.min([K.query((q + (0, 0, u)) * (1, 1, .6))[0] for u in (.35, .7)], 0); stop = d < .3; h = H(q, -1.2, .5); lost = ~stop & np.isnan(h); out += [(*I[a], *q[b].round(1)) for a, b in zip(j[lost], np.flatnonzero(lost))]; go[j[stop | lost]] = False; q[:, 2] += np.nan_to_num(h); P[j] = q
    return out


if __name__ == '__main__':
    from paths import OUT, ID; [sys.modules.pop(q, None) for q in ('paths', 'layers', 'roads', 'points')]; sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); sys.argv = sys.argv[:1]; import check_ac
    M = check_ac.read(OUT / 'ac' / ID / f'{ID}.kn5')[4]; from scipy.spatial import cKDTree; tip = cKDTree(np.vstack([r['c'][[0, -1]] for r in R])); near = lambda Q: Q[tip.query(Q.mean(1)[:, :2], distance_upper_bound=40.)[0] < 40]; F = lambda pat: np.concatenate([near((V[I][:, :, [0, 2, 1]] * (1, -1, 1)).astype(float)) for n, V, I, *_ in M if re.match(pat, n)]); E = ends(R, Hit(F(r'\d+(ROAD|YARD|GRASS)_')), solid_points(F(r'\d+WALL'))); D = {}
    for i, nm, o, *p in E: D.setdefault((i, nm), []).append((o, [float(v) for v in p]))
    print(len(E), 'lines leave the ground past', len(D), 'road ends'); [print('  road', *k, len(v), 'lines, first', v[0]) for k, v in sorted(D.items(), key=lambda q: -len(q[1]))]
