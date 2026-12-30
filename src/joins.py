"""Where two roads meet at different heights, and what the laser has there: python src/joins.py [limit m]"""
import pickle, sys, numpy as np
from scipy.spatial import cKDTree
from paths import DATA
from roads import clusters
R = pickle.load(open(DATA / 'roads.pkl', 'rb')); N = pickle.load(open(DATA / 'net.pkl', 'rb')); P = np.load(DATA / 'points.npz'); T, z, k = cKDTree(P['p'].astype('f8')), P['z'], P['k']; lim = float(sys.argv[1]) if len(sys.argv) > 1 else .3; seen = set()
for a, r in enumerate(R):
    for i in (0, -1):
        for b, o in enumerate(R):
            if b == a or r['nodes'][i] not in o['all']: continue
            j = int(np.argmin(np.hypot(*(o['c'] - r['c'][i]).T)))
            if np.hypot(*(o['c'][j] - r['c'][i])) > 1.5 or abs(r['h'][i] - o['h'][j]) < lim or (min(a, b), max(a, b), *np.round(r['c'][i])) in seen: continue
            seen.add((min(a, b), max(a, b), *np.round(r['c'][i]))); q = T.query_ball_point(r['c'][i], 1.5); f = lambda r, i: (i, len(r['h']), N[r['own'][i]]['kind'], 'B' * N[r['own'][i]]['bridge'] + 'T' * N[r['own'][i]]['tunnel'], N[r['own'][i]]['layer'], N[r['own'][i]]['name'] or N[r['own'][i]]['to'])
            w = r['ok'][:40] if i == 0 else r['ok'][-40:][::-1]; print(np.round(r['c'][i]), 'laser', [(round(float(np.median(e)), 1), len(e)) for e in clusters(z[q])] if len(q) > 3 else 'none', '\n   ', a, round(r['h'][i], 1), f(r, i), 'seen from', int(np.argmax(w)) if w.any() else None, '| slope', round(float(np.gradient(r['h'])[i] / 2), 3), '\n   ', b, round(o['h'][j], 1), f(o, j), 'seen', bool(o['ok'][j]), [round(float(v), 1) for v in o['h'][max(j - 30, 0):j + 31:10]])
