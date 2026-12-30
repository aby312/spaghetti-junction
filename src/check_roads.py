"""Do the roads stack as real ones do? python src/check_roads.py -> list of doubtful places, out/levels.png
Two roads over one another must be one surface (under LOW apart) or leave headroom (over HEAD)."""
import pickle, cv2, numpy as np
from scipy.spatial import cKDTree
from paths import DATA, OUT
from roads import STEP
LOW, HEAD = .6, 4.7
R = pickle.load(open(DATA / 'roads.pkl', 'rb')); N = pickle.load(open(DATA / 'net.pkl', 'rb')); C = np.vstack([r['c'] for r in R]); H = np.concatenate([r['h'] for r in R]); I = np.concatenate([[k] * len(r['c']) for k, r in enumerate(R)]); J = np.concatenate([np.arange(len(r['c'])) for r in R]); W = np.concatenate([r['w'] for r in R]); X = np.concatenate([r['x'] for r in R]); NN = np.vstack([r['n'] for r in R]); OK = np.concatenate([r['ok'] for r in R])
p = cKDTree(C).query_pairs(3., output_type='ndarray'); p = p[I[p[:, 0]] != I[p[:, 1]]]; d = np.abs(H[p[:, 0]] - H[p[:, 1]]); print(len(p), 'overlaps:', (d < LOW).sum(), 'one surface,', (d > HEAD).sum(), 'with headroom,', ((d >= LOW) & (d <= HEAD)).sum(), 'doubtful')
b = p[(d >= LOW) & (d <= HEAD)]; e = d[(d >= LOW) & (d <= HEAD)]; done = np.zeros(len(b), bool)
for i in range(len(b)):
    if done[i]: continue
    m = (np.hypot(*(C[b[:, 0]] - C[b[i, 0]]).T) < 60) & (I[b[:, 0]] == I[b[i, 0]]) & (I[b[:, 1]] == I[b[i, 1]]); done |= m; f = lambda q: (int(I[q]), int(J[q]), N[R[I[q]]['own'][J[q]]]['name'] or N[R[I[q]]['own'][J[q]]]['to'] or N[R[I[q]]['own'][J[q]]]['kind'], round(H[q], 1), 'seen' if OK[q] else 'unseen'); print(np.round(C[b[i, 0]]).tolist(), int(m.sum()), 'pairs,', round(e[m].min(), 1), 'to', round(e[m].max(), 1), 'm |', *f(b[i, 0]), '|', *f(b[i, 1]))
g = np.concatenate([np.gradient(np.gradient(r['h'], STEP), STEP) for r in R]); print('sharpest crests and dips (1/m):', [(round(g[i], 4), np.round(C[i]).tolist()) for i in np.argsort(-np.abs(g))[:200:20]]); print('cross fall over 8 %:', round((np.abs(X) > .08).mean() * 100, 1), '%')
lo, hi = C.min(0) - 40, C.max(0) + 40; r = 2.; im = np.full((*(((hi - lo) / r).astype(int))[::-1], 3), 20, 'u1'); q = (H.clip(-5, 90) + 5) / 95 * 255; col = cv2.applyColorMap(q.astype('u1')[None], cv2.COLORMAP_TURBO)[0]
for i in np.argsort(H): cv2.circle(im, (int((C[i, 0] - lo[0]) / r), int((hi[1] - C[i, 1]) / r)), max(int(W[i] / 2 / r), 1), col[i].tolist(), -1)
cv2.imwrite(str(OUT / 'levels.png'), im)
