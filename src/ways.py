"""Closed ways round by places: the shortest way on the roads that goes by each place in turn, in the direction given."""
import networkx as nx, numpy as np
UP, DOWN = (.46, .89), (-.46, -.89)                 # along the Harbour Bridge, north and south
TOUR = [(-1500, -990, (1, -.1)), (-1049, 3242, UP), (-570, 4960, (.1, 1)), (-320, 5060, (0, -1)), (-1035, 3240, DOWN), (1272, -1478, (.6, -.8)), (1266, -1559, (-.6, .8)), (1120, 785, (.7, .7)), (1192, 500, (-.7, -.7))]      # west straight, bridge, off and on at Onewa Road, bridge, off and on at Gillies Avenue, Symonds Street through the university, Stanley Street
RAMPS = [(924, 364), (1068, 440, (0, 1)), (1022, 423), (1192, 500, (.7, .7)), (1335, 622), (1272, -1478, (.6, -.8)), (1266, -1559, (-.6, .8))]        # off at Wellesley Street, Grafton Road, Port ramp, crossing at Alten Road, motorway south, off and on at Gillies Avenue: no made-up road in it


def dense(p, st=4.): s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; q = np.linspace(0, s[-1], max(int(s[-1] / st), 1) + 1); return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def via(N, pts, avoid):
    """N: the pieces of net.pkl; -> piece numbers, -i - 1 for piece i driven backwards."""
    M = nx.DiGraph(); D = [dense(w['p']) for w in N]; ln = lambda w: float(np.hypot(*np.diff(w['p'], axis=0).T).sum())
    for i, w in enumerate(N):
        if avoid(w): continue
        for a, b, k in ((w['n'][0], w['n'][-1], i),) + (() if w['one'] else ((w['n'][-1], w['n'][0], -i - 1),)):
            if not M.has_edge(a, b) or M[a][b]['len'] > ln(w): M.add_edge(a, b, way=k, len=ln(w))
    end = lambda k: N[k]['n'][-1] if k >= 0 else N[-k - 1]['n'][0]; beg = lambda k: N[k]['n'][0] if k >= 0 else N[-k - 1]['n'][-1]; C = []; best = None
    for x, y, *h in pts:
        o = []
        for e, i in sorted((float(np.hypot(*(D[i] - (x, y)).T).min()), i) for i, w in enumerate(N) if not avoid(w))[:40]:
            for k in ((i,) if N[i]['one'] else (i, -i - 1)):
                p = D[i] if k >= 0 else D[i][::-1]; j = int(np.hypot(*(p - (x, y)).T).argmin()); t = p[min(j + 1, len(p) - 1)] - p[max(j - 1, 0)]
                if e < 200 and (not h or t @ np.array(h[0]) > .7 * np.hypot(*t) * np.hypot(*h[0])): o.append((e, k))
        assert o, ('no road at', x, y); C.append([min(o)[1]] if h else [k for e, k in o if e < min(o)[0] + 1.5])
    for s in C[0]:
        S = {s: (0., [s])}
        for c in C[1:] + [[s]]:
            T = {}
            for a, (l, p) in S.items():
                d, q = nx.single_source_dijkstra(M, end(a), weight='len')
                for b in c:
                    if beg(b) in d and (b not in T or T[b][0] > l + d[beg(b)]): n = q[beg(b)]; T[b] = l + d[beg(b)], p + [M[u][v]['way'] for u, v in zip(n, n[1:])] + [b]
            S = T
        if s in S and (best is None or S[s][0] < best[0]): best = S[s][0], S[s][1][:-1]
    assert best, 'no way round'; a = [k if k >= 0 else -k - 1 for k in best[1]]; n = [beg(k) for k in best[1]]; assert len(set(a)) == len(a) and len(set(n)) == len(n), 'the way crosses itself on the flat'; return best[1]


made_up = lambda w: w['name'].startswith('Turn')
def tour(N): return via(N, TOUR, lambda w: made_up(w) and w['p'][0][0] > -1500)      # only the west end has no real way back
def ramps(N): return via(N, RAMPS, made_up)
