"""The roads that can be driven, off OpenStreetMap: python src/net.py -> DATA/net.pkl, out/net.png
Every way becomes a line in local metres with its direction of travel, lanes and level. Motorway, ramps, and the city streets that join ramp ends to one another, so that every exit leads back to an entrance."""
import json, pickle, collections
import numpy as np, networkx as nx, cv2
from pyproj import Transformer
from paths import DATA, OUT, OX, OY

STREET = ('primary', 'primary_link', 'secondary', 'secondary_link', 'tertiary', 'tertiary_link', 'trunk', 'trunk_link'); BIG = ('motorway', 'motorway_link')
WIDTH = dict(motorway=3.5, motorway_link=3.6)                       # metres a lane; streets 3.2
CAMPUS = (-36.8575, 174.7615, -36.8478, 174.7740)                 # streets through the two universities (Auckland, AUT) that no ramp needs, by name, inside this box
UNI = ('Symonds Street', 'Princes Street', 'Waterloo Quadrant', 'Bowen Avenue', 'Alfred Street', 'Grafton Road', 'Alten Road', 'Anzac Avenue', 'Wellesley Street East', 'Kitchener Street', 'Mayoral Drive', 'Wakefield Street', 'Saint Paul Street', 'Queen Street', 'Upper Queen Street')
SHOULDER = dict(motorway=(1.2, 2.2), motorway_link=(.8, 1.2))       # seal outside the lanes, right and left of the direction of travel; the real edge comes from the photo and the laser


def load():
    T = Transformer.from_crs(4326, 2193, always_xy=True); W = []
    for w in json.load(open(DATA / 'osm/roads.json', encoding='utf8'))['elements']:
        t = w['tags']; h = t.get('highway')
        la, lo = (np.mean([q[k] for q in w['geometry']]) for k in ('lat', 'lon')); uni = t.get('name') in UNI and h in STREET + ('residential', 'living_street') and CAMPUS[0] < la < CAMPUS[2] and CAMPUS[1] < lo < CAMPUS[3] and t.get('motor_vehicle') != 'no' and t.get('access') != 'no'
        if h not in BIG + STREET and not uni or t.get('area') == 'yes': continue
        x, y = T.transform([q['lon'] for q in w['geometry']], [q['lat'] for q in w['geometry']]); p = np.c_[np.array(x) - OX, np.array(y) - OY]; n = w['nodes']; one = t.get('oneway', 'yes' if h in BIG else 'no')
        if one == '-1': p, n, one = p[::-1], n[::-1], 'yes'
        lanes = int(str(t.get('lanes', {'motorway': 3, 'motorway_link': 1}.get(h, 2))).split(';')[0]); W.append(dict(uni=uni, id=w['id'], kind=h, p=p, n=n, one=one == 'yes', lanes=lanes, layer=int(t.get('layer', 0)), bridge='bridge' in t and t['bridge'] != 'no', tunnel='tunnel' in t and t['tunnel'] != 'no', name=t.get('name', ''), ref=t.get('ref', ''), to=t.get('destination', ''), speed=t.get('maxspeed', '')))
    return W


def graph(W):
    G = nx.MultiDiGraph()
    for i, w in enumerate(W):
        G.add_edge(w['n'][0], w['n'][-1], key=i, way=i, len=float(np.hypot(*np.diff(w['p'], axis=0).T).sum()))
        if not w['one']: G.add_edge(w['n'][-1], w['n'][0], key=-i - 1, way=i, len=float(np.hypot(*np.diff(w['p'], axis=0).T).sum()))
    return G


def split(W):
    """Cut every way at the nodes it shares with another, so the graph's junctions are only at ends."""
    c = collections.Counter(n for w in W for n in set(w['n'])); out = []
    for w in W:
        k = [0] + [i for i in range(1, len(w['n']) - 1) if c[w['n'][i]] > 1] + [len(w['n']) - 1]
        out += [dict(w, p=w['p'][a:b + 1], n=w['n'][a:b + 1]) for a, b in zip(k, k[1:])]
    return out


def choose(W):
    """Motorway and ramps, and for every ramp end in the city the shortest way over streets to the ramps that lead back on."""
    G = graph(W); big = {i for i, w in enumerate(W) if w['kind'] in BIG}; H = nx.MultiDiGraph(); [H.add_edge(a, b) for a, b, k in G.edges(keys=True) if (k if k >= 0 else -k - 1) in big]
    out = [n for n in H if H.out_degree(n) == 0]; into = [n for n in H if H.in_degree(n) == 0]; keep, stuck = set(big), []
    for n in out:
        d, path = nx.single_source_dijkstra(G, n, weight='len', cutoff=2500); t = sorted((d[m], m) for m in into if m in d and m != n)
        if not t: stuck.append(n); continue
        for _, m in t[:2]:
            for a, b in zip(path[m], path[m][1:]): keep.add(min(G[a][b].values(), key=lambda e: e['len'])['way'])
    for m in into:                                                  # and every way on must be reachable from some way off
        d, path = nx.single_source_dijkstra(G.reverse(copy=False), m, weight='len', cutoff=2500); t = sorted((d[n], n) for n in out if n in d and n != m)
        for _, n in t[:1]:
            for a, b in zip(path[n], path[n][1:]): keep.add(min(G[b][a].values(), key=lambda e: e['len'])['way'])
    H = nx.MultiDiGraph(); [H.add_edge(a, b, way=e['way']) for a, b, e in G.edges(data=True) if e['way'] in keep or W[e['way']]['kind'] in STREET or W[e['way']]['uni']]       # campus streets: those one can drive into and out of
    big = max(nx.strongly_connected_components(H), key=len); U = {i for i, w in enumerate(W) if w['uni'] and w['n'][0] in big and w['n'][-1] in big}; live = lambda S: nx.MultiDiGraph([(a, b, dict(way=e['way'])) for a, b, e in G.edges(data=True) if e['way'] in S]); S = keep | U
    while True:                                                     # cut back what ends blind
        g = live(S); c = collections.Counter(n for i in S for n in (W[i]['n'][0], W[i]['n'][-1])); bad = {i for i in S - keep if any(c[n] < 2 or not g.in_degree(n) or not g.out_degree(n) for n in (W[i]['n'][0], W[i]['n'][-1]))}
        if not bad: break
        S -= bad
    return [W[i] for i in sorted(S)], stuck, G


def turnarounds(N):
    """Made up, not real: where a motorway leaves the map its two carriageways are joined by a loop to the right, so nobody has to stop. The way back runs where the real other carriageway is."""
    g = graph(N); P = {n: p for w in N for n, p in ((w['n'][0], w['p'][0]), (w['n'][-1], w['p'][-1]))}; I = [n for n in g if g.in_degree(n) == 0]; out = []; u = lambda a: a / np.hypot(*a)
    def reach(n, end):
        """The last 700 m of road before an end, or the first after a start, every 10 m, in the direction of travel."""
        q, L = np.zeros((0, 2)), 0.
        while L < 700:
            c = [w for w in N if w['n'][-1 if end else 0] == n and w['kind'] == 'motorway']
            if not c: break
            w = max(c, key=lambda w: w['lanes']); q = np.vstack([w['p'], q[1:]] if end else [q[:-1], w['p']]); n = w['n'][0 if end else -1]; L = np.hypot(*np.diff(q, axis=0).T).sum()
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; t = np.arange(0, s[-1], 10.) if not end else s[-1] - np.arange(0, s[-1], 10.)[::-1]; return np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])]
    def beside(q, p):
        """How far p is to the right of the line q, where, and q moved over by that."""
        t = np.gradient(q, axis=0); t /= np.hypot(*t.T)[:, None]; r = np.c_[t[:, 1], -t[:, 0]]; k = int(np.argmin(np.hypot(*(q - p).T))); d = float((p - q[k]) @ r[k]); return d, k, q + r * d
    for o in [n for n in g if g.out_degree(n) == 0]:
        i = min(I, key=lambda n: np.hypot(*(P[n] - P[o]))); a, b = reach(o, True), reach(i, False); d1, k1, back = beside(a, P[i]); d2, k2, on = beside(b, P[o])
        if k1 < len(a) - 2: go, home, sep = P[o][None], np.vstack([back[k1 + 1:][::-1], P[i]]), d1             # the way in starts further back: return beside our own road
        else: go, home, sep = np.vstack([P[o], on[:k2][::-1]]), P[i][None], d2                                # it starts further on: go on beside it
        A, B = go[-1], home[0]; d = u(go[-1] - go[-2]) if len(go) > 1 else u(a[-1] - a[-3]); right = np.array([d[1], -d[0]]); sep = (B - A) @ right; R = max(sep / 2, 17.); C = (A + B) / 2 + d * (R + 24); t = np.radians(np.linspace(195, -15, 22)); ring = C + R * (np.cos(t)[:, None] * right + np.sin(t)[:, None] * d)
        p = np.vstack([go, ring, home]); assert sep > 5, sep; out.append(dict(id=-len(out) - 1, kind='motorway_link', p=p, n=[o] + [f't{o}_{j}' for j in range(len(p) - 2)] + [i], one=True, uni=False, lanes=2, layer=0, bridge=False, tunnel=False, name='Turnaround (made up)', ref='', to='', speed='50')); print('turnaround at', P[o].round().tolist(), round(float(np.hypot(*np.diff(p, axis=0).T).sum())), 'm, carriageways', round(float(sep), 1), 'm apart')
    return N + out


def picture(N, name, box=None, res=1.):
    P = np.vstack([w['p'] for w in N]); lo, hi = (P.min(0) - 60, P.max(0) + 60) if box is None else np.array(box, float).reshape(2, 2); s = ((hi - lo) / res).astype(int); im = np.full((s[1], s[0], 3), 250, 'u1')
    for w in sorted(N, key=lambda w: w['layer']):
        c = (60, 60, 200) if w['bridge'] else (150, 60, 150) if w['tunnel'] else (90, 90, 90) if w['kind'] == 'motorway' else (200, 130, 40) if w['kind'] == 'motorway_link' else (150, 190, 150)
        cv2.polylines(im, [np.c_[(w['p'][:, 0] - lo[0]) / res, (hi[1] - w['p'][:, 1]) / res].round().astype('i4')], False, c, max(int(w['lanes'] * 3.4 / res), 1), cv2.LINE_AA)
    cv2.imwrite(str(OUT / name), im)


if __name__ == '__main__':
    W = split(load()); N, stuck, G = choose(W); N = turnarounds(N); L = lambda w: np.hypot(*np.diff(w['p'], axis=0).T).sum()
    g = graph(N); big = max(nx.strongly_connected_components(g), key=len); inside = [w for w in N if w['n'][0] in big and w['n'][-1] in big]; print(len(N), 'pieces', round(sum(map(L, N)) / 1e3, 1), 'km; can go round for ever on', round(sum(map(L, inside)) / 1e3, 1), 'km')
    for k in sorted({w['kind'] for w in N}): print(' ', k, round(sum(L(w) for w in N if w['kind'] == k) / 1e3, 2), 'km')
    P = {n: p for w in N for n, p in ((w['n'][0], w['p'][0]), (w['n'][-1], w['p'][-1]))}
    print('dead ends, out:', [P[n].round().tolist() for n in g if g.out_degree(n) == 0]); print('dead ends, in:', [P[n].round().tolist() for n in g if g.in_degree(n) == 0])
    pickle.dump(N, open(DATA / 'net.pkl', 'wb')); picture(N, 'net.png', res=2.)
