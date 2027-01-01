"""What stands beside the streets: traffic lights, kerbs with footpaths, steel guard rails. Where: OpenStreetMap (signals with the direction they hold, guard rails as lines). Looks: films and photos, docs/films.md. Sizes by eye."""
import json
import cv2, numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d as G1


def osm(name):
    from pyproj import Transformer; from world import DATA; OX, OY = 1756800., 5919400.; T = Transformer.from_crs(4326, 2193, always_xy=True); E = json.load(open(DATA / f'osm/{name}.json', encoding='utf8'))['elements']
    def xy(g): x, y = T.transform([q['lon'] for q in g], [q['lat'] for q in g]); return np.c_[np.array(x) - OX, np.array(y) - OY]
    return E, xy


def head(state, arrow=False):
    """A black board with a white edge and three lamps, one of them lit."""
    im = np.full((256, 128, 3), 16, 'u1'); cv2.rectangle(im, (3, 3), (124, 252), (235, 235, 235), 5)
    for k, (on, off) in enumerate((((255, 40, 30), (52, 14, 12)), ((255, 176, 30), (54, 38, 10)), ((40, 255, 170), (10, 46, 34)))): cv2.circle(im, (64, 50 + 78 * k), 29, on if k == state else off, -1, cv2.LINE_AA)
    return im


def approaches(B):
    """Every signal on a driven road: place, heading of the traffic it holds, its road's station."""
    E, xy = osm('roads'); S, _ = osm('signals'); sig = {e['id']: e for e in S if e['type'] == 'node' and e['tags'].get('highway') == 'traffic_signals' and e['tags'].get('traffic_signals') not in ('emergency', 'ramp_meter')}; out = []; seen = set()
    for w in E:
        if w['type'] != 'way' or not w.get('tags', {}).get('highway'): continue
        hit = [i for i, n in enumerate(w.get('nodes', [])) if n in sig and n not in seen]
        if not hit: continue
        p = xy(w['geometry'])
        for i in hit:
            t = sig[w['nodes'][i]]['tags']; d = t.get('traffic_signals:direction') or t.get('direction') or ('forward' if w['tags'].get('oneway') == 'yes' or 'motorway' in w['tags']['highway'] else None)
            if d not in ('forward', 'backward'): continue
            u = p[min(i + 1, len(p) - 1)] - p[max(i - 1, 0)]; u = u / np.hypot(*u) * (1 if d == 'forward' else -1); q, j = B.TREE.query(p[i], 12); ok = (q < 7.) & (np.abs(B.ST[j] @ u) > .8) & (B.SL[j] >= 0)
            if ok.any(): seen.add(w['nodes'][i]); out.append((p[i], u, int(j[ok.argmax()])))
    return out


def signals(B):
    import ways
    Y = B.colour('signal_pole', (168, 122, 42), .6, 4); M = []
    for k in (0, 2): m = B.a.plain(f'signal_head_{k}', B.a.tex(f'signal_head_{k}', head(k)), .5); B.a.MAT[m][2]['ksEmissive'] = 1.2; M.append(m)
    A = approaches(B); P = np.array([a[0] for a in A]); way = {}
    for q in (ways.tour(B.N), ways.ramps(B.N)):
        for k in q: way[k if k >= 0 else -k - 1] = 1 if k >= 0 else -1
    from scipy.cluster.hierarchy import fcluster, linkage
    G = fcluster(linkage(P, 'single'), 38, 'distance'); W_ = cKDTree(B.solid()[:, :2]); n = 0; bad = 0; paint = []
    for g in np.unique(G):
        I = np.flatnonzero(G == g); H = np.array([A[i][1] for i in I]); j = [A[i][2] for i in I]; own = [int(B.R[B.SR[v]]['own'][B.SI[v]]) for v in j]
        race = [i for i, (o, h) in enumerate(zip(own, H)) if o in way and np.sign(B.ST[j[i]] @ h) == way[o]]; main = H[race[0]] if race else H[int(np.argmax([B.SLAN[v] for v in j]))]          # green for the computer drivers' way, or else for the widest road
        for p, u, v in (A[i] for i in I):
            r, k = B.R[B.SR[v]], int(B.SI[v]); sg = np.sign(r['t'][k] @ u); left = r['n'][k] * sg; one = B.N[r['own'][k]]['one']; wl = B.SLW[v]; c = r['c'][k] + r['t'][k] * ((p - r['c'][k]) @ r['t'][k]); z = float(r['h'][k]); lanes = max(1, int(B.SLAN[v]) if one else int(B.SLAN[v]) // 2); m = M[1] if abs(u @ main) > .72 else M[0]
            zat = lambda q: float(B.top(q[None], np.array([z]))[0]); free = lambda q: not B.within(q[None], np.array([zat(q)]), .55, lanes=True, flat=1.6)[0] and not B.onpad(q[None], .3)[0] and abs(zat(q) - z) < 1.1
            s0, s1 = (-wl / 2 if one else .1), wl / 2 - .1; a, b = c + left * s0 - u * 1., c + left * s1 - u * 1.; L = np.linspace(0, 1, max(int((s1 - s0) / 1.), 2)); q = a + (b - a) * L[:, None]; e0, e1 = q - u * .15, q + u * .15; paint.append(np.stack([np.c_[e0, B.top(e0, np.full(len(q), z)) + .014], np.c_[e1, B.top(e1, np.full(len(q), z)) + .014]], 1))
            near = next((q for o in (1., 1.4, 1.9, 2.5, 3.2) for q in [c + left * (wl / 2 + o)] if free(q)), None)
            far = next((q for f in range(13, 34, 2) for sd, o in ((-1, 1.), (-1, 1.8), (1, 1.)) for q in [c + u * f + left * sd * (wl / 2 + o if one or sd > 0 else wl / 2 + o)] if free(q)), None)
            for q, arm in ((near, lanes >= 2), (far, False)):
                if q is None: bad += 1; continue
                y = zat(q); B.box(np.r_[q, y - .3], np.r_[q, y + (5.9 if arm else 3.9)], .17, Y, 'wall'); lamp(B, np.r_[q - u * .16 + left * .0, y + 3.05], u, m); n += 1
                if arm: e = q - left * min(4.6, wl * .45); B.box(np.r_[q, y + 5.6], np.r_[e, y + 5.9], .11, Y); lamp(B, np.r_[e - u * .12, y + 5.75], u, m); n += 1
    A_ = [np.asarray(q) for q in paint]; V, T, b = [], [], 0
    for q in A_: V.append(q.reshape(-1, 3)); T.append(B.rows(q) + b); b += 2 * len(q)
    V, T = np.vstack(V), np.vstack(T); c = np.floor(V[T].mean(1)[:, :2] / 200).astype(int)
    for k, q in enumerate(np.unique(c, axis=0)): i, inv = np.unique(T[(c == q).all(1)], return_inverse=True); B.put(f'lines_stop{k}', V[i], inv.reshape(-1, 3), np.full((len(i), 2), .5), B.WHITE, up=True, shadow=False)
    B.lap(f'{n} signal heads on {len(A)} approaches of {len(np.unique(G))} junctions; no room for {bad} posts')


def lamp(B, p, u, m):
    """A head 1.3 m high that faces the traffic coming along u; its back is black."""
    s = np.r_[-u[1], u[0], 0.] * .32; h = np.r_[0, 0, .65]; f = np.r_[u, 0] * .09; P = np.array([p + s - h - f, p - s - h - f, p - s + h - f, p + s + h - f]); F = np.array([[0, 1, 2], [0, 2, 3]]); nn = np.cross(P[1] - P[0], P[2] - P[0])[:2] @ u; B.put('signalhead', P, F if nn < 0 else F[:, ::-1], [[0, 1], [1, 1], [1, 0], [0, 0]], m); B.box(p - h * .97, p + h * .97, .17, B.DARK); Q = P + 2 * f * .9; B.put('signalback', Q, F[:, ::-1] if nn < 0 else F, np.zeros((4, 2)), B.DARK)


def slabs():
    r = np.random.default_rng(6); im = np.zeros((256, 256, 3), 'f4') + np.array((122, 121, 117)); im += r.normal(0, 5, (256, 256, 1)); im *= r.uniform(.94, 1.05, (2, 1)).repeat(128, 0)[:, :, None]; im[::128] *= .7; im[1::128] *= .8; return im.clip(0, 255).astype('u1')


def kerbs(B, wide=1.9, high=.11):
    """A sloping kerb and a footpath along city streets on the ground: low enough to drive over."""
    S = B.a.plain('footpath', B.a.tex('footpath', slabs()), .9); tot = 0.; W_ = cKDTree(B.solid(False)[:, :2])
    ALL = cKDTree(np.vstack([o['p'] for o in B.RIMS])); from world import DATA; L = [np.load(DATA / f'{k}.npz')['line'] for k in ('tour', 'ramps', 'grafton') if (DATA / f'{k}.npz').exists()]; AI = cKDTree(np.vstack(L)) if L else None          # the computer drivers' lines of the last build
    for o in B.RIMS:
        p, nn = o['p'], o['n']; z = o['zr']; near = o['near']; ok = ~B.SKIND[near] & (o['off'] < 2.) & ~o['cut'] & ~o['wall'] & (np.abs(o['zo'] - o['zr']) < .5)
        for d in (.3, 1., wide + .3): q = p - nn * d; ok &= ~B.within(q, z, .15 if d < .9 else 1.1, flat=14.) & ~B.onpad(q, .2) & (np.abs(B.ground(q) - z) < .9 if d < 1.5 else True)
        ok &= (W_.query(p - nn * 1.)[0] > 1.1) & (ALL.query(p - nn * (wide + .3))[0] > wide - .1)
        if AI is not None: ok &= np.min([AI.query(p - nn * d)[0] for d in (0., 1., wide)], 0) > 2.2          # they cut some corners
        # above: not on an island too small for it: the far edge would lie in the road again
        if not ok.any(): continue
        i = np.roll(np.arange(len(p)), -int(np.flatnonzero(~ok)[0]) if not ok.all() else 0)
        for k in B.runs(ok[i], 4):
            j = i[k]; e = np.minimum(np.arange(len(j)), np.arange(len(j))[::-1]); up = high * np.clip(e / 1.5, 0, 1); m = nn[j]; m = np.c_[G1(m[:, 0], 1., mode='nearest'), G1(m[:, 1], 1., mode='nearest')]; zz = G1(z[j], 1., mode='nearest'); out = B.ground(p[j] - m * wide); out = np.clip(G1(out, 2., mode='nearest'), zz - .25, zz + .35); R_ = [np.c_[p[j] + m * .06, zz - .03], np.c_[p[j] - m * .08, zz + up], np.c_[p[j] - m * wide, np.maximum(out, zz) + up + .02], np.c_[p[j] - m * (wide + .15), np.minimum(out, zz) - .5]]; s = np.r_[0, np.cumsum(np.hypot(*np.diff(p[j], axis=0).T))]
            A = np.stack(R_, 1); tx = np.stack([np.repeat(s[:, None] / 3., 4, 1), np.tile([0., .06, .95, 1.1], (len(j), 1))], -1); tot += s[-1]
            for v in range(0, len(j) - 1, 60): C = A[v:v + 61]; B.put('footpath', C.reshape(-1, 3), B.rows(C), tx[v:v + 61].reshape(-1, 2), S, 'yard', up=True)          # in lengths of 100 m: a mesh is switched off by the distance to its middle
    B.lap(f'{tot / 1e3:.1f} km of kerb and footpath')


def rails(B):
    """Steel guard rail on posts where OpenStreetMap has one and nothing solid stands yet."""
    S, xy = osm('signals'); K = cKDTree(B.solid(False)[:, :2]); tot = 0.; prof = [(-.02, .46), (.05, .52), (.0, .6), (.05, .68), (-.02, .75), (-.05, .6)]
    for e in S:
        if e['type'] != 'way' or e['tags'].get('barrier') != 'guard_rail': continue
        g = xy(e['geometry']); s = np.r_[0, np.cumsum(np.hypot(*np.diff(g, axis=0).T))]; w = np.arange(0, s[-1] + .01, 2.)
        if len(w) < 4: continue
        p = np.c_[np.interp(w, s, g[:, 0]), np.interp(w, s, g[:, 1])]; d, j = B.TREE.query(p); zr = B.SH[j]; z = B.top(p, zr); ok = (d < 24) & (np.abs(z - zr) < 1.6) & (K.query(p)[0] > 1.6) & ~B.within(p, z, .35, lanes=True, flat=1.5) & ~B.onpad(p, .5)
        for k in B.runs(ok, 4):
            q = np.c_[p[k], G1(z[k], 1., mode='nearest')]; B.sweep('guardrail', q, prof + prof[:1], B.STEEL, 'wall'); tot += 2. * (len(k) - 1)
            for v in q: B.box(v - (0, 0, .2), v + (0, 0, .7), .12, B.STEEL)
    B.lap(f'{tot:.0f} m of steel guard rail')


def centre(B):
    """Two yellow lines down the middle of city streets with traffic both ways."""
    Y = B.colour('yellow_paint', (222, 172, 40), .8, 4); V, T, b, tot = [], [], 0, 0.
    for r_, r in enumerate(B.R):
        n = len(r['c']); s = np.arange(0, (n - 1) * 2, 1.) / 2; at = lambda v: np.interp(s, np.arange(n), v); k0 = np.round(s).astype(int); two = np.array([not B.N[o]['one'] and B.N[o]['kind'] not in B.BIG and B.N[o]['lanes'] % 2 == 0 for o in r['own']])[k0]; c = np.c_[at(r['c'][:, 0]), at(r['c'][:, 1])]; m = np.c_[at(r['n'][:, 0]), at(r['n'][:, 1])]; h, x = at(r['h']), at(r['x']); rank = np.full(len(c), B.RANK[B.SR == r_].max())
        ok = two & ~B.within(c, h, .2, lanes=True, rank=rank) & ~B.onpad(c, -.5) & (r['lev'][k0] >= 0)
        for o in (-.14, .14):
            E = np.stack([np.c_[e := c + m * (o + w), B.top(e, h + x * (o + w)) + .013] for w in (-.05, .05)], 1)
            for k in B.runs(ok, 3): V.append(E[k].reshape(-1, 3)); T.append(B.rows(E[k]) + b); b += 2 * len(k); tot += len(k) / 2
    V, T = np.vstack(V), np.vstack(T); c = np.floor(V[T].mean(1)[:, :2] / 200).astype(int)
    for k, q in enumerate(np.unique(c, axis=0)): i, inv = np.unique(T[(c == q).all(1)], return_inverse=True); B.put(f'lines_mid{k}', V[i], inv.reshape(-1, 3), np.full((len(i), 2), .5), Y, up=True, shadow=False)
    B.lap(f'{tot:.0f} m of yellow middle line')


def lamps(B, every=17):
    """Street lamps on both sides in turn, 34 m apart, behind the kerb."""
    P = []; n = 0
    for r in B.R:
        for i, k in enumerate(range(6, len(r['c']) - 5, every)):
            if B.N[r['own'][k]]['kind'] in B.BIG or r['lev'][k] < 0: continue
            sd = 1 if i % 2 else -1; o = sd * (r['w'][k] / 2 + 1.5); p = r['c'][k] + r['n'][k] * o; z = float(B.top(p[None], np.array([r['h'][k]]))[0]); d = np.r_[-r['n'][k] * sd, 0]
            if abs(z - r['h'][k]) > .8 or B.within(p[None], np.array([z]), .6, flat=14.)[0] or B.onpad(p[None], 1.)[0] or (P and np.hypot(*(np.array(P) - p).T).min() < 22): continue
            P.append(p); q = np.r_[p, z]; L = [q - (0, 0, .2), q + (0, 0, 7.4), q + d * .4 + (0, 0, 8.5), q + d * 1.2 + (0, 0, 9.), q + d * 2.6 + (0, 0, 9.2)]; [B.box(a, b, t, B.STEEL, 'wall' if j == 0 else None) for j, (a, b, t) in enumerate(zip(L, L[1:], (.16, .12, .11, .1)))]; B.box(L[-1], L[-1] + d * .7, .22, B.DARK); B.LAMPS.append(L[-1] - (0, 0, .15)); n += 1
    B.lap(f'{n} street lamps')


def build(B): rails(B); kerbs(B); centre(B); lamps(B); signals(B)
