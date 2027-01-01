"""The surfaces, as heights on one 1 m lattice: python src/layers.py -> DATA/layers.npz, DATA/decks.pkl, out/decks.png
Ground: LINZ's 1 m heights with the roads' own smooth shape written in. Decks: every bridge of the laser survey (class 17) and every road that stands clear of the ground, each connected piece a sheet of its own, so roads can lie over one another. Covered: stretches of road under the ground or a roof."""
import glob, pickle, time, cv2, numpy as np, rasterio
from rasterio.windows import from_bounds
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, minimum_filter1d
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from paths import DATA, OUT, OX, OY
from roads import STEP
X0, Y0, X1, Y1 = -2600, -2500, 2500, 6250; NX, NY = X1 - X0 + 1, Y1 - Y0 + 1                # nodes at whole metres, row 0 in the south
SEA = -1.14                                      # the harbour's level in LINZ's heights, everywhere the same
CLEAR, COVER, HEAD, LAP = 1.3, 2.2, 6.2, 4      # a deck stands this clear; a covered road lies this deep; a tunnel's floor under the land above; metres a deck reaches over the ground at its ends
t0 = time.time(); say = lambda *a: print(f'{time.time() - t0:4.0f} s', *a, flush=True)


PADS = [((1343., 628.), 15.5), ((1059., 462.5), 8.5), ((925., 357.), 8.)]  # paved ground wider than the roads through it, for the drift loop: Stanley Street at Alten Road (the hairpin), and the inside of the corner from Grafton Road into the Port ramp (made up); the corner off the Wellesley Street ramp
NUDGE = [((-682.3, 1627.3), (-619.1, 1578.4), .9), ((-967.8, 1735.3), (-1025.3, 1752.6), 1.0), ((-1499.9, 2254.8), (-1516.1, 2361.5), 0.6), ((-844.0, -857.8), (-889.6, -905.5), .9), ((-901.7, -891.7), (-856.6, -843.6), .9)]                      # from, to (places on a road), metres to the left: beside a bridge whose edge wall needs the room
ARCH = (-1049., 3242.), 215.                      # middle of the Harbour Bridge's arch, and how far its steel reaches: src/bridge.py builds it
FOLLOW = [((1309., 655.), 14.)]                  # Alten Road, where its two one-way halves part
LOT = lambda u, v: (1108. + .7071 * u - .7071 * v, 394. + .7071 * u + .7071 * v)      # the car park between Stanley Street and the motorway: metres along it (north-east), and towards the motorway
PITS = [(1196.5, 457.), (1190., 455.5), LOT(94, -5), LOT(86, -3.5), LOT(76, -.5), LOT(66, .5), LOT(54, 1.), LOT(42, 1.5), LOT(32, 3.), LOT(8, 3.), LOT(1.5, 1.), LOT(-1, -4.5), LOT(1.5, -10), LOT(8, -12), LOT(28, -12), LOT(34, -15), LOT(35.5, -21), LOT(33, -28), (1151., 386.)]      # the pit lane, both layouts
PADS += [(LOT(u, -4.5), 10.5) for u in (6, 13, 20, 27, 32)] + [(tuple(p), 2.9) for a, b in list(zip(PITS, PITS[1:]))[1:8] + list(zip(PITS, PITS[1:]))[13:18] for p in np.linspace(a, b, 5)]


def dem():
    g = np.full((NY, NX), np.nan, 'f4')
    for f in glob.glob(str(DATA / 'dem/*.tiff')):
        with rasterio.open(f) as s:
            a, b, c, d = max(s.bounds.left - OX, X0 - .5), max(s.bounds.bottom - OY, Y0 - .5), min(s.bounds.right - OX, X1 + .5), min(s.bounds.top - OY, Y1 + .5)
            if a >= c or b >= d: continue
            i0, i1, j0, j1 = int(np.ceil(a - X0)), int(np.floor(c - X0)) + 1, int(np.ceil(b - Y0)), int(np.floor(d - Y0)) + 1; q = s.read(1, window=from_bounds(X0 + i0 - .5 + OX, Y0 + j0 - .5 + OY, X0 + i1 - .5 + OX, Y0 + j1 - .5 + OY, s.transform), out_shape=(j1 - j0, i1 - i0), resampling=rasterio.enums.Resampling.bilinear, boundless=True, fill_value=np.nan)[::-1]
            q = np.where(q < -50, np.nan, q); m = np.isfinite(q); g[j0:j1, i0:i1][m] = q[m]
    m = ~np.isfinite(g); say('no height for', round(m.mean() * 100, 1), '% (sea)'); g[m] = SEA; return g


def where(R, p, q):
    """The road that goes by p and then q, and its stations there: roads are named by places, because their numbers change with the map."""
    B = []
    for i, r in enumerate(R):
        a, b = (np.hypot(*(r['c'] - e).T) for e in (p, q)); j, k = int(a.argmin()), int(b.argmin())
        if k > j: B.append((a[j] + b[k], i, j, k))
    d, i, j, k = min(B); assert d < 9, (p, q, d); return i, j, k


def near_(a, k): return np.convolve(a, np.ones(k), 'full')[k // 2:k // 2 + len(a)]                # how many of the k stations round each are set


def look(g, p): return map_coordinates(g, [p[:, 1] - Y0, p[:, 0] - X0], order=1, mode='nearest')


def ribbon(r, sel, grow=0.):
    """In stretches of 160 m: a long road can pass beside itself the other way, higher or lower."""
    L = parts(r, sel, grow)
    if not L: return np.zeros(0, int), np.zeros(0), np.zeros(0)
    i, h, w = map(np.concatenate, zip(*L)); return i, h, w


def parts(r, sel, grow=0.): sel = np.asarray(sel); k = np.arange(len(sel)); return [_ribbon(r, sel & (k >= a) & (k < a + 81), grow) for a in range(0, len(sel), 80) if sel[a:a + 81].any()]


def _ribbon(r, sel, grow):
    """Lattice nodes inside the seal of the chosen stations of a road: node, height off the road's own plane, weight (falls to 0 at the edge)."""
    k = np.flatnonzero(sel)
    if not len(k): return np.zeros(0, int), np.zeros(0), np.zeros(0)
    c, h, w = r['c'][k], r['h'][k], r['w'][k] / 2 + grow; lo, hi = np.floor(c.min(0) - w.max()).astype(int), np.ceil(c.max(0) + w.max()).astype(int); lo, hi = np.maximum(lo, (X0, Y0)), np.minimum(hi, (X1, Y1)); x, y = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1)); m = np.zeros(x.shape, 'u1')
    cv2.polylines(m, [np.round(q - lo).astype('i4')[:, None] for q in np.split(c, np.flatnonzero(np.diff(k) > 1) + 1)], False, 1, int(2 * w.max() + 3)); x, y = x[m > 0], y[m > 0]; p = np.c_[x, y].astype(float); _, i = cKDTree(c).query(p); d = p - c[i]; u, v = (d * r['t'][k][i]).sum(1), (d * r['n'][k][i]).sum(1); s = np.gradient(r['h'], STEP)[k][i]
    ok = (np.abs(v) <= w[i]) & (np.abs(u) <= STEP * 1.01); x, y, i, u, v, s = x[ok], y[ok], i[ok], u[ok], v[ok], s[ok]; return (y - Y0) * NX + x - X0, h[i] + s * u + r['x'][k][i] * v, np.clip((w[i] - np.abs(v)) / 5., .02, 1)


def level(R, N, most=1.6):
    """Where one road splits off another they are one surface: heights that disagree there meet halfway, eased over 30 m."""
    from scipy.ndimage import gaussian_filter1d as G1, maximum_filter1d
    from roads import seal_width
    c, n, t, x = (np.concatenate([r[k] for r in R]) for k in ('c', 'n', 't', 'x')); lw = np.concatenate([seal_width(N, r) for r in R]); at = np.r_[0, np.cumsum([len(r['h']) for r in R])]; own = np.repeat(np.arange(len(R)), np.diff(at)); idx = np.arange(len(own)); d, j = cKDTree(c).query(c, 40, distance_upper_bound=14.); near = np.isfinite(d); j = np.where(near, j, 0); e = c[j] - c[:, None]; u, v = (e * t[:, None]).sum(2), (e * n[:, None]).sum(2); same = near & (np.abs(u) < STEP) & ((t[j] * t[:, None]).sum(2) > .9) & ((own[j] != own[:, None]) | (np.abs(j - idx[:, None]) > 40)) & (np.abs(v) < (lw[j] + lw[:, None]) / 2 - .8); first = None
    for turn in range(6):
        h = np.concatenate([r['h'] for r in R]); mine = h[:, None] + x[:, None] * v / 2; q = c[:, None] + e / 2 - c[j]; its = h[j] + x[j] * (q * n[j]).sum(2); dz = np.where(same & (np.abs(its - mine) < most), its - mine, 0.); k = np.abs(dz).argmax(1); s = dz[idx, k] / 2; has = same.any(1); first = np.abs(s).max() if first is None else first
        for r, a, b in zip(R, at, at[1:]):
            q, m = s[a:b], has[a:b].astype(float)
            if m.any(): g = G1(q * m, 7., mode='nearest') / np.maximum(G1(m, 7., mode='nearest'), .35); r['h'] = r['h'] + np.where(m > 0, .5 * q + .5 * g, g)
    say(f'roads levelled where they part: {has.sum() * STEP / 1e3:.1f} km, largest difference {2 * first:.2f} m before, {2 * np.abs(s).max():.2f} m after')


def apart(R, N, need=1.5, most=1.7):
    """Two roads at different heights whose lanes lie over one another's edges in the map data: each gives way sideways until `need` metres lie between the lanes, for the wall. Motorway lanes that face one another at the same height give way too, to 1.15 m: the barrier down the middle stands there. Eased in and out over 25 m; roads that run into one another at one height stay."""
    from scipy.ndimage import gaussian_filter1d as G1, maximum_filter1d
    from roads import seal_width
    c, h, n, t = (np.concatenate([r[k] for r in R]) for k in ('c', 'h', 'n', 't')); lw = np.concatenate([seal_width(N, r) for r in R]); at = np.r_[0, np.cumsum([len(r['h']) for r in R])]; own = np.repeat(np.arange(len(R)), np.diff(at)); idx = np.arange(len(h)); move = np.zeros(len(h)); big = np.concatenate([[N[o]['kind'] in ('motorway', 'motorway_link') and not N[o]['name'].startswith('Turn') for o in r['own']] for r in R])
    lim = np.full(len(h), most)
    for turn in range(3):
        cc = c + n * move[:, None]; d, j = cKDTree(cc).query(cc, 40, distance_upper_bound=18.); ok = np.isfinite(d); j = np.where(ok, j, 0); e = cc[j] - cc[:, None]; u, v = (e * t[:, None]).sum(2), (e * n[:, None]).sum(2); dh = np.abs(h[j] - h[:, None]); facing = (t[j] * t[:, None]).sum(2) < -.85; facing &= big[j] & big[:, None] & (dh < 1.4); ok &= (np.abs(u) < STEP) & ((dh > .3) | facing) & (dh < 4.5) & (np.abs((t[j] * t[:, None]).sum(2)) > .85) & ((own[j] != own[:, None]) | (np.abs(j - idx[:, None]) > 40)) & (np.abs(v) > .8); lim[(ok & facing & (np.abs(v) < (lw[j] + lw[:, None]) / 2 + 1.15)).any(1)] = 2.9; lack = np.where(ok, (lw[j] + lw[:, None]) / 2 + np.where(dh > .3, need, 1.15) - np.abs(v), 0).clip(0); k = lack.argmax(1); s = lack[idx, k] * -np.sign(v[idx, k]) / 2
        for a, b in zip(at, at[1:]):
            q = s[a:b]; g = np.where(q > 0, maximum_filter1d(q, 9), -maximum_filter1d(-q, 9)) if (q > 0).any() != (q < 0).any() else q; g = maximum_filter1d(q.clip(0), 9) - maximum_filter1d((-q).clip(0), 9); L_ = G1(maximum_filter1d(lim[a:b], 31), 8., mode='nearest'); move[a:b] = np.clip(move[a:b] + G1(g, 5., mode='nearest'), -L_, L_)
    for a, b in zip(at, at[1:]): f = np.minimum(np.arange(b - a), np.arange(b - a)[::-1]) / 12.; move[a:b] *= np.clip(f, 0, 1)            # roads still meet at their ends
    for p_, q_, by in NUDGE: i, u0, u1 = where(R, p_, q_); u0, u1 = u0 * STEP, u1 * STEP; k = np.arange(at[i + 1] - at[i]) * STEP; move[at[i]:at[i + 1]] += by * np.clip(np.minimum(k - u0 + 40, u1 + 40 - k) / 40, 0, 1)
    for r, a, b in zip(R, at, at[1:]): r['c'] = r['c'] + r['n'] * move[a:b, None]
    say(f'roads moved apart: {(np.abs(move) > .1).sum() * STEP / 1e3:.1f} km of road by more than 10 cm, most {np.abs(move).max():.2f} m')


def centre(R, N):
    """On the Harbour Bridge the four middle lanes lie exactly between the trusses; the paint in the photo, half hidden by the steel, led them up to 50 cm astray."""
    import bridge as B
    for r in R:
        e = r['c'] - B.O; s = e @ B.U; mid = -1.5 - (s - 100) * .0218 + (B.WEST + B.EAST) / 2 - .0022 * (s - 700); off = mid - e @ B.W; on = (s > 560) & (s < 1040) & (np.abs(off) < 2.)
        if on.sum() < 50: continue
        f = np.clip(np.minimum(s - 540, 1060 - s) / 70, 0, 1) * (np.abs(off) < 2.5); f = f * f * (3 - 2 * f); r['c'] = r['c'] + B.W * (off * f)[:, None]; say(f'bridge: middle lanes moved by up to {np.abs(off * f).max():.2f} m')


def tidy(D, G, road, R):
    """Footbridges whose handrails or roof came out as a second deck lose it; bridges that no road of ours uses are carried on to the bank, where the laser's label stops short of it."""
    lanes = [q for r in R for q in parts(r, np.ones(len(r['h']), bool), .6)]; LI, LH = np.concatenate([q[0] for q in lanes]), np.concatenate([q[1] for q in lanes]); pad = 12; keep = []; gone = far = 0
    for n, d in enumerate(D):
        y, x = np.nonzero(d['m']); own = d['road'][y, x].mean(); lone = own < .02
        if lone and len(y) < 200 and np.median(d['h'][y, x] - G[np.clip(y + d['o'][1] - Y0, 0, NY - 1), np.clip(x + d['o'][0] - X0, 0, NX - 1)]) > 7: gone += 1; continue                 # the rib of an arch, a sign bridge
        if lone:                                    # mostly over another such sheet, less than 4.6 m up
            for e in D:
                if e is d: continue
                p, q = y + d['o'][1] - e['o'][1], x + d['o'][0] - e['o'][0]; k = (p >= 0) & (q >= 0) & (p < e['m'].shape[0]) & (q < e['m'].shape[1]); k[k] &= e['m'][p[k], q[k]]
                if k.mean() > .5 and 0 < np.median(d['h'][y[k], x[k]] - e['h'][p[k], q[k]]) < 4.6: break
            else: e = None
            if e is not None: gone += 1; continue
        if own < .5:
            m = np.pad(d['m'], pad); o = d['o'] - pad; h = np.pad(d['h'], pad, 'edge'); dist, idx = distance_transform_edt(~m, return_indices=True); ys, xs = np.mgrid[0:m.shape[0], 0:m.shape[1]]; gy, gx = np.clip(ys + o[1] - Y0, 0, NY - 1), np.clip(xs + o[0] - X0, 0, NX - 1); g, r = G[gy, gx], road[gy, gx]; hx = h[idx[0], idx[1]]; near = (dist > 0) & (dist <= 10)
            land = near & (np.abs(hx - g) < .8) & ~r; full = cv2.morphologyEx((m | land).astype('u1'), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0; new = full & near & (g < hx + .8) & ~(r & (hx - g < 5.5)); k = cv2.connectedComponents((new | m).astype('u1'))[1]; new &= np.isin(k, np.unique(k[m])); full_h = np.full(NX * NY, np.nan); full_h[(gy * NX + gx)[new]] = hx[new]; dz = full_h[LI] - LH; hit = np.zeros(NX * NY, bool); hit[LI[(dz > -.6) & (dz < 5.5)]] = True; new &= ~hit[gy * NX + gx]; new = cv2.morphologyEx((new | m).astype('u1'), cv2.MORPH_OPEN, np.ones((5, 5), 'u1')) > 0; new &= ~m & ~hit[gy * NX + gx]; lone_land = new & land; eb = cv2.distanceTransform(np.pad((new | m).astype('u1'), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]; a = np.maximum(np.clip(dist / 6, 0, 1), np.clip((5. - eb) / 4, 0, 1)); hn = np.where(new & (np.abs(hx - g) < .8), hx * (1 - a) + g * a, hx); far += int(new.sum()); d = d | dict(o=o, h=np.where(m, h, hn).astype('f4'), m=m | new, road=np.pad(d['road'], pad))
        keep.append(d)
    say(gone, 'false upper decks taken out;', far, 'square metres added where bridges reach the bank'); return keep


def main():
    R = pickle.load(open(DATA / 'roads.pkl', 'rb')); N = pickle.load(open(DATA / 'net.pkl', 'rb')); G0 = dem(); P = np.load(DATA / 'points.npz'); say('read')
    apart(R, N); centre(R, N)
    for (px, py), pr in FOLLOW:                     # streets whose own heights disagree where they meet: there they take the surveyed ground's
        gs = gaussian_filter(G0, 2.)
        for r in R: d = np.hypot(*(r['c'] - (px, py)).T); f = np.clip((pr + 10 - d) / 10, 0, 1); f = f * f * (3 - 2 * f); near = np.abs(look(gs, r['c']) - r['h']) < 2; f *= near; q = [look(gs, r['c'] + r['n'] * s * 3.) for s in (-1, 1)]; r['h'] = r['h'] * (1 - f) + look(gs, r['c']) * f; r['x'] = r['x'] * (1 - f) + np.clip((q[1] - q[0]) / 6, -.07, .07) * f
    for r in R:                                     # what lies on the ground, what stands clear of it, what is covered
        g = look(G0, r['c']); tun = np.array([N[o]['tunnel'] for o in r['own']]); long = tun & (near_(tun, 101) > 100); n = len(g)
        if long.any():                              # Victoria Park Tunnel: no survey inside, so as deep as the land above needs, 7 % at most
            k = np.flatnonzero(tun); a = np.minimum(r['h'], np.where(tun, g - HEAD, 1e9)); s = np.arange(n) * STEP; b = np.array([np.min(a[max(i - 200, 0):i + 201] + .07 * np.abs(s[max(i - 200, 0):i + 201] - s[i])) for i in range(n)]); m = np.zeros(n, bool); m[max(k[0] - 60, 0):k[-1] + 60] = True
            from scipy.ndimage import gaussian_filter1d as G1
            f = np.clip(np.minimum(np.arange(n) - (k[0] - 60), (k[-1] + 60) - np.arange(n)) / 20, 0, 1); r['h'] = r['h'] * (1 - f) + G1(b, 12) * f; say('tunnel floor', round(r['h'][k].min(), 1), 'm, land above', round(g[k].min(), 1), 'm, steepest', round(abs(np.gradient(r['h'], STEP))[k].max(), 3))
        d = r['h'] - g; lev = np.where((d > CLEAR), 1, np.where((d < -COVER), -1, 0)); lev[(lev == -1) & r['ok']] = 0
        q = cv2.morphologyEx((lev == 1).astype('u1')[None], cv2.MORPH_CLOSE, np.ones((1, 9), 'u1'))[0] > 0; lev[q] = 1; q = cv2.morphologyEx((lev == -1).astype('u1')[None], cv2.MORPH_CLOSE, np.ones((1, 15), 'u1'))[0] > 0; lev[q & (lev != 1)] = -1; q = cv2.morphologyEx((lev == 1).astype('u1')[None], cv2.MORPH_OPEN, np.ones((1, 5), 'u1'))[0] > 0; lev[(lev == 1) & ~q] = 0; r['lev'] = lev
    # a road at ground level right over another one: the lower one is still covered there
    c, h, n, w, l = (np.concatenate([r[k] for r in R]) for k in ('c', 'h', 'n', 'w', 'lev')); t = np.concatenate([r['t'] for r in R]); tree = cKDTree(c); add = 0
    for r in R:
        hit = np.zeros(len(r['h']))
        for o in (-.42, -.2, 0, .2, .42): p = r['c'] + r['n'] * (r['w'] * o)[:, None]; d, j = tree.query(p, 24, distance_upper_bound=14.); ok = np.isfinite(d); j = np.where(ok, j, 0); e = p[:, None] - c[j]; ok &= (np.abs((e * t[j]).sum(2)) < STEP) & (np.abs((e * n[j]).sum(2)) < w[j] / 2) & (h[j] - r['h'][:, None] > 4.6) & (h[j] - r['h'][:, None] < 9) & (l[j] == 0); hit += ok.any(1)
        k = (near_(hit > 0, 3) > 0) & (r['lev'] == 0) & (near_(r['lev'] == -1, 41) > 0); add += int(k.sum()); r['lev'][k] = -1
    say(add * STEP, 'm more of road under cover, below another road')
    # a road that passes over another one is a bridge there, also where the land beside it is as high: one ground cannot hold both, and the seal hung down like a wall across the lower road
    from roads import seal_width
    l = np.concatenate([r['lev'] for r in R]); add = 0; lw = np.concatenate([seal_width(N, r) for r in R])
    for r in R:
        hit = np.zeros(len(r['h']), bool)
        for o in (-.3, 0, .3): p = r['c'] + r['n'] * (r['w'] * o)[:, None]; d, j = tree.query(p, 30, distance_upper_bound=16.); ok = np.isfinite(d); j = np.where(ok, j, 0); e = p[:, None] - c[j]; dh = r['h'][:, None] - h[j]; hit |= (ok & (np.abs((e * t[j]).sum(2)) < STEP) & (np.abs((e * n[j]).sum(2)) < w[j] / 2 + 1.) & (dh > 2.5) & (dh < 20) & (l[j] == 0)).any(1)
        for sd in (-1, 1):                          # or if only the edges of their lanes lie over one another
            p = r['c'] + r['n'] * (sd * seal_width(N, r) / 2)[:, None]; d, j = tree.query(p, 30, distance_upper_bound=16.); ok = np.isfinite(d); j = np.where(ok, j, 0); e = p[:, None] - c[j]; dh = r['h'][:, None] - h[j]; hit |= (ok & (np.abs((e * t[j]).sum(2)) < STEP) & (np.abs((e * n[j]).sum(2)) < lw[j] / 2 + .5) & (dh > 2.5) & (dh < 20) & (l[j] == 0)).any(1)
        k = (near_(hit, 5) > 0) & (r['lev'] == 0); add += int(k.sum()); r['lev'][k] = 1
    say(add * STEP, 'm more of road on a deck, above another road')
    say('km on the ground, on decks, covered:', [round(sum((r['lev'] == l).sum() for r in R) * STEP / 1e3, 1) for l in (0, 1, -1)])
    # decks: laser cells and road cells, joined where they touch at the same height
    m = P['k'] == 17; p, z = P['p'][m].astype('f8'), P['z'][m].astype('f8'); arch = np.hypot(*(p - ARCH[0]).T) < ARCH[1]; top_ = np.zeros(len(p), bool); top_[arch] = np.abs(z[arch] - np.concatenate([r['h'] for r in R])[cKDTree(np.concatenate([r['c'] for r in R])).query(p[arch])[1]]) > 2.; p, z = p[~top_], z[~top_]; say(int(top_.sum()), 'points of the Harbour Bridge\'s steel and piers left out of the decks'); q = np.round(p).astype(int); m = (q[:, 0] >= X0) & (q[:, 0] <= X1) & (q[:, 1] >= Y0) & (q[:, 1] <= Y1); q, z = q[m], z[m]; c = (q[:, 1] - Y0) * NX + q[:, 0] - X0; o = np.lexsort((z, c)); c, z = c[o], z[o]; b = np.r_[True, (np.diff(c) > 0) | (np.diff(z) > 1.2)]; gid = np.cumsum(b) - 1; cnt = np.bincount(gid); cell = c[b]; med = np.bincount(gid, z) / cnt; ok = (cnt >= 2) & (med - G0.ravel()[cell] > .8); A = [cell[ok]], [med[ok]], [np.full(ok.sum(), .01)]
    for r in R:
        s = r['lev'] == 1; s = near_(s, LAP + 1) > 0; i, h, w = ribbon(r, s); A[0].append(i); A[1].append(h); A[2].append(w)
    C, H, W = map(np.concatenate, A); o = np.lexsort((H, C)); C, H, W = C[o], H[o], W[o]; b = np.r_[True, (np.diff(C) > 0) | (np.diff(H) > 1.)]; gid = np.cumsum(b) - 1; C = C[b]; H = np.bincount(gid, H * W) / np.bincount(gid, W); W = np.bincount(gid, W); say(len(C), 'deck cells')
    e = []; first = np.searchsorted(C, C, 'left')
    for d in (1, NX, NX + 1, NX - 1):
        for k in range(3):                          # up to three sheets over one another at a place
            j = np.searchsorted(C, C + d, 'left') + k; m = j < len(C); m[m] &= C[j[m]] == C[m] + d; m[m] &= np.abs(H[j[m]] - H[m]) < .55; e.append(np.c_[np.flatnonzero(m), j[m]])
    e = np.vstack(e); n, lab = connected_components(sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(C), len(C))), False); size = np.bincount(lab); D = []
    cuts = 0
    for l in np.argsort(-size):
        if size[l] < 60: break
        k = lab == l; x, y = C[k] % NX + X0, C[k] // NX + Y0; h, w = H[k], W[k]; dup = np.diff(np.sort(C[k])) == 0; o = np.array([x.min() - 3, y.min() - 3]); sh = (y.max() - o[1] + 4, x.max() - o[0] + 4); g = np.zeros(sh); v = np.zeros(sh); g[y - o[1], x - o[0]] = h; v[y - o[1], x - o[0]] = w; have = v > 0; mask = cv2.morphologyEx(have.astype('u1'), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0; mask = cv2.morphologyEx(mask.astype('u1'), cv2.MORPH_OPEN, np.ones((3, 3))) > 0
        idx = distance_transform_edt(~have, return_distances=False, return_indices=True); full = g[tuple(idx)]; soft = gaussian_filter(np.where(have, full, 0), 1.5) / np.maximum(gaussian_filter(have.astype(float), 1.5), 1e-6); rr = v > .015; sr = gaussian_filter(np.where(rr, full, 0), 1.5) / np.maximum(gaussian_filter(rr.astype(float), 1.5), 1e-6); soft = np.where(rr, np.where(np.abs(sr - full) < .3, sr, full), soft); a = np.clip(v / .4, 0, 1); full = np.where(have, a * full + (1 - a) * np.where(have, soft, full), full); rd = v > .015
        if rd.any(): dr, ir = distance_transform_edt(~rd, return_indices=True); fr = full[ir[0], ir[1]]; a = np.clip((4. - dr) / 1.5, 0, 1) * (np.abs(fr - full) < .8); full = np.where(rd, full, full * (1 - a) + gaussian_filter(np.where(dr < 6, fr, full), 1.) * a)         # past the seal a deck goes on as the road does, not as the laser's odd points
        # one sheet can hold two roads at different heights, joined by a steep strip of odd points: the strip goes, each side keeps its own height
        e = cv2.dilate(full, np.ones((3, 3))) - cv2.erode(full, np.ones((3, 3))); steep = mask & (e > .62) & (v < .1); sn, sl, ss, _ = cv2.connectedComponentsWithStats(steep.astype('u1')); steep &= ss[sl, 4] > 8; cuts += int(steep.sum())
        if steep.any(): mask = cv2.morphologyEx((mask & ~steep).astype('u1'), cv2.MORPH_OPEN, np.ones((3, 3), 'u1')) > 0; mask |= v >= .1; ix = distance_transform_edt(~mask, return_distances=False, return_indices=True); full = full[ix[0], ix[1]]
        D.append(dict(o=o, h=full.astype('f4'), m=mask, road=rd, twice=int(dup.sum())))
    say('square metres of deck steeper than any road taken out:', cuts); D.sort(key=lambda d: -int(d['m'].sum())); say(len(D), 'decks of', round(sum(d['m'].sum() for d in D) / 1e4, 1), 'hectares; biggest', [int(d['m'].sum()) for d in D[:8]], 'cells doubled inside one deck:', sum(d['twice'] for d in D))
    # ground: the roads' own shape, eased into the land over 3 m past the seal
    S, V, B, BH = np.zeros(NX * NY), np.zeros(NX * NY), np.zeros(NX * NY), np.zeros(NX * NY); rib = [q for r in R for q in parts(r, r['lev'] == 0, 1.5)]              # stretch by stretch: a road can lie beside itself, and one stretch names a place only once
    # between two roads the ground is shared out halfway between their lanes, so that a wall there stands clear of both
    ribl = [q for r in R for q in parts(dict(r, w=seal_width(N, r)), r['lev'] == 0, 2.9)]; assert len(ribl) == len(rib)
    def rank(i, q): o = np.argsort(q[0]); k = np.searchsorted(q[0][o], i).clip(0, len(o) - 1); return np.where(q[0][o][k] == i, q[2][o][k], 0.)
    for (i, h, w), rn in zip(rib, ribl):                # who is deepest inside its own seal owns the place; others are mixed in only where they agree with it, or two roads with a wall between them would become one slope
        q = w * np.exp(-np.abs(h - G0.ravel()[i]) / .12) + 1e-9 * w + 10 * rank(i, rn); k = q > B[i]; BH[i[k]] = h[k]; B[i[k]] = q[k]                 # and the measured ground says which of two is right
    for i, h, w in rib: k = np.abs(h - BH[i]) < .45; np.add.at(S, i[k], (h * w)[k]); np.add.at(V, i[k], w[k])
    m = V > 0; road = m.reshape(NY, NX); RH = np.where(m, S / np.maximum(V, 1e-9), 0).reshape(NY, NX); dist, idx = distance_transform_edt(~road, return_indices=True); near = dist < 6; diff = (RH - G0)[idx[0], idx[1]]; f = np.clip(1 - dist / 3, 0, 1); f = f * f * (3 - 2 * f); small = np.abs(diff) < .6; G = np.where(road, RH, np.where(near & small, G0 + diff * f, G0)).astype('f4'); say('ground: roads moved it by', round(float(np.abs((RH - G0)[road]).mean()) * 100, 1), 'cm on average')
    sm = cv2.bilateralFilter(G.astype('f4'), 9, .22, 2.2); inner = cv2.erode(road.astype('u1'), np.ones((3, 3), 'u1')) > 0; say('seal smoothed, moved by', round(float(np.abs(sm - G)[inner].mean() * 1000), 1), 'mm on average, 99.9 % under', round(float(np.percentile(np.abs(sm - G)[inner], 99.9) * 100), 1), 'cm'); G = np.where(inner, sm, G).astype('f4')         # where roads run into one another; real steps stay
    was = road.copy()
    for (px, py), pr in PADS:
        q = int(pr) + 12; i, j = int(py - Y0), int(px - X0); sl = np.s_[i - q:i + q, j - q:j + q]; yy, xx = np.mgrid[sl]; dd = np.hypot(xx + X0 - px, yy + Y0 - py); w = np.clip((pr + 2 - dd) / min(5, pr), 0, 1) * ((~was[sl]) | (pr > 5)); G[sl] = G[sl] * (1 - w) + gaussian_filter(np.where(was[sl], RH[sl], G[sl]), 2.5) * w; road[sl] |= dd < pr + 1.2
    for d in D:                                     # a deck comes in to land at the ground's own height
        y, x = np.nonzero(d['m']); a, b = y + d['o'][1] - Y0, x + d['o'][0] - X0; k = (a >= 0) & (a < NY) & (b >= 0) & (b < NX); y, x, a, b = y[k], x[k], a[k], b[k]; k = (np.abs(d['h'][y, x] - G[a, b]) < .3) & road[a, b]; d['h'][y[k], x[k]] = G[a[k], b[k]]
    D = tidy(D, G, road, R)
    under = np.zeros((NY, NX), bool)                # where the ground steps up onto a roof over a covered road: the mouth, to be left open
    for r in R: i, _, _ = ribbon(r, near_(r['lev'] == -1, 5) > 0, .8); under.ravel()[i] = True
    np.savez(DATA / 'layers.npz', G=G, road=road, under=under, G0=G0); pickle.dump(D, open(DATA / 'decks.pkl', 'wb')); pickle.dump(R, open(DATA / 'roads2.pkl', 'wb'))
    s = cv2.normalize(np.gradient(gaussian_filter(G, 1))[1], None, 60, 200, cv2.NORM_MINMAX, cv2.CV_8U) if 0 else np.clip(130 + 60 * (np.gradient(G)[1] - np.gradient(G)[0]), 0, 255).astype('u1'); im = np.repeat(s[..., None], 3, 2); rng = np.random.default_rng(1); im[road] = im[road] // 2
    for d in reversed(D): y, x = np.nonzero(d['m']); im[y + d['o'][1] - Y0, x + d['o'][0] - X0] = rng.integers(70, 255, 3)
    im[under] = (0, 0, 255); cv2.imwrite(str(OUT / 'decks.png'), im[::-1][900:3700, 1300:4300]); say('done')


if __name__ == '__main__': main()
