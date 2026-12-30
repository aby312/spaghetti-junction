"""The junction as an original-Assetto-Corsa track, which ACECM's converter turns into an EVO one: python src/build.py -> out/ac/spaghetti_nz
Writer and materials come from the Scenic Drive project (C:/Projects/scenic-drive-nz/src)."""
import json, pathlib, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).parent)); from world import *; from paths import OUT, ID, NAME
OUT_ = OUT; HERE = [m for m in ('paths', 'layers', 'roads', 'points') if m in sys.modules]; KEEP = {m: sys.modules.pop(m) for m in HERE}; sys.modules['layers_'] = KEEP['layers']
sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); sys.argv = sys.argv[:1]; import ac as a, game as g
import triangle
from scipy.ndimage import gaussian_filter1d as G1
from scipy.spatial import Delaunay
T_ = 128; T0 = time.time(); lap = lambda w: print(f'{time.time() - T0:4.0f} s  {w}', flush=True); OUTD = OUT_ / 'ac' / ID; a.D = OUTD; g.H0 = 0.; ax = g.ax; g.ax = ax
a.KEY.update(road='ROAD', deck='ROAD', grass='GRASS', wall='WALL', yard='YARD'); cv2.setNumThreads(2)
TX = 'D:/Data/scenic-drive-nz/assets/tex/'


@functools.lru_cache(None)
def grain(name, k):
    i = (g.rgb(f'{TX}{name}_Diffuse.jpg', 1024)[..., :3].astype('f4') / 255) ** 2.2; q = i.mean(2); q = (1 + (q / cv2.blur(q, (301, 301)) - 1) * k).clip(.25, 1.8) * .5; return a.tex('grain_' + name, np.repeat((q.clip(0, 1) ** (1 / 2.2) * 255)[..., None], 3, 2))


def soil(name, t, kind):
    kind_, kind = kind, 'road' if kind == 'yard' else kind; d, m, mult = dict(road=('asphalt_02', .42, .9), grass=('leafy_grass', .5, .55))[kind]; gr = grain(d, .35 if kind == 'road' else .55); a.TEX.setdefault('mask_r', (np.full((16, 16, 3), (255, 0, 0), 'u1'), None))
    return a.mat(f'{name}_{kind_}', 'ksMultilayer', (.34, .30), [('txDiffuse', t), ('txMask', 'mask_r')] + [('txDetail' + c, gr) for c in 'RGBA'], multR=mult, multG=mult, multB=mult, multA=mult, magicMult=m, boh=0., **(dict(ksSpecular=.05, ksSpecularEXP=10.) if kind == 'road' else {}))


def colour(name, rgb, rough=.9, noise_=6, glow=0.):
    q = np.random.default_rng(len(name)).normal(0, noise_, (64, 64, 1)); m = a.plain(name, a.tex(name, (np.array(rgb, 'f4') + q).clip(0, 255).astype('u1').repeat(1, 0)), rough)
    if glow: a.MAT[m][2]['ksEmissive'] = glow
    return m


def put(name, V, T, U, mat, surface=None, up=False, **k):
    V = ax(np.asarray(V, float)); T = np.asarray(T); a.solid(name, V, np.asarray(U, float), [(mat, g.facing_up(V, T) if up else T)], surface, **k)


def rows(A, close=False):
    """Faces of a sheet of points, rows x columns."""
    r, c = A.shape[:2]; i, j = np.meshgrid(np.arange(r - 1), np.arange(c - 1), indexing='ij'); q = (i * c + j).ravel(); return np.vstack([np.c_[q, q + 1, q + c + 1], np.c_[q, q + c + 1, q + c]])


def sweep(name, p, prof, mat, surface=None, period=4., ends=True, side=None):
    """A profile (sideways to the left, up) drawn along a line of points (x, y, z), its own flat faces."""
    p = np.asarray(p, float)
    if len(p) < 2: return
    t = np.gradient(p[:, :2], axis=0); t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]; n = np.c_[-t[:, 1], t[:, 0]]; s = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]; V, T, U, b = [], [], [], 0; L = np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(prof), axis=0).T))]
    for k in range(len(prof) - 1):
        A = np.stack([np.c_[p[:, :2] + n * o, p[:, 2] + h] for o, h in prof[k:k + 2]], 1); V.append(A.reshape(-1, 3)); T.append(rows(A) + b); U.append(np.stack([np.repeat(s[:, None], 2, 1) / period, np.repeat(-L[None, k:k + 2], len(p), 0) / period], -1).reshape(-1, 2)); b += 2 * len(p)
    put(name, np.vstack(V), np.vstack(T), np.vstack(U), mat, surface)


def runs(ok, least=2):
    k = np.flatnonzero(ok); return [q for q in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1) if len(q) >= least] if len(k) else []


JOBS = {}
def want(name, job): JOBS[name] = job; a.TEX[name] = None


DDS = DATA / 'dds'; DDS.mkdir(exist_ok=True); LOCK = {}
def packed(name):
    """The writer's own packing with this project's cache instead of Scenic Drive's."""
    import hashlib, os, threading
    im, cover = a.TEX[name]
    if hasattr(im, 'stat') or im.shape[0] % 4 or im.shape[1] % 4: return PACKED(name)
    k = hashlib.blake2b(np.ascontiguousarray(im).tobytes() + repr((im.shape, cover)).encode(), digest_size=12).hexdigest(); c = DDS / f'{k}.dds'
    with LOCK.setdefault(k, threading.Lock()):
        if not c.exists():
            old = a.SHARED / 'cache' / f'ac_{k}.dds'
            if name in JOBS and old.exists(): __import__('shutil').move(str(old), str(c))      # put there by mistake on 30 Dec 2026
            else: w = c.with_suffix('.part'); w.write_bytes(a.dds(im, cover)); w.replace(c)
    return c.read_bytes()


PACKED = a.packed; a.packed = packed


def painted():
    import pickle as pk, subprocess; sys.modules.update(KEEP); import pictures; f = OUT_ / 'jobs.pkl'; pk.dump(list(JOBS.values()), open(f, 'wb')); print('   ' + subprocess.run([sys.executable, str(pathlib.Path(__file__).parent / 'pictures.py'), str(f)], check=True, capture_output=True, text=True).stdout.strip()); s = pictures.stamp()
    with ThreadPoolExecutor(6) as ex: ims = list(ex.map(lambda j: cv2.imread(str(pictures.where(j, s)))[..., ::-1], JOBS.values()))
    for n, im in zip(JOBS, ims): a.TEX[n] = (im, None)
    lap('pictures painted')


def green():
    """Grass, scrub and bare earth by the colour of the aerial photo, on the 1 m lattice; everything else is hard ground and grips like it."""
    f = DATA / 'green.npy'
    if not f.exists():
        from world import photo; im = photo(X0 - .5, Y0 - .5, X0 + NX - .5, Y0 + NY - .5, 1.)[::-1].astype('f4'); im = cv2.GaussianBlur(im, (0, 0), 1.5); r, g_, b = np.moveaxis(im, 2, 0); l = im.mean(2) + 1; m = ((g_ - (r + b) / 2) / l > .035) | ((r - b) / l > .16) | (l < 3); np.save(f, cv2.medianBlur(m.astype('u1'), 5) > 0)
    return np.load(f)


def land():
    """The ground as triangles, fine where it is rough or a road, coarse where it is even; a picture for each 128 m."""
    H = G.copy()
    for d in D:                                            # where a deck comes in to land it lies on top
        y, x = np.nonzero(d['m']); yy, xx = y + d['o'][1] - Y0, x + d['o'][0] - X0; k = (yy >= 0) & (yy < NY) & (xx >= 0) & (xx < NX); y, x, yy, xx = y[k], x[k], yy[k], xx[k]; deep = cv2.distanceTransform(np.pad(d['m'].astype('u1'), 1), cv2.DIST_L2, 5)[1:-1, 1:-1][y, x]; k = np.abs(d['h'][y, x] - H[yy, xx]) < .35; H[yy[k], xx[k]] = d['h'][y, x][k] - np.clip((deep[k] - 2.) * .03, 0, .06)
    dist = cv2.distanceTransform((~ROAD).astype('u1'), cv2.DIST_L2, 5); keep = np.zeros(H.shape, bool); keep[::32, ::32] = True; keep[-1, ::32] = keep[::32, -1] = keep[-1, -1] = True; tol = np.where(dist < 1.5, .02, np.where(dist < 30, .15, np.where(dist < 150, .4, 1.2)))
    for l in (16, 8, 4, 2, 1):
        c = H[::2 * l, ::2 * l]; ny, nx = H[::l, ::l].shape; y, x = np.mgrid[0:ny, 0:nx] / 2; q = map_coordinates(c, [y.clip(0, c.shape[0] - 1), x.clip(0, c.shape[1] - 1)], order=1); keep[::l, ::l] |= np.abs(H[::l, ::l] - q) > tol[::l, ::l]
    keep[::2, ::2] |= ROAD[::2, ::2]; edge = cv2.morphologyEx(ROAD.astype('u1'), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0; keep |= edge; keep[::8, ::8] |= dist[::8, ::8] < 60; y, x = np.nonzero(keep); p = np.c_[x + X0, y + Y0].astype(float); T = Delaunay(p + np.random.default_rng(0).uniform(-1e-4, 1e-4, p.shape)).simplices; z = H[y, x]; c = p[T].mean(1); i = tuple(np.round(c[:, ::-1] - (Y0, X0)).astype(int).T); hi = z[T].max(1) - z[T].min(1); floor = np.full(H.shape, np.nan)
    from layers_ import ribbon
    for q in R:
        lv = q['lev'] == -1
        if lv.any(): m, h, _ = ribbon(q, lv, .95); o = floor.ravel(); o[m] = np.fmin(o[m], h)
    f = floor[i]; T = T[~(np.isfinite(f) & (z[T].min(1) < np.nan_to_num(f) + 4.6))]; c = p[T].mean(1); i = tuple(np.round(c[:, ::-1] - (Y0, X0)).astype(int).T); road = ROAD[i]; lap(f'ground: {len(p)} points, {len(T)} faces')
    V = np.c_[p, z]; nn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); T = T[np.linalg.norm(nn, axis=1) > 1e-3] if 0 else T; steep = (np.abs(nn[:, 2]) < .5 * np.linalg.norm(nn, axis=1)) & (dist[i] < 14) & (z[T].max(1) - z[T].min(1) > 1.2)       # over 60 degrees beside a road: a retaining wall
    if steep.any():
        q = V[T[steep]]; hn = nn[steep][:, :2] / np.maximum(np.hypot(*nn[steep][:, :2].T), 1e-9)[:, None]; ang = np.round(np.arctan2(hn[:, 1], hn[:, 0]) / (np.pi / 8)) * np.pi / 8; al = np.c_[-np.sin(ang), np.cos(ang)]; u = (q[:, :, :2] * al[:, None]).sum(2) / 3.2; uu = np.stack([u, -q[:, :, 2] / 3.2], -1)
        c_ = np.floor(q.mean(1)[:, :2] / 200).astype(int)
        for k in np.unique(c_, axis=0): m = (c_ == k).all(1); put('retaining', q[m].reshape(-1, 3), np.arange(m.sum() * 3).reshape(-1, 3), uu[m].reshape(-1, 2), RIBBED, 'wall', up=True)
    T = T[~steep]; c = c[~steep]; i = tuple(v[~steep] for v in i); road = road[~steep]; t = np.floor(c / T_).astype(int); key = (t[:, 0] + 100) * 1000 + t[:, 1] + 100; o = np.argsort(key, kind='stable'); u, s = np.unique(key[o], return_index=True); jobs = []
    for k, f in zip(u, np.split(o, s[1:])):
        x0, y1 = (k // 1000 - 100) * T_, (k % 1000 - 99) * T_; near = dist[max(y1 - T_ - Y0, 0):max(y1 - Y0, 1), max(x0 - X0, 0):max(x0 + T_ - X0, 1)].min(); jobs.append((x0, y1, f, .125 if near < 25 else .5 if near < 350 else 2.))
    soft_ = green()[i]
    for x0, y1, f, r in jobs:
        n = f'g_{x0}_{y1}'.replace('-', 'm'); want(n, (x0, y1, T_, T_, r, None, None))
        for kind, m in (('road', road[f]), ('yard', ~road[f] & ~soft_[f]), ('grass', ~road[f] & soft_[f])):
            if m.any(): q, inv = np.unique(T[f[m]], return_inverse=True); put('land', V[q], inv.reshape(-1, 3), np.c_[(V[q, 0] - x0) / T_, (y1 - V[q, 1]) / T_], soil(n, n, kind), kind, up=True)
    lap(f'ground in {len(jobs)} tiles')


def outline(d):
    """Edges of a deck, smoothed, anticlockwise outside and clockwise round holes."""
    s = 4; m = cv2.resize(d['m'].astype('f4'), None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR); m = (cv2.GaussianBlur(m, (0, 0), 3.2) > .5).astype('u1'); c, h = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); out = []
    for q, k in zip(c, h[0]):
        if len(q) < 60 or (k[3] >= 0 and cv2.contourArea(q) < 40 * s * s): continue
        p = (q[:, 0].astype(float) + .5) / s - .5 + d['o']; p = G1(p, 5., axis=0, mode='wrap'); L = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T))]; n = max(int(L[-1] / 1.5), 6); w = np.linspace(0, L[-1], n, endpoint=False); p = np.vstack([p, p[:1]]); p = np.c_[np.interp(w, L, p[:, 0]), np.interp(w, L, p[:, 1])]; area = .5 * (p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum(); hole = k[3] >= 0; out.append((p if (area > 0) != hole else p[::-1], hole))
    return out


def depth(p, z):
    """How thick a deck may be here: 1.35 m, less where a road runs close below, so that 4.5 m stay free."""
    d, j = TREE.query(p, 24, distance_upper_bound=13.); ok = np.isfinite(d); j = np.where(ok, j, 0); e = p[:, None] - SC[j]; v = np.abs((e * SN[j]).sum(2)); u = np.abs((e * ST[j]).sum(2)); g = z[:, None] - SH[j] - np.abs(SX[j]) * v; ok &= (v < SW[j] / 2 + 2.) & (u < 6) & (g > 2.5); return np.clip(np.where(ok, g - 4.5, 9).min(1), .3, 1.35)


def inlane(p, z): return within(p, z, .3, lanes=True, flat=1.3)                  # nothing solid may stand here


TURN = cat(lambda r: np.array([N[o]['name'].startswith('Turn') for o in r['own']]))
RAIL = [(0., 1.05), (.28, 1.05), (.34, .35), (.42, 0.)]                        # a parapet's inner face and top; outside at 0
BARRIER = [(.34, -.5), (.32, 0.), (.24, .3), (.13, .95), (-.13, .95), (-.24, .3), (-.32, 0.), (-.34, -.5)]


def decks():
    for n, d in enumerate(D):
        E = outline(d); P, S, holes, b = [], [], [], 0
        for p, hole in E:
            P.append(p); k = np.arange(len(p)); S.append(np.c_[k, np.roll(k, -1)] + b); b += len(p)
            if hole: q = p.mean(0); holes.append(q)
        edge = np.vstack(P); H, W = d['m'].shape; y, x = np.mgrid[0:H, 0:W]; k = cv2.erode(d['m'].astype('u1'), np.ones((3, 3))) > 0; k &= (x + y) % 2 == 0; inner = np.c_[x[k], y[k]].astype(float) + d['o']; far = cKDTree(edge).query(inner)[0] > .7; A = dict(vertices=np.vstack([edge, inner[far]]), segments=np.vstack(S)); A |= dict(holes=np.array(holes)) if holes else {}; t = triangle.triangulate(A, 'p'); p, T = t['vertices'], t['triangles']; z = deck(d, p); lo, hi = p.min(0), p.max(0); size = np.ceil((hi - lo) / 4) * 4; res = .125 if max(size) < 256 else .25; big = 4096 * res
        c = p[T].mean(1); cell = np.floor((c - lo) / 256).astype(int); V = np.c_[p, z]; own = pick(d)
        for q in np.unique(cell, axis=0):
            f = (cell == q).all(1); x0, y1 = lo + q * 256 - 1 + (0, 0), lo[1] + (q[1] + 1) * 256 + 1; x0 = x0[0]; pp = p[np.unique(T[f])]; w = np.minimum(np.ceil((pp.max(0) - (x0, 0))[0] / 8) * 8, 264); y0 = pp[:, 1].min() - 1; y1 = pp[:, 1].max() + 1; h = np.ceil((y1 - y0) / 8) * 8; nm = f'd_{n}_{q[0]}_{q[1]}'; res = .125 if max(w, h) <= 256 else .25; want(nm, (float(x0), float(y1), float(w), float(h), res, n, tuple(int(2 ** round(np.log2(v / res))) for v in (w, h)))); i, inv = np.unique(T[f], return_inverse=True); put('deck', V[i], inv.reshape(-1, 3), np.c_[(V[i, 0] - x0) / w, (y1 - V[i, 1]) / h], soil(nm, nm, 'road'), 'deck', up=True)
        thick = depth(p, z); air = z - ground(p) > .9; under = T[air[T].all(1)]                        # underside
        if len(under): i, inv = np.unique(under, return_inverse=True); W_ = V[i] - np.c_[0 * z[i], 0 * z[i], thick[i]]; f = inv.reshape(-1, 3); q = ax(W_); m = np.cross(q[f[:, 1]] - q[f[:, 0]], q[f[:, 2]] - q[f[:, 0]])[:, 1] > 0; f[m] = f[m][:, ::-1]; a.solid('under', q, W_[:, :2] / 6, [(CONC2, f)], None)
        for p, hole in E:                                                          # parapets, not where the deck meets the ground
            z0 = deck(d, p); z = G1(z0, 3., mode='wrap'); fall = z - ground(p); th = G1(depth(p, z), 4., mode='wrap'); t = np.roll(p, -1, 0) - np.roll(p, 1, 0); t /= np.hypot(*t.T)[:, None]; inn = p + np.c_[-t[:, 1], t[:, 0]] * 1.6; free = ~within(p - np.c_[-t[:, 1], t[:, 0]] * 1.2, z, 0., flat=.7); ok = (fall > .75) & free & ~inlane(p, z) & ~inlane(p, z0) & ~inlane(p, z0 - 1.6); c = np.r_[np.arange(len(p)), 0]; ok_ = ok[c]
            for q in runs(ok_): q = c[q]; L = np.c_[p[q], z[q]]; sweep('parapet', L, [(0., -.3), (0., 1.05)] + RAIL[1:] + [(.42, -.25)], CONC, 'wall'); t_ = th[q]; B = np.stack([np.c_[p[q], z[q] - .28], np.c_[p[q], z[q] - t_ - .02]], 1); put('fascia', B.reshape(-1, 3), np.vstack([rows(B), rows(B)[:, ::-1]]), np.stack([np.repeat(np.arange(len(q))[:, None] * .4, 2, 1), np.repeat([[0, .35]], len(q), 0)], -1).reshape(-1, 2), CONC2)
        piers(d, own)
    lap(f'{len(D)} decks')


def pick(d):
    """Stations of the roads that this deck carries."""
    x, y = np.round(SC - d['o']).astype(int).T; H, W = d['m'].shape; k = (x >= 0) & (y >= 0) & (x < W) & (y < H) & (SL == 1); k[k] &= d['m'][y[k], x[k]]; i = np.flatnonzero(k); return i[np.abs(deck(d, SC[i]) - SH[i]) < .5]


def piers(d, own):
    """A round column pair every 30 m where nobody drives below. Places are by rule, not surveyed."""
    for r in np.unique(SR[own]):
        i = own[SR[own] == r]
        for j in i[8::15]:
            for s in ((-.28, .28) if SW[j] > 11 else (0.,)):
                p = SC[j] + SN[j] * s * SW[j]; z = SH[j] + SX[j] * s * SW[j]; b = ground(p[None])[0]
                if z - b < 3.5: continue
                near = TREE.query_ball_point(p, 14.); e = p - SC[near]; clash = any((abs(v) < SW[q] / 2 + 1.1) and abs(u) < 2 and SH[q] < z - 2 for q, u, v in zip(near, (e * ST[near]).sum(1), (e * SN[near]).sum(1)))
                if clash: continue
                w = np.linspace(0, 2 * np.pi, 13); c = np.c_[np.cos(w), np.sin(w)] * .65; A = np.stack([np.c_[p + c, np.full(13, b - .5)], np.c_[p + c, np.full(13, z - 1.3)]], 1); put('pier', A.reshape(-1, 3), rows(A), np.stack([np.repeat(w[:, None] / 2, 2, 1), np.repeat([[0, (z - b) / 4]], 13, 0)], -1).reshape(-1, 2), CONC2, 'wall')
            t, n = ST[j], SN[j]


def covered():
    """Covered roads: floor, cream walls with a strip of light along the top, dark roof (Victoria Park Tunnel, and the slatted covers near Karangahape and Union Street)."""
    for r_, r in enumerate(R):
        for q in runs(r['lev'] == -1, 3):
            q = np.arange(max(q[0] - 2, 0), min(q[-1] + 3, len(r['c']))); c, h, x, n = r['c'][q], r['h'][q], r['x'][q], r['n'][q]; w = r['w'][q] / 2 + .9; o = np.linspace(-1, 1, 7); A = np.stack([np.c_[c + n * (w * s)[:, None], h + x * w * s] for s in o], 1); lev = r['lev'][q]; A[lev != -1, :, 2] -= .03; s = q * STEP; U = np.stack([np.repeat(o[None] * .5 + .5, len(q), 0) * 2, np.repeat(s[:, None] / 8, 7, 1)], -1); a.tex('tunnel_road', paint_plain()); put('floor', A.reshape(-1, 3), rows(A), U.reshape(-1, 2), soil('tunnel_road', 'tunnel_road', 'road'), 'road', up=True)
            top_ = np.minimum(5.7, np.maximum(ground(c) - h - .4, 5.1)); inn = q[lev == -1]
            for sd in (1, -1):
                e = c + n * (sd * w)[:, None]; z = h + x * sd * w; ok = (lev == -1) & ~within(e, z, -.3, skip=np.full(len(e), r_), flat=1.2) & ~within(e, z, .15, skip=np.full(len(e), r_), lanes=True, flat=1.2)
                for k in runs(ok):
                    prof = [(0., 0.), (-.25 * sd, .3), (-.1 * sd, 1.)]; sweep('kerbwall', np.c_[e[k], z[k]], prof if sd < 0 else prof[::-1], CONC2, 'wall'); B = np.stack([np.c_[e[k], z[k] + .9], np.c_[e[k], z[k] + top_[k]]], 1); f = rows(B); put('tunnelwall', B.reshape(-1, 3), f if sd < 0 else f[:, ::-1], np.stack([np.repeat(s[k][:, None] / 4, 2, 1), np.repeat([[1., 0.]], len(k), 0)], -1).reshape(-1, 2), CREAM, 'wall'); m = n[k] * -sd; B = np.stack([np.c_[e[k] + m * .06, z[k] + top_[k] - 1.05], np.c_[e[k] + m * .06, z[k] + top_[k] - .85]], 1); put('lightstrip', B.reshape(-1, 3), f if sd < 0 else f[:, ::-1], np.zeros((len(k) * 2, 2)), LIGHT)
            B = np.stack([np.c_[c + n * w[:, None], h + x * w + top_], np.c_[c - n * w[:, None], h - x * w + top_]], 1)[lev == -1]; f = rows(B); q3 = ax(B.reshape(-1, 3)); m = np.cross(q3[f[:, 1]] - q3[f[:, 0]], q3[f[:, 2]] - q3[f[:, 0]])[:, 1] > 0; f[m] = f[m][:, ::-1]; put('roof', B.reshape(-1, 3), f, B.reshape(-1, 3)[:, :2] / 5, DARK)
    lap('covered roads')


def paint_plain(): X, Y = np.meshgrid(np.arange(512) / 32, np.arange(256) / 32); v = 56 * (1 + .03 * soft(X, Y, .3, 2)); return np.stack([v, v, v * 1.01], -1).astype('u1')


def edges():
    """Concrete barriers along the outside of motorway and ramps on the ground, and between opposite carriageways."""
    r_ = .5; m = np.zeros((int(NY / r_), int(NX / r_)), 'u1'); st = 1500; tot = 0.
    for y in range(0, m.shape[0], st):
        for x in range(0, m.shape[1], st): h, w = min(st, m.shape[0] - y), min(st, m.shape[1] - x); m[m.shape[0] - y - h:m.shape[0] - y, x:x + w] = ribbons(X0 + x * r_, Y0 + (y + h) * r_, (h, w), r_, (0,), grow=.55)[...] > .5
    c, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for q in c:
        if len(q) < 24: continue
        p = np.c_[X0 + (q[:, 0, 0] + .5) * r_, Y0 + (m.shape[0] - q[:, 0, 1] - .5) * r_]; p = G1(p, 4., axis=0, mode='wrap'); p = p[::4]; z = ground(p); j = TREE.query(p, 12, distance_upper_bound=14.)[1]; j = np.where(j < len(SC), j, 0); zz = np.abs(SH[j] - z[:, None]) < 1.5; e = np.abs(((p[:, None] - SC[j]) * SN[j]).sum(2)) - SW[j] / 2; e = np.where(zz & (SL[j] == 0), e, 99); b = e.argmin(1); near = j[np.arange(len(p)), b]; ok = SKIND[near] & (e.min(1) < 2.5) & ~within(p, z, .1, flat=1.2) & ~inlane(p, z)
        for d in D: xy = np.round(p - d['o']).astype(int); H, W = d['m'].shape; k = (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < W) & (xy[:, 1] < H); k[k] &= d['m'][xy[k, 1], xy[k, 0]]; k[k] &= np.abs(deck(d, p[k]) - z[k]) < .9; ok &= ~k
        ok &= ~UNDER[tuple(np.round(p[:, ::-1] - (Y0, X0)).astype(int).clip(0, (NY - 1, NX - 1)).T)]; e_ = p - SC[near]; zr = SH[near] + SG[near] * (e_ * ST[near]).sum(1) + SX[near] * (e_ * SN[near]).sum(1); i = np.r_[np.arange(len(p)), 0]
        if 1.6 * len(p) < 30 or abs((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum()) / 2 < 45: continue                     # a scrap between two ramps
        for k in runs(ok[i], 6): k = i[k]; sweep('barrier', np.c_[p[k], G1(zr[k], 2., mode='nearest')], BARRIER[::-1], CONC, 'wall'); tot += 2. * len(k)
    med = 0.
    for r in range(len(R)):                                # opposite carriageways with no gap between them: one wall down the middle
        i = np.flatnonzero((SR == r) & SKIND & (SL >= 0) & ~TURN); d, j = TREE.query(SC[i], 60, distance_upper_bound=24.); ok = np.isfinite(d); j = np.where(ok, j, 0); e = SC[j] - SC[i][:, None]; v = (e * SN[i][:, None]).sum(2); u = (e * ST[i][:, None]).sum(2); ok &= (np.abs(u) < 1.6) & ((ST[j] * ST[i][:, None]).sum(2) < -.8) & SKIND[j] & ~TURN[j] & (v < 0) & (np.abs(SH[j] - SH[i][:, None]) < 1.) & (-v < (SW[j] + SW[i][:, None]) / 2 + .6); v = np.where(ok, v, -99); b = v.argmax(1); jj = j[np.arange(len(i)), b]; has = ok.any(1) & (SR[jj] > r); gap = v.max(1); mid = -(SW[i] / 2) + ((-gap) - SW[jj] / 2 - SW[i] / 2) * -.5; p = SC[i] + SN[i] * mid[:, None]; p = np.where(has[:, None], p, SC[i]); has &= ~inlane(p, SH[i])
        for k in runs(has, 5): q = np.c_[G1(p[k], 3., axis=0, mode='nearest'), 0 * k]; q[:, 2] = top(q[:, :2], SH[i[k]]) - .03; sweep('median', q, BARRIER[::-1], CONC, 'wall'); med += STEP * len(k)
    lap(f'{tot / 1e3:.1f} km of barrier, {med / 1e3:.1f} km of it down the middle besides')


def lines():
    """White paint: both edges and broken lines between lanes, 3 m on and 7 m off; none inside another road that has the right of way."""
    V, T, U, b = [], [], [], 0
    def stripe(p, z, n, w, cut):
        nonlocal b
        for k in cut:
            if len(k) < 2: continue
            A = np.stack([np.c_[p[k] + n[k] * w / 2, z[k, 0]], np.c_[p[k] - n[k] * w / 2, z[k, 1]]], 1); V.append(A.reshape(-1, 3)); T.append(rows(A) + b); U.append(np.zeros((2 * len(k), 2)) + .5); b += 2 * len(k)
    for r_, r in enumerate(R):
        s = np.arange(0, (len(r['c']) - 1) * STEP, 1.); i = s / STEP; at = lambda v: np.interp(i, np.arange(len(r['c'])), v); c = np.c_[at(r['c'][:, 0]), at(r['c'][:, 1])]; n = np.c_[at(r['n'][:, 0]), at(r['n'][:, 1])]; h, x, w = at(r['h']), at(r['x']), at(seal(r)); k0 = np.round(i).astype(int); own = r['own'][k0]; lan = np.array([N[o]['lanes'] for o in own]); rank = lan * 1000 + np.array([N[o]['kind'] in BIG for o in own]) * 10000 - r_; big = np.array([N[o]['kind'] in BIG for o in own]); lev = r['lev'][k0]; both = ~np.array([N[o]['one'] for o in own])
        def lay(o, wide, on, clip):
            p = c + n * o[:, None]; z = h + x * o; ok = on & ~clip(p, z); zz = np.empty((len(p), 2))
            for q, sd in ((0, .5), (1, -.5)): e = p + n * sd * wide; y = h + x * (o + sd * wide); zz[:, q] = np.where(lev == -1, y, top(e, y)) + .012
            stripe(p, zz, n, wide, runs(ok))
        for sd in (1, -1): lay(sd * (w / 2 - .05), .15, big, lambda p, z: within(p, z, -.25, skip=np.full(len(p), r_), lanes=True))
        for L in np.unique(lan):
            for j in range(1, L): o = w * (j / L - .5); mid = both & (2 * j == L); lay(o, .12, (lan == L) & (mid | (s % 10 < 3.01)), lambda p, z: within(p, z, .2, lanes=True, rank=rank))
    V, T = np.vstack(V), np.vstack(T); c = np.floor(V[T].mean(1)[:, :2] / 200).astype(int)      # in blocks: a mesh is switched off by the distance to its middle
    for n, q in enumerate(np.unique(c, axis=0)): i, inv = np.unique(T[(c == q).all(1)], return_inverse=True); put(f'lines_{n}', V[i], inv.reshape(-1, 3), np.full((len(i), 2), .5), WHITE, up=True, shadow=False)
    lap(f'{len(T) // 2} pieces of paint')


def lamps():
    """Single-arm lamp posts every 45 m on the left (as in the films; places by rule)."""
    n = 0; P = []
    for r_, r in enumerate(R):
        for k in range(12, len(r['c']) - 5, 23):
            if N[r['own'][k]]['kind'] != 'motorway' or r['lev'][k] < 0: continue
            o = r['w'][k] / 2 + .75; p = r['c'][k] + r['n'][k] * o; z = r['h'][k] + r['x'][k] * o
            if within(p[None], np.array([z]), .5)[0] or (len(P) and min(np.hypot(*(np.array(P) - p).T)) < 25): continue
            P.append(p); z = top(p[None], np.array([z]))[0]; q = np.array([[0, -.2], [0, 11.6]]); w = np.linspace(0, 2 * np.pi, 6); c = np.c_[np.cos(w), np.sin(w)]; A = np.stack([np.c_[p + c * .11, np.full(6, z - .4)], np.c_[p + c * .06, np.full(6, z + 11.5)]], 1); put('pole', A.reshape(-1, 3), rows(A), np.zeros((12, 2)), STEEL, 'wall'); d = -r['n'][k]; t = r['t'][k]; e = lambda s, u, y: np.r_[p + d * s + t * u, z + y]
            for a0, a1, u, y0, y1, m in ((0, 2.6, .05, 11.4, 11.9, STEEL), (2.3, 3.1, .14, 11.8, 11.95, STEEL)): B = np.array([e(a0, -u, y0), e(a0, u, y0), e(a1, u, y1), e(a1, -u, y1)]); put('arm', B, [[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]], np.zeros((4, 2)), m)
            n += 1
    lap(f'{n} lamp posts')


def board(name, text, sub=''):
    from PIL import Image, ImageDraw, ImageFont
    f = lambda s: ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', s); im = Image.new('RGB', (512, 256), (0, 88, 52)); d = ImageDraw.Draw(im); d.rounded_rectangle((8, 8, 503, 247), 18, outline=(245, 245, 245), width=6); L = text.split('\n')[:3]; s = 62 if len(L) < 3 else 54
    while max(d.textlength(t, f(s)) for t in L) > 460: s -= 2
    for i, t in enumerate(L): d.text((256, 128 + (i - (len(L) - 1) / 2) * (s + 10)), t, (250, 250, 250), f(s), 'mm')
    return a.plain(name, a.tex(name, np.array(im)), .6)


def gantries():
    """A truss across the road where a ramp leaves, with green boards that say where it goes (destinations from OpenStreetMap; layout made up)."""
    n = 0; done = []; seen = {}
    for r_, r in enumerate(R):
        for q in np.unique(r['own']):
            w = N[q]
            if not w['to'] or w['kind'] not in BIG: continue
            k = int(np.flatnonzero(r['own'] == q)[0]) + 6
            if k > len(r['c']) - 4 or r['lev'][k] < 0 or (done and min(np.hypot(*(np.array(done) - r['c'][k]).T)) < 45): continue
            c, m, t, wd = r['c'][k], r['n'][k], r['t'][k], r['w'][k] / 2 + 1.; hi = [SH[j] for j in TREE.query_ball_point(c, 9.) if SH[j] > r['h'][k] + 3]
            ov = [deck(d, c[None])[0] for d in D if (lambda e: (e > 1).all() and e[0] < d['m'].shape[1] - 2 and e[1] < d['m'].shape[0] - 2 and d['m'][max(int(e[1]) - 6, 0):int(e[1]) + 7, max(int(e[0]) - 6, 0):int(e[0]) + 7].any())(c - d['o'])]
            if hi or any(o > r['h'][k] + 2 for o in ov): continue
            done.append(c); z = r['h'][k]; E = [c + m * wd, c - m * wd]
            if within(np.array(E), np.full(2, z), .1, flat=1.).any(): continue
            for e in E: zb = top(e[None], np.array([z]))[0]; box(np.r_[e, zb - .4], np.r_[e, z + 7.6], .28, STEEL, 'wall')
            for u, y in ((.0, 6.4), (.0, 7.5)): box(np.r_[E[0] + t * u, z + y], np.r_[E[1] + t * u, z + y], .16, STEEL)
            L = np.linspace(0, 1, max(int(2 * wd / 1.4), 3)); [box(np.r_[E[0] + (E[1] - E[0]) * a0, z + (6.4 if i % 2 else 7.5)], np.r_[E[0] + (E[1] - E[0]) * a1, z + (7.5 if i % 2 else 6.4)], .07, STEEL) for i, (a0, a1) in enumerate(zip(L, L[1:]))]
            tx = w['to'].replace(';', '\n'); mt = seen.setdefault(tx, board(f'board_{len(seen)}', tx)); s = min(2.2, wd - .8); f = -t; B = np.array([np.r_[c + m * s * sd - t * .25, z + y] for sd, y in ((1, 5.9), (-1, 5.9), (-1, 8.1), (1, 8.1))]); put('board', B, [[0, 1, 2], [0, 2, 3]], [[0, 1], [1, 1], [1, 0], [0, 0]], mt); put('boardback', B + np.r_[t * .06, 0], [[0, 2, 1], [0, 3, 2]], np.zeros((4, 2)), DARK); n += 1
    lap(f'{n} gantries, {len(seen)} different boards')


def box(p, q, w, mat, surface=None):
    d = q - p; d /= np.linalg.norm(d); u = np.cross(d, (0, 0, 1.) if abs(d[2]) < .9 else (1., 0, 0)); u /= np.linalg.norm(u); v = np.cross(d, u); c = [(1, 1), (-1, 1), (-1, -1), (1, -1), (1, 1)]
    A = np.stack([np.stack([p + (u * x + v * y) * w / 2, q + (u * x + v * y) * w / 2]) for x, y in c]); V = np.concatenate([A[i:i + 2].reshape(-1, 3) for i in range(4)]); T = np.vstack([np.array([[0, 1, 3], [0, 3, 2]]) + 4 * i for i in range(4)]); m = V.mean(0); nn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); k = ((V[T].mean(1) - m) * nn).sum(1) < 0; T[k] = T[k][:, ::-1]; put('box', V, T, np.zeros((16, 2)), mat, surface)


def ribbed():
    """Cream concrete with upright ribs, as beside the tunnel's ramps in the films; streaks from the rain."""
    x = np.arange(256) / 256; rib = .5 + .5 * np.tanh(6 * np.sin(2 * np.pi * x * 5)); r_ = np.random.default_rng(3); st = cv2.GaussianBlur(r_.normal(size=(256, 256)).astype('f4'), (0, 0), sigmaX=2, sigmaY=40); st /= st.std(); im = np.array([176, 168, 146], 'f4') * (.70 + .30 * rib[None, :, None]) * (1 + .05 * st[..., None]) + r_.normal(0, 4, (256, 256, 1)); return im.clip(0, 255).astype('u1')


def facade(k):
    """Made-up building fronts: 4 windows wide and 4 floors high."""
    r = np.random.default_rng(k); base = [(196, 190, 178), (150, 150, 148), (120, 98, 84), (205, 203, 198), (86, 98, 108), (168, 158, 140)][k]; im = np.full((256, 256, 3), base, 'f4') + r.normal(0, 4, (256, 256, 1)); glass = (52, 62, 72) if k != 4 else (74, 98, 116)
    for i in range(4):
        for j in range(4): y0, x0 = i * 64 + (14 if k != 4 else 4), j * 64 + (10 if k not in (3, 4) else 3); im[y0:i * 64 + 52, x0:(j + 1) * 64 - (10 if k not in (3, 4) else 3)] = np.array(glass) * r.uniform(.75, 1.35)
    return im.clip(0, 255).astype('u1')


def town():
    Z = pickle.load(open(DATA / 'town.pkl', 'rb')); F = [a.plain(f'front_{k}', a.tex(f'front_{k}', facade(k)), .6) for k in range(6)]; B = {}; n = 0; rng = np.random.default_rng(5)
    for b in Z['buildings']:
        p = b['p']; p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > .2]]; area = .5 * (p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum()
        if len(p) < 3 or abs(area) < 15 or b['tags'].get('building') in ('roof', 'bridge') or b['tags'].get('man_made') == 'tower': continue
        p = p if area > 0 else p[::-1]; gz = ground(p); lev = b['tags'].get('building:levels', ''); h = b['z'] if b['z'] else gz.min() + (float(lev) * 3.3 if lev.replace('.', '').isdigit() else 7.)
        if h - gz.min() < 2.3 or within(np.vstack([p, p.mean(0)[None]]), np.r_[gz, gz.mean()], -.5, flat=4.).any(): continue
        k = int(rng.integers(0, 6)) if h - gz.min() > 9 else int(rng.choice([0, 2, 3, 5])); q = np.vstack([p, p[:1]]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; lo = gz.min() - .5
        A = np.stack([np.stack([np.c_[q[i:i + 2], np.full(2, y)] for y in (lo, h)], 1) for i in range(len(p))]).reshape(-1, 3); f = np.vstack([np.array([[0, 2, 3], [0, 3, 1]]) + 4 * i for i in range(len(p))]); u = np.stack([np.stack([np.c_[s[i:i + 2] / 12.8, np.full(2, -y / 13.2)] for y in (lo, h)], 1) for i in range(len(p))]).reshape(-1, 2); t = triangle.triangulate(dict(vertices=p, segments=np.c_[np.arange(len(p)), np.roll(np.arange(len(p)), -1)]), 'p')
        if 'triangles' not in t: continue
        c = tuple(np.floor(p.mean(0) / 250).astype(int)); B.setdefault((c, F[k]), []).append((A, f, u)); v = t['vertices']; B.setdefault((c, ROOF[int(rng.integers(0, 3))]), []).append((np.c_[v, np.full(len(v), h)], t['triangles'], v / 6)); n += 1
    for (c, m), L in B.items(): b = np.cumsum([0] + [len(x[0]) for x in L]); put('house', np.vstack([x[0] for x in L]), np.vstack([x[1] + o for x, o in zip(L, b)]), np.vstack([x[2] for x in L]), m, up=m in ROOF)
    lap(f'{n} buildings'); tower(); trees(Z['trees'])


def tower():
    """Sky Tower, 328 m, by its published height; the shape by eye."""
    from pyproj import Transformer; from world import DATA as _; x, y = Transformer.from_crs(4326, 2193, always_xy=True).transform(174.76219, -36.84846); p = np.array([x - 1756800., y - 5919400.]); b = ground(p[None])[0]; S = [(0, 6), (170, 6), (182, 13), (186, 14.5), (194, 14.5), (197, 11), (204, 10), (220, 8), (224, 4.5), (232, 4), (236, 2.2), (270, 1.6), (272, .9), (328, .35)]; w = np.linspace(0, 2 * np.pi, 25); A = np.stack([np.c_[p + np.c_[np.cos(w), np.sin(w)] * r, np.full(25, b + h)] for h, r in S], 1); put('skytower', A.reshape(-1, 3), rows(A)[:, ::1], np.zeros((A.shape[0] * A.shape[1], 2)), CONC3)


def trees(P):
    """Every crown the laser saw, as two crossed pictures; kinds by height, not surveyed."""
    S = json.loads(a.CARD_SIZE.read_text()); info = json.loads(str(np.load(a.PLANTS)['info'])); rng = np.random.default_rng(2); kinds = {'low': ['coprosma0', 'whitey1', 'karamu0'], 'mid': ['pohu0', 'mahoe1', 'kanuka0', 'pohu2', 'karamu1'], 'high': ['pohu1', 'spread0', 'kohe0', 'kanuka1', 'norfolk0']}; z = ground(P[:, :2]); bad = within(P[:, :2], z, 1.2, flat=25.); 
    for d in D: xy = np.round(P[:, :2] - d['o']).astype(int); H, W = d['m'].shape; k = (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < W) & (xy[:, 1] < H); k[k] &= d['m'][xy[k, 1], xy[k, 0]]; bad |= k
    P, z = P[~bad], z[~bad]; B = {}
    for (x, y, h), g_ in zip(P, z):
        q = kinds['low' if h < 4 else 'mid' if h < 10 else 'high']; s = q[int(rng.integers(len(q)))]; m, w = a.CARD(s, np.ones(3) * 1.0, S[s]); f = (h * 1.05) / w; w2 = w * f * rng.uniform(.9, 1.15) / 2; t = rng.uniform(0, np.pi); c = (int(x // 120), int(y // 120)); Q = []
        for q in (t, t + np.pi / 2): u = np.array([np.cos(q), np.sin(q)]) * w2; Q += [[x - u[0], y - u[1], g_ - .1], [x + u[0], y + u[1], g_ - .1], [x + u[0], y + u[1], g_ + w * f], [x - u[0], y - u[1], g_ + w * f]]
        B.setdefault((c, m), []).append(np.array(Q))
    for (c, m), L in B.items():
        V = np.vstack(L); k = len(L); T = (np.arange(2 * k)[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3); V3 = ax(V); a.add('plants', V3, np.tile((0., .8, .6), (len(V), 1)), np.tile([[0, 1], [1, 1], [1, 0], [0, 0]], (2 * k, 1)).astype(float), T, m, 0., 1500., shadow=True)
    lap(f'{len(P)} trees')


if __name__ == '__main__':
    OUTD.mkdir(parents=True, exist_ok=True); CONC = colour('concrete', (158, 154, 145)); CONC2 = colour('concrete_dark', (128, 125, 118)); CONC3 = colour('concrete_pale', (196, 194, 188)); CREAM = colour('cream', (206, 192, 156)); RIBBED = a.plain('ribbed', a.tex('ribbed', ribbed()), .9); LIGHT = colour('lightstrip', (255, 236, 190), glow=3.); DARK = colour('dark', (40, 40, 40)); STEEL = colour('steel', (150, 153, 155), .6); WHITE = colour('white_paint', (226, 226, 220), .8, 4); ROOF = [colour('roof_a', (118, 118, 116)), colour('roof_b', (150, 150, 148)), colour('roof_c', (104, 84, 76))]
    land(); decks(); covered(); edges(); lines(); lamps(); gantries(); town()
    painted(); import routes; E = routes.make(sys.modules[__name__]); lap('routes')
    with ThreadPoolExecutor(6) as ex: [None for _ in ex.map(lambda n: len(a.packed(n)), list(a.TEX))]
    lap('pictures packed'); a.write(OUTD / f'{ID}.kn5', E); a.ini(OUTD / 'models.ini', [('MODEL_0', dict(FILE=f'{ID}.kn5', POSITION='0,0,0', ROTATION='0,0,0'))]); lap('written')
