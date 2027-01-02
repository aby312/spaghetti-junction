"""The junction as an original-Assetto-Corsa track, which ACECM's converter turns into an EVO one: python src/build.py -> out2/ac/spaghetti_nz
Writer and materials come from the Scenic Drive project (C:/Projects/scenic-drive-nz/src)."""
import json, os, pathlib, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).parent)); from world import *; import rims; from paths import OUT, ID, NAME
OUT_ = OUT; HERE = [m for m in ('paths', 'layers', 'roads', 'points') if m in sys.modules]; KEEP = {m: sys.modules.pop(m) for m in HERE}; sys.modules['layers_'] = KEEP['layers']
sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); sys.argv = sys.argv[:1]; import ac as a, game as g
import triangle
from scipy.ndimage import gaussian_filter1d as G1
from scipy.spatial import Delaunay
T_ = 128; T0 = time.time(); lap = lambda w: print(f'{time.time() - T0:4.0f} s  {w}', flush=True); OUTD = OUT_ / ('original' if os.environ.get('ORIGINAL') else 'ac') / ID; a.D = OUTD; g.H0 = 0.; ax = g.ax; g.ax = ax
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
    V = ax(np.asarray(V, float)); T = np.asarray(T); T = g.facing_up(V, T) if up else T; parts = [(mat, T)]
    if mat in SOUTH:                                       # faces out of the sun nearly all day: the same picture under a name of its own, made warmer for EVO (evo_look.py)
        c = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); l = np.maximum(np.linalg.norm(c, axis=1), 1e-12); s = (c[:, 2] / l > .2) & (np.abs(c[:, 1]) / l < .75); parts = [(m, t) for m, t in ((mat, T[~s]), (SOUTH[mat], T[s])) if len(t)]
    a.solid(name, V, np.asarray(U, float), parts, surface, **k)


SOUTH = {}
def twin(m): s, t, p, tx = a.MAT[m]; a.MAT[m + '_south'] = (s, t, dict(p), list(tx)); SOUTH[m] = m + '_south'; return m


def rows(A, close=False):
    """Faces of a sheet of points, rows x columns."""
    r, c = A.shape[:2]; i, j = np.meshgrid(np.arange(r - 1), np.arange(c - 1), indexing='ij'); q = (i * c + j).ravel(); return np.vstack([np.c_[q, q + 1, q + c + 1], np.c_[q, q + c + 1, q + c]])


def sweep(name, p, prof, mat, surface=None, period=4., tall=None):
    """A profile (sideways to the left, up) drawn along a line of points (x, y, z), its own flat faces. tall: share of the profile's height at every point."""
    p = np.asarray(p, float); f = np.ones(len(p)) if tall is None else tall
    if len(p) < 2: return
    t = np.gradient(p[:, :2], axis=0); t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]; n = np.c_[-t[:, 1], t[:, 0]]; s = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]; V, T, U, b = [], [], [], 0; L = np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(prof), axis=0).T))]
    for k in range(len(prof) - 1):
        A = np.stack([np.c_[p[:, :2] + n * o, p[:, 2] + (h * f if h > 0 else h)] for o, h in prof[k:k + 2]], 1); V.append(A.reshape(-1, 3)); T.append(rows(A) + b); U.append(np.stack([np.repeat(s[:, None], 2, 1) / period, np.repeat(-L[None, k:k + 2], len(p), 0) / period], -1).reshape(-1, 2)); b += 2 * len(p)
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
    if not f.exists() or np.load(f, mmap_mode='r').shape != (NY, NX):
        from world import photo; im = photo(X0 - .5, Y0 - .5, X0 + NX - .5, Y0 + NY - .5, 1.)[::-1].astype('f4'); im = cv2.GaussianBlur(im, (0, 0), 1.5); r, g_, b = np.moveaxis(im, 2, 0); l = im.mean(2) + 1; m = ((g_ - (r + b) / 2) / l > .035) | ((r - b) / l > .16) | (l < 3); np.save(f, cv2.medianBlur(m.astype('u1'), 5) > 0)
    return np.load(f)


def land():
    """The ground as triangles, fine where it is rough or a road, coarse where it is even, with the exact edge of the seal (rims.py) cut in: the road's height on one side of it, the land's on the other. A picture for each 128 m."""
    global RIMS, GROUND
    RIMS, ins = rims.make(); H, road_, edge_ = rims.land_height(RIMS, ins); was = H.copy()
    for d in D:                                            # where a deck comes in to land it lies on top
        y, x = np.nonzero(d['m']); yy, xx = y + d['o'][1] - Y0, x + d['o'][0] - X0; k = (yy >= 0) & (yy < NY) & (xx >= 0) & (xx < NX); y, x, yy, xx = y[k], x[k], yy[k], xx[k]; deep = cv2.distanceTransform(np.pad(d['m'].astype('u1'), 1), cv2.DIST_L2, 5)[1:-1, 1:-1][y, x]; k = d['h'][y, x] - H[yy, xx]; k = (np.abs(k) < .35) | ((k > -.9) & (k < 0) & ~road_[yy, xx]); H[yy[k], xx[k]] = d['h'][y, x][k] - np.maximum(np.clip((deep[k] - 2.) * .03, 0, .06), np.where(road_[yy, xx][k], 0., .035))
    yy, xx = np.nonzero(road_ & (edge_ < 3.2)); q = np.c_[xx + X0, yy + Y0].astype(float); rp_ = np.vstack([o['p'] for o in RIMS]); rz_ = np.concatenate([o['zr'] for o in RIMS]); rn_ = np.vstack([o['n'] for o in RIMS]); d_, j_ = cKDTree(rp_).query(q, 10); on = ((q[:, None] - rp_[j_]) * rn_[j_]).sum(2) > .4 * d_; k_ = np.where(on.any(1), on.argmax(1), 0); d_, j_ = d_[np.arange(len(q)), k_], j_[np.arange(len(q)), k_]; odd = np.abs(H[yy, xx] - rz_[j_]) > .3 + .09 * d_; odd &= ~within(q, H[yy, xx], 1.6, lanes=True, flat=.12); H[yy[odd], xx[odd]] = was[yy[odd], xx[odd]] = rz_[j_[odd]]; print('   road points that had the height of the road next door:', int(odd.sum()))
    for o in RIMS:                                         # a wall or bank under a bridge ends below the deck
        for d in D:
            q = np.round(o['p'] - d['o']).astype(int); h_, w_ = d['m'].shape; k = (q >= 0).all(1) & (q[:, 0] < w_) & (q[:, 1] < h_); k[k] &= cv2.dilate(d['m'].astype('u1'), np.ones((7, 7), 'u1'))[q[k, 1], q[k, 0]] > 0
            if k.any(): h = deck(d, o['p'][k]); hit = (h > o['zr'][k] + 2.5) & (o['zo'][k] > h - .4) & (o['zo'][k] < h + 2.); i_ = np.flatnonzero(k)[hit]; o['zo'][i_] = h[hit] - .4
    low = H - was; at = lambda g_, q: map_coordinates(g_, [q[:, 1] - Y0, q[:, 0] - X0], order=1, mode='nearest'); GROUND = H
    dist = cv2.distanceTransform((~road_).astype('u1'), cv2.DIST_L2, 5); keep = np.zeros(H.shape, bool); keep[::32, ::32] = True; keep[-1, ::32] = keep[::32, -1] = keep[-1, -1] = True; tol = np.where(dist < 1.5, .02, np.where(dist < 30, .15, np.where(dist < 150, .4, 1.2)))
    for l in (16, 8, 4, 2, 1):
        c = H[::2 * l, ::2 * l]; ny, nx = H[::l, ::l].shape; y, x = np.mgrid[0:ny, 0:nx] / 2; q = map_coordinates(c, [y.clip(0, c.shape[0] - 1), x.clip(0, c.shape[1] - 1)], order=1); keep[::l, ::l] |= np.abs(H[::l, ::l] - q) > tol[::l, ::l]
    keep[::2, ::2] |= road_[::2, ::2]; keep[::2, ::2] |= dist[::2, ::2] < 7; keep[::8, ::8] |= dist[::8, ::8] < 60; keep &= edge_ > .8
    cov = [q for q, a_ in rims.lines(rims.mask((-1,), .62)) if abs(a_) > 20]; cins = rims.inside_map(cov); cp = np.vstack(cov); keep &= (cKDTree(cp).query(np.c_[np.tile(np.arange(NX), NY) + X0, np.repeat(np.arange(NY), NX) + Y0], distance_upper_bound=.7)[0] > .69).reshape(NY, NX)
    y, x = np.nonzero(keep); rp = np.vstack([o['p'] for o in RIMS] + cov); n1 = len(rp); segs, b = [], 0
    for q in [o['p'] for o in RIMS] + cov: k = np.arange(len(q)); segs.append(np.c_[k, np.roll(k, -1)] + b); b += len(q)
    t = triangle.triangulate(dict(vertices=np.vstack([rp, np.c_[x + X0, y + Y0].astype(float)]), segments=np.vstack(segs)), 'pcQ'); p, T = t['vertices'], t['triangles'].astype(np.int64); n2 = n1 + len(x); new = np.arange(n2, len(p))
    zr = np.r_[np.concatenate([o['zr'] for o in RIMS]), ground(cp)]; zo = np.r_[np.concatenate([o['zo'] for o in RIMS]), at(H, cp)]; dl = at(low, rp); dl[len(zr) - len(cp):] = 0; zr, zo = zr + dl, zo + dl; near = cKDTree(rp).query(p[new])[1] if len(new) else np.zeros(0, int); zA = np.r_[zr, H[y, x], zr[near]]; zB = np.r_[zo, H[y, x], zo[near]]; free = np.r_[np.ones(n1, bool), np.zeros(len(x), bool), np.ones(len(new), bool)]; cls = np.r_[np.zeros(n1, bool), road_[y, x], np.zeros(len(new), bool)]
    c = p[T].mean(1); fr = free[T]; isroad = np.where(fr.all(1), rims.look(ins, c), (cls[T] & ~fr).any(1)); m = len(p); V = np.vstack([np.c_[p, zA], np.c_[p, zB]]); T = np.where((free[T] & ~isroad[:, None]), T + m, T); z = V[:, 2]
    from layers_ import ribbon
    floor = np.full(H.shape, np.nan)
    for q in R:
        lv = q['lev'] == -1
        if lv.any(): k, h, _ = ribbon(q, lv, 1.8); o = floor.ravel(); o[k] = np.fmin(o[k], h)
    i = tuple(np.round(c[:, ::-1] - (Y0, X0)).astype(int).clip(0, (NY - 1, NX - 1)).T); f = np.nan_to_num(floor[i], nan=-999.); open_ = rims.look(cins, c) & (z[T].min(1) < f + 4.9) & (~isroad | (z[T].max(1) > f + 1.2)); T, c, isroad = T[~open_], c[~open_], isroad[~open_]; i = tuple(v[~open_] for v in i); lap(f'ground: {len(p)} points, {len(T)} faces, {len(new)} crossings of edges')
    nn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); flip = nn[:, 2] < 0; T[flip] = T[flip][:, ::-1]; ln = np.maximum(np.linalg.norm(nn, axis=1), 1e-9); slope = np.abs(nn[:, 2]) / ln; soft_ = green()[i] | (TURNLAND[i] > .5); VN = np.zeros_like(V); nn[flip] *= -1; [np.add.at(VN, T[:, k_], nn) for k_ in range(3)]; VN /= np.maximum(np.linalg.norm(VN, axis=1), 1e-9)[:, None]; VN = ax(VN)
    hang = isroad & (slope < .5) & (z[T].max(1) - z[T].min(1) > 1.); print('   road faces hanging between two roads, left out:', int(hang.sum())); T, c, isroad, soft_, slope = T[~hang], c[~hang], isroad[~hang], soft_[~hang], slope[~hang]; i = tuple(v[~hang] for v in i)
    steep = ~isroad & (slope < .5) & (dist[i] < 60) & (z[T].max(1) - z[T].min(1) > 1.) & ~(soft_ & (slope > .33))                        # too steep for grass: plain rough concrete, evenly shaded
    si = np.flatnonzero(steep); lo3 = np.repeat(z[T[si]].min(1), 3); inl = within(V[T[si]].reshape(-1, 3)[:, :2], lo3, .15, lanes=True, flat=1.3, only=(SI > 3) & (SI < np.array([len(r_['c']) for r_ in R])[SR] - 4)).reshape(-1, 3).any(1); drop = np.zeros(len(T), bool); drop[si[inl]] = True; print('   bank faces with a foot in a lane, left out:', int(inl.sum())); T, c, isroad, soft_, steep = T[~drop], c[~drop], isroad[~drop], soft_[~drop], steep[~drop]
    shade = np.zeros(H.shape, bool)                        # under a bridge steep ground keeps the look of the ground: concrete-grey scraps there looked like broken slabs
    for d in D: y, x = np.nonzero(d['m']); yy, xx = y + d['o'][1] - Y0, x + d['o'][0] - X0; k = (yy >= 0) & (yy < NY) & (xx >= 0) & (xx < NX); yy, xx = yy[k], xx[k]; k = d['h'][y[k], x[k]] > H[yy, xx] + 2.; shade[yy[k], xx[k]] = True
    steep &= ~cv2.dilate(shade.astype('u1'), np.ones((5, 5), 'u1'))[tuple(np.round(c[:, ::-1] - (Y0, X0)).astype(int).clip(0, (NY - 1, NX - 1)).T)].astype(bool)
    q_ = np.floor(c / 200).astype(int)
    for k in np.unique(q_[steep], axis=0): j, inv = np.unique(T[steep & (q_ == k).all(1)], return_inverse=True); put('bank', V[j], inv.reshape(-1, 3), np.c_[(V[j, 0] + V[j, 1]) / 5, -V[j, 2] / 3.5], CONC2, 'wall', N=VN[j])
    T, c, isroad, soft_ = T[~steep], c[~steep], isroad[~steep], soft_[~steep]; t = np.floor(c / T_).astype(int); key = (t[:, 0] + 100) * 1000 + t[:, 1] + 100; o = np.argsort(key, kind='stable'); u, s = np.unique(key[o], return_index=True); jobs = []
    wet_ = (WET[tuple(np.round(c[:, ::-1] - (Y0, X0)).astype(int).clip(0, (NY - 1, NX - 1)).T)] > 0) & ~isroad
    for k, f in zip(u, np.split(o, s[1:])):
        x0, y1 = (k // 1000 - 100) * T_, (k % 1000 - 99) * T_; near = dist[max(y1 - T_ - Y0, 0):max(y1 - Y0, 1), max(x0 - X0, 0):max(x0 + T_ - X0, 1)].min(); jobs.append((x0, y1, f, .125 if near < 25 else .5 if near < 350 else 2.))
    for x0, y1, f, r in jobs:
        n = f'g_{x0}_{y1}'.replace('-', 'm'); want(n, (x0, y1, T_, T_, r, None, None))
        for kind, m in (('road', isroad[f]), ('yard', ~isroad[f] & ~soft_[f] & ~wet_[f]), ('grass', ~isroad[f] & soft_[f] & ~wet_[f]), ('sea', wet_[f])):
            if m.any() and kind == 'sea': q, inv = np.unique(T[f[m]], return_inverse=True); put('sea', V[q], inv.reshape(-1, 3), V[q, :2] / 90, WATER, 'grass', up=True); continue
            if m.any(): q, inv = np.unique(T[f[m]], return_inverse=True); put('land', V[q], inv.reshape(-1, 3), np.c_[(V[q, 0] - x0) / T_, (y1 - V[q, 1]) / T_], soil(n, n, kind), kind, up=True, N=VN[q])
    lap(f'ground in {len(jobs)} tiles')


def aged(rgb, seed, streak=.11, joint=0):
    """Concrete that has stood in the rain: slow light and dark, runs from the top, pores, upright joints every `joint` of the picture."""
    r = np.random.default_rng(seed); nz = lambda sx, sy: (lambda q: q / q.std())(cv2.GaussianBlur(np.tile(r.normal(size=(512, 512)).astype('f4'), (3, 3)), (0, 0), sigmaX=sx, sigmaY=sy)[512:1024, 512:1024]); t = 1 + .05 * nz(40, 40) + .03 * nz(6, 6) + .03 * nz(1, 1) - streak * np.clip(nz(5, 70) - .6, 0, 2.2) - .13 * (nz(1.6, 1.6) > 2.7)
    if joint: x = np.arange(512); t = t * np.where((x % (512 // joint)) < 4, .55, 1.)[None] * (1 + .05 * (r.random(joint)[x * joint // 512] - .5))[None]
    return (np.array(rgb, 'f4') * np.clip(t, .35, 1.4)[..., None] * (1 - .02 * np.clip(nz(30, 30), 0, 2)[..., None] * (0, 0, 1))).clip(0, 255).astype('u1')


def folded():
    """Pale grey panels folded into light and dark wedges, as beside the ramps of Victoria Park Tunnel (docs/films.md): four panels to the picture."""
    y, x = np.mgrid[:512, :512] / 512.; k = np.floor(x * 4).astype(int); u = x * 4 - k; edge = np.where(k % 2 == 0, .30 + .35 * y, .62 - .35 * y); t = np.where(u < edge, 1.04, .80); t = np.where(np.abs(u - edge) < .012, .95, t) * np.where(u < .012, .62, 1.); return (aged((176, 176, 172), 8, .04).astype('f4') * t[..., None]).clip(0, 255).astype('u1')


def approach(p):
    """Beside the open ramps of the long tunnel."""
    out = np.zeros(len(p), bool)
    for r in R:
        for q in runs(r['lev'] == -1, 180):
            for e in (q[0], q[-1]): out |= np.hypot(*(p - r['c'][e]).T) < 330.
    return out


TOPPED = []
SCREEN = [([(947.5, 250.5), (953.7, 259.3), (969.5, 279.3), (980., 289.6)], (26.2, 26.4, 28.2, 28.6), None), ([(1295.4, -1520.0), (1299.6, -1524.2), (1303.8, -1528.5), (1307.9, -1532.6), (1312.1, -1536.7), (1316.4, -1540.6), (1320.8, -1544.6)], (83.16, 83.18, 83.21, 83.25, 83.28, 83.31, 83.33), 2.6)]           # end walls of overpasses, by hand: points, height of the top there, how deep (None: into the ground). The second closes the edge where the tall wall at Gillies Avenue becomes a viaduct. Under the Grafton Road overpass the ground's own walls were short scraps
def screens():
    for p, top_, deep in SCREEN:
        p = np.array(p); s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; w = np.arange(0, s[-1] + .01, 1.); q = np.c_[np.interp(w, s, p[:, 0]), np.interp(w, s, p[:, 1])]; hi = np.interp(w, s, top_); lo = ground(q) - 1.; lo = np.minimum(lo, np.min([ground(q + d) for d in ((1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5))], 0) - .3); lo = lo if deep is None else hi - deep; B = np.stack([np.c_[q, lo], np.c_[q, hi]], 1); F = rows(B); put('wing', B.reshape(-1, 3), np.vstack([F, F[:, ::-1]]), np.stack([np.repeat(w[:, None] / 7., 2, 1), -B[..., 2] / 7.], -1).reshape(-1, 2), PANEL, 'wall'); sweep('coping', np.c_[q, hi], [(.3, -.3), (.3, .2), (-.3, .2), (-.3, -.3)], CONC, 'wall')


def walls():
    """Retaining walls along the edge of the road, upright, ribs straight, with a coping on top."""
    tot = 0.
    for o in RIMS:
        w = o['wall']
        if not w.any(): continue
        r = 0 if w.all() else int(np.flatnonzero(~w)[0]); i = np.roll(np.arange(len(w)), -r); i = np.r_[i, i[0]]; s = np.r_[0, np.cumsum(np.hypot(*np.diff(o['p'][i], axis=0).T))]
        for k in runs(w[i], 2):
            k = np.arange(k[0] - (k[0] > 0 and not o['cut'][i[k[0] - 1]]), k[-1] + 1 + (k[-1] + 1 < len(i) and not o['cut'][i[min(k[-1] + 1, len(i) - 1)]])); j = i[k]; lo, hi = np.minimum(o['zr'][j], o['zo'][j]) - .35, np.maximum(o['zr'][j], o['zo'][j]) + .02; p = o['p'][j]
            for e_, n_ in ((0, 1), (-1, -2)):               # the strip runs one point past the wall; not up onto another road
                if abs(o['zr'][j[e_]] - o['zr'][j[n_]]) > 1.5: lo[e_], hi[e_] = lo[n_], hi[n_]
            inward = np.median(o['zo'][j] - o['zr'][j]) > 0; far_ = approach(p).mean() > .5 and inward; B = np.stack([np.c_[p, lo], np.c_[p, hi]], 1); F = rows(B); F = F if inward else F[:, ::-1]; q3 = ax(B.reshape(-1, 3)); nn = np.cross(q3[F[:, 1]] - q3[F[:, 0]], q3[F[:, 2]] - q3[F[:, 0]]).sum(0) if 0 else None
            f0 = np.cross(B.reshape(-1, 3)[F[:, 1]] - B.reshape(-1, 3)[F[:, 0]], B.reshape(-1, 3)[F[:, 2]] - B.reshape(-1, 3)[F[:, 0]]); want_ = o['n'][j][np.minimum(F.min(1) // 2, len(j) - 1)] * (1 if inward else -1)
            if (f0[:, :2] * want_).sum() < 0: F = F[:, ::-1]
            put('retaining', B.reshape(-1, 3), F, np.stack([np.repeat(s[k][:, None] / (9.6 if far_ else 7.), 2, 1), -np.stack([lo - hi, hi - hi], 1) / (hi - lo).max() if far_ else -np.stack([lo, hi], 1) / 7.], -1).reshape(-1, 2), FOLD if far_ else PANEL, 'wall'); q = np.c_[p, hi]
            if inward: sweep('coping', q, [(.22, -.3), (.22, .16), (-.22, .16), (-.22, -.3)], CONC, 'wall')
            tot += s[k[-1]] - s[k[0]]
    up_ = 0.
    for o in RIMS:                                         # on a wall between two carriageways stands a barrier, or a car from the upper one falls into the lower
        b = o['between'] & o['wall']; c_ = o['p'] - o['n'] * .2; b &= ~np.any([within(c_, h_, .2, lanes=True, flat=1.3) for h_ in (o['zo'], o['zr'])], 0)
        if not b.any(): continue
        i = np.roll(np.arange(len(b)), -int(np.flatnonzero(~b)[0]) if not b.all() else 0)
        for k in runs(b[i], 3): j = i[k]; q = np.c_[o['p'][j] - o['n'][j] * .2, np.maximum(o['zo'][j], o['zr'][j])]; TOPPED.append(q[:, :2]); rail('barrier', q, (True, True)); up_ += 1.6 * len(j)
    lap(f'{tot / 1e3:.1f} km of retaining wall, {up_:.0f} m of it between carriageways with a barrier on top')


def rail(name, q, ends=(True, True)):
    """A concrete barrier along points (x, y, z); a free end runs down to the ground over 6 m and is closed."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q[:, :2], axis=0).T))]; f = np.ones(len(q)); f = np.minimum(f, .22 + .78 * np.clip(s / 6, 0, 1)) if ends[0] else f; f = np.minimum(f, .22 + .78 * np.clip((s[-1] - s) / 6, 0, 1)) if ends[1] else f; sweep(name, q, BARRIER, CONC, 'wall', tall=f)
    t = np.gradient(q[:, :2], axis=0); t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]; n = np.c_[-t[:, 1], t[:, 0]]; pr = np.array(BARRIER)
    for e, k, d in ((ends[0], 0, -1), (ends[1], -1, 1)):
        if not e: continue
        A = np.c_[q[k, :2] + n[k] * pr[:, :1], q[k, 2] + np.where(pr[:, 1] > 0, pr[:, 1] * f[k], pr[:, 1])]; F = np.array([[0, i, i + 1] for i in range(1, len(pr) - 1)]); c = np.cross(A[F[:, 1]] - A[F[:, 0]], A[F[:, 2]] - A[F[:, 0]]).sum(0); F = F if (c[:2] @ t[k]) * d > 0 else F[:, ::-1]; put(name, A, F, pr / 4, CONC, 'wall')


def outline(d):
    """Edges of a deck, smoothed, anticlockwise outside and clockwise round holes."""
    s = 4; m = cv2.resize(d['m'].astype('f4'), None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR); m = (cv2.GaussianBlur(m, (0, 0), 3.2) > .5).astype('u1'); m = cv2.dilate(np.pad(m, 3), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))); c, h = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); out = []
    for q, k in zip(c, h[0]):
        if len(q) < 60 or (k[3] >= 0 and cv2.contourArea(q) < 40 * s * s): continue
        p = (q[:, 0].astype(float) - 3 + .5) / s - .5 + d['o']; p = G1(p, 5. if len(q) < 400 else 13., axis=0, mode='wrap'); L = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T))]; n = max(int(L[-1] / 1.5), 6); w = np.linspace(0, L[-1], n, endpoint=False); p = np.vstack([p, p[:1]]); p = np.c_[np.interp(w, L, p[:, 0]), np.interp(w, L, p[:, 1])]; area = .5 * (p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum(); hole = k[3] >= 0; out.append((p if (area > 0) != hole else p[::-1], hole))
    return out


def depth(p, z):
    """How thick a deck may be here: 1.35 m, less where a road runs close below, so that 4.5 m stay free."""
    d, j = TREE.query(p, 24, distance_upper_bound=13.); ok = np.isfinite(d); j = np.where(ok, j, 0); e = p[:, None] - SC[j]; v = np.abs((e * SN[j]).sum(2)); u = np.abs((e * ST[j]).sum(2)); g = z[:, None] - SH[j] - np.abs(SX[j]) * v; ok &= (v < SW[j] / 2 + 2.) & (u < 6) & (g > 2.5); return np.clip(np.where(ok, g - 4.5, 9).min(1), .3, 1.35)


def slab(d):
    """The thickness of a deck as one soft sheet: the least that is allowed within 10 m, eased over 15 m, so that the underside is even."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter, minimum_filter
    m = d['m'][::2, ::2]; y, x = np.nonzero(m); p = np.c_[x, y] * 2. + d['o']; g_ = np.zeros(m.shape); g_[y, x] = depth(p, d['h'][::2, ::2][y, x]); g_ = g_[tuple(distance_transform_edt(~m, return_distances=False, return_indices=True))]; g_ = gaussian_filter(minimum_filter(g_, 11), 4., mode='nearest'); return lambda q: map_coordinates(g_, [(q[:, 1] - d['o'][1]) / 2, (q[:, 0] - d['o'][0]) / 2], order=1, mode='nearest')


def inlane(p, z): return within(p, z, .3, lanes=True, flat=1.3)                  # nothing solid may stand here


TURN = cat(lambda r: np.array([N[o]['name'].startswith('Turn') for o in r['own']]))
RAIL = [(0., 1.05), (.28, 1.05), (.34, .35), (.42, 0.)]                        # a parapet's inner face and top; outside at 0
BARRIER = [(.34, -.5), (.32, 0.), (.24, .3), (.13, .95), (-.13, .95), (-.24, .3), (-.32, 0.), (-.34, -.5)]


def decks():
    import bridge as bridge_
    for n, d in enumerate(D):
        E = outline(d); thin = slab(d); P, S, holes, b = [], [], [], 0
        for p, hole in E:
            P.append(p); k = np.arange(len(p)); S.append(np.c_[k, np.roll(k, -1)] + b); b += len(p)
            if hole: q = p.mean(0); holes.append(q)
        edge = np.vstack(P); H, W = d['m'].shape; y, x = np.mgrid[0:H, 0:W]; k = cv2.erode(d['m'].astype('u1'), np.ones((3, 3))) > 0; k &= (x + y) % 2 == 0; inner = np.c_[x[k], y[k]].astype(float) + d['o']; far = cKDTree(edge).query(inner)[0] > .7; A = dict(vertices=np.vstack([edge, inner[far]]), segments=np.vstack(S)); A |= dict(holes=np.array(holes)) if holes else {}; t = triangle.triangulate(A, 'p'); p, T = t['vertices'], t['triangles']; z = deck(d, p); Q3 = np.c_[p, z][T]; nn = np.cross(Q3[:, 1] - Q3[:, 0], Q3[:, 2] - Q3[:, 0]); T = T[~((np.abs(nn[:, 2]) < .5 * np.linalg.norm(nn, axis=1)) & (np.ptp(z[T], axis=1) > 1.))]; lo, hi = p.min(0), p.max(0); size = np.ceil((hi - lo) / 4) * 4; res = .125 if max(size) < 256 else .25; big = 4096 * res
        c = p[T].mean(1); cell = np.floor((c - lo) / 256).astype(int); V = np.c_[p, z]; own = pick(d)
        for q in np.unique(cell, axis=0):
            f = (cell == q).all(1); x0, y1 = lo + q * 256 - 1 + (0, 0), lo[1] + (q[1] + 1) * 256 + 1; x0 = x0[0]; pp = p[np.unique(T[f])]; w = np.minimum(np.ceil((pp.max(0) - (x0, 0))[0] / 8) * 8, 264); y0 = pp[:, 1].min() - 1; y1 = pp[:, 1].max() + 1; h = np.ceil((y1 - y0) / 8) * 8; nm = f'd_{n}_{q[0]}_{q[1]}'; res = .125 if max(w, h) <= 256 else .25; want(nm, (float(x0), float(y1), float(w), float(h), res, n, tuple(int(2 ** round(np.log2(v / res))) for v in (w, h)))); i, inv = np.unique(T[f], return_inverse=True); put('deck', V[i], inv.reshape(-1, 3), np.c_[(V[i, 0] - x0) / w, (y1 - V[i, 1]) / h], soil(nm, nm, 'road'), 'deck', up=True)
        thick = thin(p); air = z - ground(p) > .3; under = T[air[T].any(1)]                        # underside
        if len(under): i, inv = np.unique(under, return_inverse=True); W_ = V[i] - np.c_[0 * z[i], 0 * z[i], thick[i]]; f = inv.reshape(-1, 3); q = ax(W_); m = np.cross(q[f[:, 1]] - q[f[:, 0]], q[f[:, 2]] - q[f[:, 0]])[:, 1] > 0; f[m] = f[m][:, ::-1]; a.solid('under', q, W_[:, :2] / 6, [(CONC2, f)], None)
        for p, hole in E:                                                          # parapets, not where the deck meets the ground
            z0 = deck(d, p); z = G1(z0, 3. if len(p) < 60 else 5., mode='wrap'); fall = z - ground(p); th = thin(p); t = np.roll(p, -1, 0) - np.roll(p, 1, 0); t /= np.hypot(*t.T)[:, None]; nl = np.c_[-t[:, 1], t[:, 0]]; free = ~within(p - nl * 1.6, z, 0., flat=.7); side_ = rims.close((fall > .5) & free, 4, 4); dn_, jn = TREE.query(p, 10); hit = (np.abs(SH[jn] - z[:, None]) < 1.) & (np.abs(((p[:, None] - SC[jn]) * SN[jn]).sum(2)) < SW[jn] / 2 + 2.5); big_ = (hit & SKIND[jn]).any(1); ok = rims.close(((fall > .75) | (big_ & (fall > -.6))) & free & ~np.any([within(p, zz_, 0., lanes=True, flat=1.3) for zz_ in (z, z0, z0 - 1.6)], 0), 4, 5) & ~np.any([within(p + nl * .42, zz_, .1, lanes=True, flat=1.) for zz_ in (z, z0, z0 - 1.)], 0) & ~(~big_ & (np.abs(ground(p - nl * 3.) - z) < 1.))        # no railing across the end of a bridge
            if bridge_.foot(d): ok = ok & False
            for v, what in ((side_, 0), (ok, 1)):
                r_ = 0 if v.all() or not v.any() else int(np.flatnonzero(~v)[0]); i_ = np.roll(np.arange(len(p)), -r_); i_ = np.r_[i_, i_[0]]
                for q in runs(v[i_]):
                    q = i_[q]; L = np.c_[p[q], z[q]]
                    if what:
                        if not big_[q].mean() > .5: sweep('parapet', L, ([(0., -.3), (0., 1.05)] + RAIL[1:] + [(.42, -.25)])[::-1], CONC, 'wall'); continue
                        sweep('parapet', L, [(.40, -.25), (.40, 0.), (.31, .3), (.26, .72), (0., .72), (0., -.3)], CONC, 'wall'); sweep('steelrail', L, [(.05, .92), (.19, .92), (.19, 1.08), (.05, 1.08), (.05, .92)], STEEL, 'wall')
                        for e in range(1, len(q) - 1, 2): box(np.r_[L[e, :2] + nl[q[e]] * .12, L[e, 2] + .68], np.r_[L[e, :2] + nl[q[e]] * .12, L[e, 2] + .95], .09, STEEL)
                        continue
                    B = np.stack([np.c_[p[q] + nl[q] * .05, z[q] + .02], np.c_[p[q] + nl[q] * .05, z[q] - th[q] - .02]], 1); F = rows(B); put('fascia', B.reshape(-1, 3), np.vstack([F, F[:, ::-1]]), np.stack([np.repeat(np.arange(len(q))[:, None] * .4, 2, 1), np.repeat([[0, .35]], len(q), 0)], -1).reshape(-1, 2), CONC2)
        piers(d, own)
    lap(f'{len(D)} decks')


def holes():
    """Road laid wherever a lane has no surface at all, tested every half metre on the finished faces: the joints of ground, decks and tunnels leave gaps where edges were moved. Not where it would hang over the lane of a road just below."""
    import re; from hits import Hit
    M = [V[I][:, :3].reshape(-1, 3, 3) for n, V, I, *_ in a.MESH if re.match(r'\d+(ROAD|YARD|GRASS)_', n)]; T = np.concatenate(M).astype(float)[:, :, [0, 2, 1]] * (1, -1, 1); H = Hit(T); tot = 0; places = []; pits = 0; ramps = 0.; TT = cKDTree(np.vstack(TOPPED)) if TOPPED else None
    for r_, r in enumerate(R):
        n = len(r['c']); s = np.arange(0, n - 1 + 1e-6, .25); at = lambda v: np.interp(s, np.arange(n), v); c = np.c_[at(r['c'][:, 0]), at(r['c'][:, 1])]; m = np.c_[at(r['n'][:, 0]), at(r['n'][:, 1])]; h, x, w = at(r['h']), at(r['x']), at(r['w']) / 2 + .02; o = np.arange(-9., 9.01, .3); P = np.concatenate([c[:, None] + m[:, None] * o[:, None], (h[:, None] + x[:, None] * o)[..., None]], 2); inn = np.abs(o) <= w[:, None]; q = P[inn]; no = np.isnan(H(q, -4., 2.)); from scipy.ndimage import median_filter
        eg = np.full(inn.shape, np.nan); eg[inn] = H(q, -1., .6); fl = np.where(np.isfinite(eg), eg, 0.); pit = np.isfinite(eg) & (fl < median_filter(fl, (15, 1), mode='nearest') - .05) & (np.abs(median_filter(fl, (15, 1), mode='nearest')) < .3) & (np.abs(o) < w[:, None] - .9); beyond = np.abs(o) > np.interp(s, np.arange(n), seal(r))[:, None] / 2 + .35; no |= pit[inn]; pits += int(pit.sum())            # and short dips below what lies before and behind
        # a step gets a ramp, 1 in 14: the surface is raised to the cone under every higher place of this same road
        lw = np.interp(s, np.arange(n), seal(r)) / 2; mine = np.isfinite(eg) & (np.abs(eg) < .45) & (np.abs(o) < lw[:, None] + .35); up_ = np.where(mine, eg, -9.); cone = up_.copy()
        for di in range(-9, 10):
            for dj in range(-4, 5):
                q_ = np.roll(up_, (di, dj), (0, 1)); q_[:max(di, 0)] = -9.; q_[len(q_) + min(di, 0):] = -9.; q_[:, :max(dj, 0)] = -9.; q_[:, q_.shape[1] + min(dj, 0):] = -9.; cone = np.maximum(cone, q_ - np.hypot(di * .5, dj * .3) / 14)
        jump = np.zeros(mine.shape, bool); da = (np.abs(np.diff(up_, axis=0)) > .035) & mine[1:] & mine[:-1]; db = (np.abs(np.diff(up_, axis=1)) > .035) & mine[:, 1:] & mine[:, :-1]; jump[1:] |= da; jump[:-1] |= da; jump[:, 1:] |= db; jump[:, :-1] |= db; near_ = cv2.dilate(jump.astype('u1'), np.ones((19, 15), 'u1')) > 0; raise_ = near_ & mine & (cone > up_ + .006)
        if raise_.any():
            g2 = cv2.dilate(raise_.astype('u1'), np.ones((3, 3), 'u1')) & mine.astype('u1'); A2 = P.copy(); A2[..., 2] += np.where(mine, np.maximum(cone, up_) + .003 * raise_ - .006 * ~raise_, 0.); i, j = np.nonzero(g2[:-1, :-1] & g2[1:, :-1] & g2[:-1, 1:] & g2[1:, 1:]); b = i * len(o) + j
            if len(b): F = np.vstack([np.c_[b, b + 1, b + len(o) + 1], np.c_[b, b + len(o) + 1, b + len(o)]]); u, inv = np.unique(F, return_inverse=True); V = A2.reshape(-1, 3)[u]; put('patch', V, inv.reshape(-1, 3), V[:, :2] / 8, soil('tunnel_road', 'tunnel_road', 'road'), 'road', up=True); ramps += len(b) * .15
        if not no.any(): continue
        low = within(q[no][:, :2], q[no][:, 2] - 2.1, .8, skip=np.full(int(no.sum()), r_), lanes=True, flat=1.9); k = np.zeros(len(q), bool); k[np.flatnonzero(no)[~low]] = True; g_ = np.zeros(inn.shape, 'u1'); g_[inn] = k
        if not g_.any(): continue
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        g_ = cv2.dilate(g_, np.ones((5, 5), 'u1')) & (np.abs(o) <= w[:, None] + .7).astype('u1'); 
        if TT is not None:
            dt, jt = TT.query(P[..., :2].reshape(-1, 2), distance_upper_bound=2.6); hit = np.isfinite(dt); vt = np.zeros(len(dt)); rw = np.repeat(np.arange(len(c)), len(o)); vt[hit] = ((TT.data[jt[hit]] - c[rw[hit]]) * m[rw[hit]]).sum(1); vt = vt.reshape(inn.shape); past = hit.reshape(inn.shape) & (np.sign(vt) == np.sign(o)) & (np.abs(o) > np.abs(vt) + .1); g_ = ((g_ > 0) & ~(beyond & past)).astype('u1')          # nothing on the far side of a wall between carriageways: it hung in the air over the lower road
        A = P.copy(); near = np.argwhere(cv2.dilate(g_, np.ones((7, 7), 'u1')) > 0); e_ = np.full(g_.shape, np.nan); e_[tuple(near.T)] = H(P[tuple(near.T)], -.6, .6); e_[pit] = np.nan; has = np.isfinite(e_); ix = distance_transform_edt(~has, return_distances=False, return_indices=True) if has.any() else None; full = e_[ix[0], ix[1]] if has.any() else np.zeros(g_.shape); A[..., 2] += np.where(has, e_, gaussian_filter(full, 1.)) - .004         # as high as the surface it joins
        i, j = np.nonzero(g_[:-1, :-1] & g_[1:, :-1] & g_[:-1, 1:] & g_[1:, 1:]); W_ = len(o); b = i * W_ + j; F = np.vstack([np.c_[b, b + 1, b + W_ + 1], np.c_[b, b + W_ + 1, b + W_]])
        if not len(F): continue
        u, inv = np.unique(F, return_inverse=True); V = A.reshape(-1, 3)[u]; put('patch', V, inv.reshape(-1, 3), V[:, :2] / 8, soil('tunnel_road', 'tunnel_road', 'road'), 'road', up=True); tot += len(b) * .15; places.append((r_, V[:, :2].mean(0).round().tolist(), round(len(b) * .15, 1)))
    print('   points in short dips filled:', pits); print('   holes closed on roads:', len(places), [p for p in sorted(places, key=lambda p: -p[2])[:12]]); lap(f'{tot:.0f} square metres of road laid over holes, {ramps:.0f} over steps')


def mend(lines):
    """Barriers across the gaps and up to the steps that line.mend found beside the computer drivers' line."""
    for q, kind, sd, s in lines: rail('barrier', q, (False, False))
    lap(f'{sum(k == "gap" for _, k, _, _ in lines)} gaps in walls closed, {sum(k == "step" for _, k, _, _ in lines)} steps made slanting, beside the drivers\' line')


def solid(poles=True):
    """Points all over the walls that a car can hit. The slopes of the land count from 60 cm up only (they are given 40 cm lower): at a bridge's end they run on just under the road."""
    import re; from hits import solid_points; F = lambda pat: solid_points(np.concatenate([V[I][:, :3].reshape(-1, 3, 3) for n, V, I, *_ in a.MESH if re.match(pat, n)]).astype(float)[:, :, [0, 2, 1]] * (1, -1, 1)); return np.vstack([F(r'\d+WALL_(?!bank)' if poles else r'\d+WALL_(?!bank|pole|box)'), F(r'\d+WALL_bank') - (0, 0, .4)])


def sight():
    """What could stand in a camera's way: points on walls, posts, boxes and houses, and on trees and shrubs."""
    import re; P = [V[:, :3].astype(float)[:, [0, 2, 1]] * (1, -1, 1) for n, V, I, *_ in a.MESH if re.match(r'(\d+WALL_|plants|house|box|arrow|board|speed|\d+GRASS_land|\d+YARD_land)', n)]; return cKDTree(np.vstack([solid(), np.vstack(P)]))


JOIN = [((432.8, -441.7), (424.9, -430.1), -1, 0.12), ((-277.1, 93.0), (-282.9, 120.4), -1, 0.7), ((-437.3, 863.3), (-413.5, 817.0), -1, 0.3), ((-214.7, 528.8), (-212.3, 523.3), -1, 0.3), ((-183.6, 433.8), (-182.4, 427.9), 1, 0.3), ((1070.9, 292.3), (1023.8, 249.0), 1, 0.3), ((820.6, 534.7), (846.5, 497.7), -1, 0.3), ((1024.2, 248.3), (1002.9, 230.3), 1, 0.3), ((-610.7, 1495.3), (-616.2, 1498.0), -1, 0.3), ((-254.7, 155.3), (-259.4, 139.9), -1, 0.3), ((801.2, 158.3), (809.3, 172.2), -1, 0.3), ((-231.8, -36.4), (-237.7, -21.5), -1, 0.3), ((776.1, -935.7), (782.0, -950.4), 1, 0.3), ((1921.4, -1981.1), (1929.1, -1992.8), 1, 0.05), ((773.4, 107.6), (780.1, 119.8), 1, 0.3), ((766.6, 95.3), (773.4, 107.6), 1, 0.3)]         # from, to (places on a road's middle line, in its direction), side (1 left), metres past the seal: barriers where src/surface.py found a drop of more than 2 m with nothing or too little before it
def guard():
    """A barrier wherever a car could leave the seal and fall: beside a drop with nothing in the way, where the barriers of ground, decks and tunnels leave a gap between them."""
    import re; from hits import Hit, open_edges, solid_points
    F = lambda pat: np.concatenate([V[I][:, :3].reshape(-1, 3, 3) for n, V, I, *_ in a.MESH if re.match(pat, n)]).astype(float)[:, :, [0, 2, 1]] * (1, -1, 1); E = open_edges(R, Hit(F(r'\d+(ROAD|YARD|GRASS)_')), solid_points(F(r'\d+WALL')), STEP); tot = 0; places = []
    for (i, sd), bad in E.items():
        r = R[i]; bad = np.convolve(bad, np.ones(5), 'same') > 0; bad = cv2.morphologyEx(bad.astype('u1')[None], cv2.MORPH_CLOSE, np.ones((1, 5), 'u1'))[0] > 0; o = sd * (r['w'] / 2 + .12); p = r['c'] + r['n'] * o[:, None]; z = r['h'] + r['x'] * o; bad &= ~within(p, z, -.15, skip=np.full(len(p), i), lanes=True, flat=1.1)
        for k in runs(bad, 2):
            q = np.c_[p[k], z[k]]; s = np.r_[0, np.cumsum(np.hypot(*np.diff(q[:, :2], axis=0).T))]; w = np.arange(0, s[-1] + .01, 1.); q = np.stack([np.interp(w, s, q[:, c]) for c in range(3)], 1)
            if len(q) > 2: rail('barrier', q, (False, False)); tot += s[-1]; places.append((i, 'left' if sd > 0 else 'right', int(k[0] * STEP), int(k[-1] * STEP)))
    for p_, q_, sd, off_ in JOIN: r, k = between(p_, q_); o = sd * (r['w'][k] / 2 + off_); rail('barrier', np.c_[r['c'][k] + r['n'][k] * o[:, None], r['h'][k] + r['x'][k] * o], (False, False))
    lap(f'{tot:.0f} m of barrier beside open drops: {places}')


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
                if z - b < 3.5 or b < -.9: continue                # none in the harbour: the bridge's own are in bridge.py
                near = TREE.query_ball_point(p, 14.); e = p - SC[near]; clash = any((abs(v) < SW[q] / 2 + 1.1) and abs(u) < 2 and SH[q] < z - 2 for q, u, v in zip(near, (e * ST[near]).sum(1), (e * SN[near]).sum(1)))
                if clash: continue
                w = np.linspace(0, 2 * np.pi, 13); c = np.c_[np.cos(w), np.sin(w)] * .65; A = np.stack([np.c_[p + c, np.full(13, b - .5)], np.c_[p + c, np.full(13, z - 1.3)]], 1); put('pier', A.reshape(-1, 3), rows(A), np.stack([np.repeat(w[:, None] / 2, 2, 1), np.repeat([[0, (z - b) / 4]], 13, 0)], -1).reshape(-1, 2), CONC2, 'wall')
            t, n = ST[j], SN[j]


def covered():
    """Covered roads: floor, cream walls with a strip of light along the top, dark roof (Victoria Park Tunnel, and the slatted covers near Karangahape and Union Street)."""
    for r_, r in enumerate(R):
        for q in runs(r['lev'] == -1, 3):
            q = np.arange(max(q[0] - 5, 0), min(q[-1] + 6, len(r['c']))); c, h, x, n = r['c'][q], r['h'][q], r['x'][q], r['n'][q]; w = r['w'][q] / 2 + .62; o = np.linspace(-1, 1, 7); A = np.stack([np.c_[c + n * (w * s)[:, None], h + x * w * s] for s in o], 1); lev = r['lev'][q]; A[lev != -1, :, 2] -= .03; s = q * STEP; U = np.stack([np.repeat(o[None] * .5 + .5, len(q), 0) * 2, np.repeat(s[:, None] / 8, 7, 1)], -1); a.tex('tunnel_road', paint_plain()); put('floor', A.reshape(-1, 3), rows(A), U.reshape(-1, 2), soil('tunnel_road', 'tunnel_road', 'road'), 'road', up=True)
            for sl in (slice(0, 9), slice(-9, None)):       # wider ground at each mouth, under everything
                wide = [w[sl] + 3.5 * ~np.any([within(c[sl] + n[sl] * (s_ * (w[sl] + e_))[:, None], h[sl] - .5, .4, skip=np.full(len(c[sl]), r_), flat=1.6) for e_ in (.5, 2., 3.5)], 0) for s_ in (1, -1)]; B = np.stack([np.c_[c[sl] + n[sl] * wide[0][:, None], h[sl] - .12], np.c_[c[sl] - n[sl] * wide[1][:, None], h[sl] - .12]], 1); put('apron', B.reshape(-1, 3), rows(B), B.reshape(-1, 3)[:, :2] / 5, DARK, up=True)
            top_ = np.minimum(5.7, np.maximum(ground(c) - h - .4, 5.1)); inn = q[lev == -1]
            for sd in (1, -1):
                e = c + n * (sd * w)[:, None]; z = h + x * sd * w; ok = (lev == -1) & ~within(e, z, -.3, skip=np.full(len(e), r_), flat=1.2) & ~within(e, z, .15, skip=np.full(len(e), r_), lanes=True, flat=1.2)
                for k in runs(ok):
                    prof = [(0., 0.), (-.25 * sd, .3), (-.1 * sd, 1.)]; sweep('kerbwall', np.c_[e[k], z[k]], prof if sd < 0 else prof[::-1], CONC2, 'wall'); B = np.stack([np.c_[e[k], z[k] + .9], np.c_[e[k], z[k] + top_[k]]], 1); f = rows(B); put('tunnelwall', B.reshape(-1, 3), f if sd < 0 else f[:, ::-1], np.stack([np.repeat(s[k][:, None] / 4, 2, 1), np.repeat([[1., 0.]], len(k), 0)], -1).reshape(-1, 2), CREAM if len(inn) > 100 else PANEL, 'wall'); m = n[k] * -sd; B = np.stack([np.c_[e[k] + m * .06, z[k] + top_[k] - 1.05], np.c_[e[k] + m * .06, z[k] + top_[k] - .85]], 1); put('lightstrip', B.reshape(-1, 3), f if sd < 0 else f[:, ::-1], np.zeros((len(k) * 2, 2)), LIGHT)
            B = np.stack([np.c_[c + n * w[:, None], h + x * w + top_], np.c_[c - n * w[:, None], h - x * w + top_]], 1)[lev == -1]; f = rows(B); q3 = ax(B.reshape(-1, 3)); m = np.cross(q3[f[:, 1]] - q3[f[:, 0]], q3[f[:, 2]] - q3[f[:, 0]])[:, 1] > 0; f[m] = f[m][:, ::-1]; put('roof', B.reshape(-1, 3), f, B.reshape(-1, 3)[:, :2] / 5, DARK)
            for k in np.flatnonzero(lev == -1)[1:-1:3]:           # bright panels in the roof, every 6 m over every lane
                for v in (-.45, .45): LAMPS.append([*(c[k] + n[k] * w[k] * v), h[k] + x[k] * w[k] * v + top_[k] - .5]); e = c[k] + n[k] * w[k] * v; z_ = h[k] + x[k] * w[k] * v + top_[k] - .12; t_ = r['t'][q[k]]; B = np.array([[*(e + t_ * a1 + n[k] * a2), z_] for a1, a2 in ((-1.1, -.22), (1.1, -.22), (1.1, .22), (-1.1, .22))]); put('lightpanel', B, [[0, 2, 1], [0, 3, 2]], np.zeros((4, 2)), LIGHT, shadow=False)
            for a_, dr in ((0, -1), (-1, 1)):               # a short upright wall each side in front of a mouth, over the broken bank beside it
                k = np.flatnonzero(lev == -1)[a_]; j = int(q[k]); st = [e for e in j + dr * np.arange(0, 8) if 0 <= e < len(r['c'])]
                if len(st) < 3: continue
                for sd in (1, -1):
                    j0 = st[0]; C0 = r['c'][j0] + r['n'][j0] * sd * (r['w'][j0] / 2 + .5); fwd = r['t'][j0] * dr; RP = np.vstack([o['p'][o['wall']] for o in RIMS]); RN = np.vstack([o['n'][o['wall']] for o in RIMS]); RZ = np.concatenate([o['zo'][o['wall']] for o in RIMS]); R0 = np.concatenate([o['zr'][o['wall']] for o in RIMS]); e = RP - r['c'][j0]; a1, v1 = e @ fwd, sd * (e @ r['n'][j0]); go = np.flatnonzero((a1 > 2.5) & (a1 < 9) & (v1 > 1.) & (v1 < r['w'][j0] / 2 - .4) & (np.abs(R0 - r['h'][j0]) < 1.5) & (RN @ (r['n'][j0] * -sd) > .5))
                    if len(go):                            # the wall outside stands further in, because another road lies over the edge: a slanting wall joins the two
                        g1 = go[a1[go].argmin()]; e = np.array([C0 - fwd * .5, RP[g1] + RN[g1] * .75, RP[g1] + RN[g1] * .45 + fwd * 1.6]); z = np.full(3, r['h'][j0]); hi_ = np.array([z[0] + top_[k] + .3, max(RZ[g1], z[0] + top_[k]) + .2, RZ[g1] + .2]); B = np.stack([np.c_[e, z - .4], np.c_[e, hi_]], 1); f = rows(B); u_ = np.r_[0, np.cumsum(np.hypot(*np.diff(e, axis=0).T))] / 7.; put('wing', B.reshape(-1, 3), np.vstack([f, f[:, ::-1]]), np.stack([np.repeat(u_[:, None], 2, 1), -B[..., 2] / 7.], -1).reshape(-1, 2), PANEL, 'wall'); continue
                    st_ = np.array(st); W_ = r['w'][st_] / 2 + .5; e = r['c'][st_] + r['n'][st_] * (sd * W_)[:, None]; z = r['h'][st_] + r['x'][st_] * sd * W_; out_ = np.max([ground(e + r['n'][st_] * sd * v) for v in (1., 2., 3.)], 0); hi_ = np.minimum(out_ + .15, z + top_[k] + .6); ok = (out_ > z + 1.) & ~within(e, z, .0, skip=np.full(len(e), r_), flat=1.2); hi_ = G1(hi_, 1., mode='nearest'); hi_ = z + 1. + (hi_ - z - 1.).clip(0) * (1 - np.arange(len(st_)) / len(st_)) ** .8          # slopes down away from the mouth: ending at full height it looked like a slab left standing
                    for m in runs(ok, 2): B = np.stack([np.c_[e[m], z[m] - .3], np.c_[e[m], hi_[m]]], 1); f = rows(B); u_ = np.repeat(m[:, None] * STEP / 7., 2, 1); put('wing', B.reshape(-1, 3), np.vstack([f, f[:, ::-1]]), np.stack([u_, -B[..., 2] / 7.], -1).reshape(-1, 2), PANEL, 'wall')
            for a_, dr in ((0, 1), (-1, -1)):               # the face over each mouth, and a slab behind it up to where the land closes over
                g_ = np.flatnonzero(lev == -1); k = g_[a_]; far = np.clip(k + dr * np.arange(1, 9), 0, len(q) - 1); lo_ = h[k] + top_[k] - .1; ov = np.concatenate([ground(c[far] + n[far] * (w[far] * v)[:, None]) for v in (-1, -.5, 0, .5, 1)]); ov = ov[ov > lo_ + .3]; hi_ = max(float(np.percentile(ov, 4)) - .06, lo_ + .35) if len(ov) else lo_ + 1.; W2 = w[k] + .5
                if hi_ - lo_ > 9: hi_ = lo_ + 9
                A = [c[k] + n[k] * W2, c[k] - n[k] * W2]; e = c[far[-1]]; A2 = [e + n[far[-1]] * W2, e - n[far[-1]] * W2]; B = np.array([[*A[0], lo_], [*A[1], lo_], [*A[1], hi_], [*A[0], hi_], [*A2[1], hi_], [*A2[0], hi_], [*A2[0], lo_], [*A2[1], lo_]]); f = np.array([[0, 1, 2], [0, 2, 3], [3, 2, 4], [3, 4, 5], [0, 3, 5], [0, 5, 6], [1, 4, 2], [1, 7, 4]]); put('portal', B[f].reshape(-1, 3), np.vstack([np.arange(24).reshape(-1, 3), np.arange(24).reshape(-1, 3)[:, ::-1]]), np.stack([B[f].reshape(-1, 3)[:, :2].sum(1) / 4, -B[f].reshape(-1, 3)[:, 2] / 4], -1), CONC2)
    lap('covered roads')


LAMPS = []
def paint_plain(): X, Y = np.meshgrid(np.arange(512) / 32, np.arange(256) / 32); v = 56 * (1 + .03 * soft(X, Y, .3, 2)); return np.stack([v, v, v * 1.01], -1).astype('u1')


def edges():
    """Concrete barriers along the outside of motorway and ramps on the ground, and between opposite carriageways."""
    tot = 0.
    for o in RIMS:
        p, z, near = o['p'], o['zr'], o['near']; bad_ = o['cut'] | inlane(p, z); ok = SKIND[near] & (o['off'] < 2.5) & ~bad_
        for d in D: xy = np.round(p - d['o']).astype(int); H, W = d['m'].shape; k = (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < W) & (xy[:, 1] < H); k[k] &= d['m'][xy[k, 1], xy[k, 0]]; k[k] &= np.abs(deck(d, p[k]) - z[k]) < .9; ok &= ~k
        ok = rims.close(ok, 6, 6); ok &= ~within(p + o['n'] * .3, z, .1, lanes=True, flat=1.3)
        if TOPPED: ok &= cKDTree(np.vstack(TOPPED)).query(p)[0] > 2.3          # there is one on the wall already
        if o['area'] < 45 or not ok.any(): continue                     # a scrap between two ramps
        z = G1(z, 1.5, mode='wrap')
        if ok.all(): i = np.r_[np.arange(len(p)), 0]; rail('barrier', np.c_[p[i], z[i]], (False, False)); tot += 1.6 * len(p); continue
        i = np.roll(np.arange(len(p)), -int(np.flatnonzero(~ok)[0]))
        for k in runs(ok[i], 5): j = i[k]; rail('barrier', np.c_[p[j], z[j]]); tot += 1.6 * len(j)
    q = np.array([LOT(u, v) for u, v in ((60, 5.), (66, 4.2), (72, 3.6), (78, 2.4), (84, .6), (90, -1.4), (96, -2.6))]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; w = np.arange(0, s[-1], 1.5); q = np.c_[np.interp(w, s, q[:, 0]), np.interp(w, s, q[:, 1])]; q = G1(q, 1.5, axis=0, mode='nearest'); rail('barrier', np.c_[q, ground(q)])      # between the way into the pits and the motorway
    med = 0.
    for r in range(len(R)):                                # opposite carriageways with no gap between them: one wall down the middle
        i = np.flatnonzero((SR == r) & SKIND & (SL >= 0) & ~TURN); d, j = TREE.query(SC[i], 60, distance_upper_bound=24.); ok = np.isfinite(d); j = np.where(ok, j, 0); e = SC[j] - SC[i][:, None]; v = (e * SN[i][:, None]).sum(2); u = (e * ST[i][:, None]).sum(2); ok &= (np.abs(u) < 1.6) & ((ST[j] * ST[i][:, None]).sum(2) < -.8) & SKIND[j] & ~TURN[j] & (v < 0) & (np.abs(SH[j] - SH[i][:, None]) < 1.) & (-v < (SW[j] + SW[i][:, None]) / 2 + .6); v = np.where(ok, v, -99); b = v.argmax(1); jj = j[np.arange(len(i)), b]; has = ok.any(1) & (SR[jj] > r); gap = v.max(1); mid = -(SW[i] / 2) + ((-gap) - SW[jj] / 2 - SW[i] / 2) * -.5; p = SC[i] + SN[i] * mid[:, None]; p = np.where(has[:, None], p, SC[i]); has &= ~inlane(p, SH[i])
        for k in runs(has, 5): q = np.c_[G1(p[k], 3., axis=0, mode='nearest'), 0 * k]; q[:, 2] = top(q[:, :2], SH[i[k]]) - .03; rail('median', q); med += STEP * len(k)
    lap(f'{tot / 1e3:.1f} km of barrier, {med / 1e3:.1f} km of it down the middle besides')


def close_edges():
    """Every edge of a motorway, ramp or bridge that has nothing solid beside it gets a barrier: src/edges_check.py goes along all of them, and this fills in what it finds. Between opposite carriageways in the middle of the gap; elsewhere just past the seal. The older rules missed the middle of both motorways, because each runs out and back as one road."""
    import re, edges_check as C; put_ = []; tot = {'OPPOSITE': 0., 'OPEN': 0.}; AI = [np.load(DATA / f'{k}.npz')['line'] for k in ('tour', 'ramps', 'grafton') if (DATA / f'{k}.npz').exists()]; AI = cKDTree(np.vstack(AI)) if AI else None          # never across the computer drivers' way (lines of the last build)
    def roofed(q): p = np.array([q[5:7]]); z = ground(p)[0]; return any((lambda e: 0 <= e[0] < d['m'].shape[1] and 0 <= e[1] < d['m'].shape[0] and d['m'][e[1], e[0]] and d['h'][e[1], e[0]] > z + 3.)(np.round(p[0] - d['o']).astype(int)) for d in D)
    for turn in range(3):
        S = solid_('\\d+WALL_(?!bank|pole|box)'); A = C.classify(S); n = 0
        for what in ('OPPOSITE', 'OPEN'):
            for m_, i, sd, s0, s1, _, _ in C.runs_of([q for q in A if q[7] or (q[8] == 1 or roofed(q)) and what == 'OPEN' and q[3] == what], what):
                r = R[i]; D_ = {q[1]: q[4] for q in A if q[0] == i and q[2] == sd and q[3] == what and s0 <= q[1] <= s1}; k = np.arange(max(s0 // 2 - 2, 0), min(s1 // 2 + 3, len(r['c']))); lw = seal(r)[k] / 2; gap = np.interp(k * 2, sorted(D_), [D_[v] for v in sorted(D_)]); o = lw + gap / 2 if what == 'OPPOSITE' else np.maximum(r['w'][k] / 2 + .15, lw + .5); o = G1(o, 2., mode='nearest') if len(o) > 5 else o; p = r['c'][k] + r['n'][k] * (sd * o)[:, None]; zr = r['h'][k] + r['x'][k] * sd * o; z = top(p, zr); z = np.where(np.abs(z - zr) < 1.4, z, zr); ok = ~within(p, zr, .3 if what == 'OPEN' else .12 if turn < 1 else .0, lanes=True, flat=1.3) & ~onpad(p, .3)
                if put_: ok &= cKDTree(np.vstack(put_)).query(p)[0] > 1.
                if AI is not None: ok &= AI.query(p)[0] > 1.9
                for q in runs(ok, 3 if W_big(r, k) else 6):                      # no stubs: shorter than 10 m they only stand in the way of a junction
                    e = np.c_[p[q], z[q]]; put_.append(e[:, :2]); rail('median' if what == 'OPPOSITE' else 'barrier', e, (True, True) if len(q) > 8 else (False, False)); tot[what] += 2. * (len(q) - 1); n += 1
        if not n: break
    lap(f"edges closed: {tot['OPPOSITE'] / 1e3:.2f} km down the middle, {tot['OPEN']:.0f} m elsewhere")


def W_big(r, k): return np.mean([N[o]['kind'] in BIG for o in r['own'][k]]) > .9
def solid_(pat): import re; from hits import solid_points; return solid_points(np.concatenate([V[I][:, :3].reshape(-1, 3, 3) for n, V, I, *_ in a.MESH if re.match(pat, n)]).astype(float)[:, :, [0, 2, 1]] * (1, -1, 1))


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
            p = c + n * o[:, None]; z = h + x * o; ok = on & ~clip(p, z) & ~onpad(p, -.5); zz = np.empty((len(p), 2))
            for q, sd in ((0, .5), (1, -.5)): e = p + n * sd * wide; y = h + x * (o + sd * wide); zz[:, q] = np.where(lev == -1, y, top(e, y)) + .012
            stripe(p, zz, n, wide, runs(ok))
        for sd in (1, -1): lay(sd * (w / 2 - .05), .15, big, lambda p, z: within(p, z, -.25, skip=np.full(len(p), r_), lanes=True))
        for L in np.unique(lan):
            for j in range(1, L): o = w * (j / L - .5); mid = both & (2 * j == L); lay(o, .12, (lan == L) & np.where(mid, big, s % 10 < 3.01), lambda p, z: within(p, z, .2, lanes=True, rank=rank))
    V, T = np.vstack(V), np.vstack(T); c = np.floor(V[T].mean(1)[:, :2] / 200).astype(int)      # in blocks: a mesh is switched off by the distance to its middle
    for n, q in enumerate(np.unique(c, axis=0)): i, inv = np.unique(T[(c == q).all(1)], return_inverse=True); put(f'lines_{n}', V[i], inv.reshape(-1, 3), np.full((len(i), 2), .5), WHITE, up=True, shadow=False)
    lap(f'{len(T) // 2} pieces of paint')


def lamps():
    """Single-arm lamp posts every 45 m on the left (as in the films; places by rule)."""
    n = 0; P = []; guarded = cKDTree(solid()[:, :2]); bare = lambda p, z, own: guarded.query(p)[0] > 1.2 and within(p[None], np.array([z]), 2., skip=np.array([own]), flat=2.)[0]           # where two roads part, in front of the wall: a car hit one at the first split
    for r_, r in enumerate(R):
        for k in range(12, len(r['c']) - 5, 23):
            if N[r['own'][k]]['kind'] != 'motorway' or r['lev'][k] < 0: continue
            o = r['w'][k] / 2 + .75; p = r['c'][k] + r['n'][k] * o; z = r['h'][k] + r['x'][k] * o
            if within(p[None], np.array([z]), .6, lanes=True, flat=14., only=np.abs(SH - z) > 1.5)[0] or within(p[None], np.array([z]), .7, flat=3.)[0] or within(p[None], np.array([ground(p[None])[0]]), .7, flat=6.)[0] or (len(P) and min(np.hypot(*(np.array(P) - p).T)) < 25) or top(p[None], np.array([z]))[0] < z - 3. or bare(p, z, r_): continue          # nothing to stand on beside a viaduct
            P.append(p); z = top(p[None], np.array([z]))[0]; q = np.array([[0, -.2], [0, 11.6]]); w = np.linspace(0, 2 * np.pi, 6); c = np.c_[np.cos(w), np.sin(w)]; A = np.stack([np.c_[p + c * .11, np.full(6, z - .4)], np.c_[p + c * .06, np.full(6, z + 11.5)]], 1); put('pole', A.reshape(-1, 3), rows(A), np.zeros((12, 2)), STEEL, 'wall'); d = -r['n'][k]; t = r['t'][k]; e = lambda s, u, y: np.r_[p + d * s + t * u, z + y]
            for a0, a1, u, y0, y1, m in ((0, 2.6, .05, 11.4, 11.9, STEEL), (2.3, 3.1, .14, 11.8, 11.95, STEEL)): B = np.array([e(a0, -u, y0), e(a0, u, y0), e(a1, u, y1), e(a1, -u, y1)]); put('arm', B, [[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]], np.zeros((4, 2)), m)
            n += 1
    n2 = 0
    for r_, r in enumerate(R):                             # double-arm posts between opposite carriageways
        for k in range(8, len(r['c']) - 5, 23):
            if N[r['own'][k]]['kind'] != 'motorway' or r['lev'][k] != 0: continue
            p = r['c'][k] - r['n'][k] * (r['w'][k] / 2 + .6); z = r['h'][k] - r['x'][k] * (r['w'][k] / 2 + .6); d, j = TREE.query(p, 12); f = (d < 16) & ((ST[j] @ r['t'][k]) < -.8) & (np.abs(SH[j] - z) < 2.5) & (np.abs(((p - SC[j]) * SN[j]).sum(1)) - SW[j] / 2 < 2.6)
            if not f.any() or within(p[None], np.array([z]), .6, lanes=True, flat=14., only=np.abs(SH - z) > 1.5)[0] or within(p[None], np.array([z]), .25, lanes=True, flat=3.)[0] or (len(P) and min(np.hypot(*(np.array(P) - p).T)) < 30) or bare(p, z, r_): continue
            P.append(p); w = np.linspace(0, 2 * np.pi, 6); c = np.c_[np.cos(w), np.sin(w)]; A = np.stack([np.c_[p + c * .12, np.full(6, z - .5)], np.c_[p + c * .06, np.full(6, z + 12.)]], 1); put('pole', A.reshape(-1, 3), rows(A), np.zeros((12, 2)), STEEL, 'wall'); t = r['t'][k]
            for d in (r['n'][k], -r['n'][k]):
                e = lambda s, u, y: np.r_[p + d * s + t * u, z + y]
                for a0, a1, u, y0, y1 in ((0, 2.9, .05, 11.9, 12.4), (2.6, 3.5, .14, 12.3, 12.45)): B = np.array([e(a0, -u, y0), e(a0, u, y0), e(a1, u, y1), e(a1, -u, y1)]); put('arm', B, [[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]], np.zeros((4, 2)), STEEL)
            n2 += 1
    lap(f'{n} lamp posts, {n2} with two arms in the median')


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
            if onpad(np.array(E), 1.).any() or within(np.array(E), np.full(2, z), .1, flat=1.).any(): continue
            for e in E: zb = top(e[None], np.array([z]))[0]; zb = zb if zb > z - 2.5 else z - .9; box(np.r_[e, zb - .4], np.r_[e, z + 7.6], .28, STEEL, 'wall')
            for u, y in ((.0, 6.4), (.0, 7.5)): box(np.r_[E[0] + t * u, z + y], np.r_[E[1] + t * u, z + y], .16, STEEL)
            L = np.linspace(0, 1, max(int(2 * wd / 1.4), 3)); [box(np.r_[E[0] + (E[1] - E[0]) * a0, z + (6.4 if i % 2 else 7.5)], np.r_[E[0] + (E[1] - E[0]) * a1, z + (7.5 if i % 2 else 6.4)], .07, STEEL) for i, (a0, a1) in enumerate(zip(L, L[1:]))]
            tx = w['to'].replace(';', '\n'); mt = seen.setdefault(tx, board(f'board_{len(seen)}', tx)); s = min(2.2, wd - .8); f = -t; B = np.array([np.r_[c + m * s * sd - t * .25, z + y] for sd, y in ((1, 5.9), (-1, 5.9), (-1, 8.1), (1, 8.1))]); put('board', B, [[0, 1, 2], [0, 2, 3]], [[0, 1], [1, 1], [1, 0], [0, 0]], mt); put('boardback', B + np.r_[t * .06, 0], [[0, 2, 1], [0, 3, 2]], np.zeros((4, 2)), DARK); n += 1
    lap(f'{n} gantries, {len(seen)} different boards')


def sign(name, exit_, lines, only):
    from PIL import Image, ImageDraw, ImageFont
    f = lambda s: ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', s); im = Image.new('RGB', (512, 384), (0, 88, 52)); d = ImageDraw.Draw(im); W = (248, 248, 248); d.rectangle((0, 0, 511, 383), outline=W, width=8); d.text((256, 44), exit_, W, f(44), 'mm'); d.line((8, 80, 503, 80), W, 5); y = 232 if not only else 186; s = 74 if not only or len(lines) < 3 else 52
    while max(d.textlength(t, f(s)) for t in lines) > 465: s -= 2
    for i, t in enumerate(lines): d.text((256, y + (i - (len(lines) - 1) / 2) * (s + 12)), t, W, f(s), 'mm')
    if only: d.rectangle((8, 292, 503, 375), (250, 196, 0)); d.text((190, 334), only, (0, 0, 0), f(46), 'mm'); d.polygon([(400, 304), (430, 304), (430, 334), (450, 334), (415, 366), (380, 334), (400, 334)], (0, 0, 0))
    return a.plain(name, a.tex(name, np.array(im)), .6)


GANTRY = [((-775, 1668), (.78, -.62), 'south', [('EXIT 424A', ['Fanshawe St'], 'EXIT ONLY'), ('EXIT 424B-C', ['16 East', 'Cook St', 'Port'], 'ONLY'), ('EXIT 424D', ['16 West', 'Helensville'], 'ONLY'), ('SH 1', ['1 South', 'Manukau', 'Hamilton'], '')]),
          ('Newton', None, 'east', [('EXIT 5', ['Newton Rd'], 'EXIT 500 m'), ('EXIT 4A', ['1 North', 'Whangarei'], 'EXIT 800 m'), ('EXIT 4B', ['Nelson St'], 'EXIT 800 m'), ('EXIT 4C', ['1 South', 'Hamilton'], 'EXIT 1.2 km'), ('SH 16', ['16 East', 'Port'], '')])]


def overhead():
    """The two gantries read off the films (docs/films.md), and round 80 signs. Boards from left to right."""
    for at, way, nm, boards in GANTRY:
        if at == 'Newton':                                 # half a kilometre before the ramp
            q = [i for i, w in enumerate(N) if w['kind'] == 'motorway_link' and 'ewton' in w['to'] and w['p'][-1][0] > w['p'][0][0]] or [i for i, w in enumerate(N) if w['kind'] == 'motorway_link' and w['p'][0][0] < -700 and w['p'][0][1] < -500 and w['p'][-1][0] > w['p'][0][0]]
            if not q: print('   no Newton ramp found'); continue
            at = N[q[0]]['p'][0]; way = np.array([.8, .6]); j = [i for i in TREE.query_ball_point(at, 25.) if N[R[SR[i]]['own'][SI[i]]]['kind'] == 'motorway' and ST[i] @ way > .5]
            if not j: print('   no carriageway by the ramp'); continue
            i = j[0]; r = R[SR[i]]; k = max(SI[i] - 250, 12); c, t, n = r['c'][k], r['t'][k], r['n'][k]
        else:
            j = [i for i in TREE.query_ball_point(at, 40.) if SKIND[i] and ST[i] @ np.array(way) > .8 and SL[i] == 0]; i = max(j, key=lambda i: SW[i]); c, t, n = SC[i], ST[i], SN[i]
        near = [i for i in TREE.query_ball_point(c, 45.) if abs((SC[i] - c) @ t) < 1.6 and ST[i] @ t > .9 and SKIND[i] and abs(SH[i] - SH[TREE.query(c)[1]]) < 2.2]; v = np.array([(SC[i] - c) @ n for i in near]); o = np.argsort(v); v = v[o]; hw = np.array([SW[near[i]] / 2 for i in o]); keep = np.abs(v) < 40; lo = (v - hw)[keep].min() - 1.; hi = (v + hw)[keep].max() + 1.; z = float(np.max([SH[i] for i in near]))
        E = [c + n * hi, c + n * lo]; print(f'   gantry {nm}: at {np.round(c).tolist()}, {hi - lo:.0f} m wide')
        for e in E:
            zb = top(e[None], np.array([z]))[0]; zb = zb if zb > z - 2.5 else z - .9         # on its own bridge, not down to the road below
            if not within(e[None], np.array([z]), .15, lanes=True, flat=1.5)[0]: box(np.r_[e, zb - .5], np.r_[e, z + 8.6], .42, STEEL, 'wall')
        for y in (7.0, 8.4):
            for u in (-.45, .45): box(np.r_[E[0] + t * u, z + y], np.r_[E[1] + t * u, z + y], .14, STEEL)
        L = np.linspace(0, 1, max(int((hi - lo) / 1.5), 3)); [box(np.r_[E[0] + (E[1] - E[0]) * a0 - t * .45, z + (7. if i % 2 else 8.4)], np.r_[E[0] + (E[1] - E[0]) * a1 - t * .45, z + (8.4 if i % 2 else 7.)], .07, STEEL) for i, (a0, a1) in enumerate(zip(L, L[1:]))]
        w = min(3.9, (hi - lo - 2) / len(boards) - .3); hgt = w * .75; g_ = (hi - lo - 2) / len(boards)
        for i, (ex, li, on) in enumerate(boards):
            o = hi - 1 - g_ * (i + .5); m = c + n * o; f = -t * .62; B = np.array([np.r_[m + n * s * w / 2 + f, z + y] for s, y in ((1, 6.35), (-1, 6.35), (-1, 6.35 + hgt), (1, 6.35 + hgt))]); put('board', B, [[0, 1, 2], [0, 2, 3]], [[0, 1], [1, 1], [1, 0], [0, 0]], sign(f'board_{nm}_{i}', ex, li, on)); put('boardback', B + np.r_[t * .05, 0], [[0, 2, 1], [0, 3, 2]], np.zeros((4, 2)), DARK)
    im = np.full((128, 128, 3), 255, 'u1'); cv2.circle(im, (64, 64), 63, (200, 20, 24), -1, cv2.LINE_AA); cv2.circle(im, (64, 64), 47, (250, 250, 250), -1, cv2.LINE_AA); cv2.putText(im, '80', (27, 82), cv2.FONT_HERSHEY_DUPLEX, 1.75, (10, 10, 10), 4, cv2.LINE_AA); mt = a.plain('speed80', a.tex('speed80', im), .6); n80 = 0
    for r in R:
        for k in range(60, len(r['c']) - 5, 420):
            if N[r['own'][k]]['kind'] != 'motorway' or r['lev'][k] != 0: continue
            o = r['w'][k] / 2 + 1.1; p = r['c'][k] + r['n'][k] * o; z = r['h'][k] + r['x'][k] * o
            if within(p[None], np.array([z]), .4, flat=3.)[0]: continue
            w = np.linspace(0, 2 * np.pi, 17)[:-1]; m, t = r['n'][k], r['t'][k]; B = np.array([np.r_[p - t * .06 - m * np.sin(q) * .45, z + 2.3 + np.cos(q) * .45] for q in w]); T = np.array([[0, i + 1, i] for i in range(1, 15)]); uv = np.c_[.5 + .5 * np.sin(w), .5 - .5 * np.cos(w)]; c_ = np.cross(B[T[:, 1]] - B[T[:, 0]], B[T[:, 2]] - B[T[:, 0]]).sum(0); T = T if c_[:2] @ -t > 0 else T[:, ::-1]; put('speed', B, T, uv, mt); put('speedback', B + np.r_[t * .02, 0], T[:, ::-1], uv, STEEL); box(np.r_[p, top(p[None], np.array([z]))[0] - .4], np.r_[p, z + 2.7], .07, STEEL); n80 += 1
    lap(f'{len(GANTRY)} big gantries, {n80} speed signs')


def chevron():
    im = np.zeros((128, 128, 3), 'u1'); im[:] = (24, 24, 24); cv2.rectangle(im, (3, 3), (124, 124), (235, 190, 20), 3)
    for o in (-34, 22): cv2.fillPoly(im, [np.array([[o + 22, 12], [o + 50, 12], [o + 84, 64], [o + 50, 116], [o + 22, 116], [o + 56, 64]])], (240, 196, 24))
    return im


def bends():
    """Yellow and black arrow boards on the outside of every ramp and street bend under 130 m radius, one each 14 m; places by rule."""
    mt = a.plain('arrow', a.tex('arrow', chevron()), .6); n = 0; P = []
    for r_, r in enumerate(R):
        t = r['t']; w = np.unwrap(np.arctan2(t[:, 1], t[:, 0])); k_ = G1(np.gradient(w, STEP), 5., mode='nearest'); sharp = (np.abs(k_) > 1 / 130.) & (r['lev'] >= 0)
        for q in runs(sharp, 8):
            for k in q[2::7]:
                sd = -np.sign(k_[k]); o = sd * (r['w'][k] / 2 + 1.25); p = r['c'][k] + r['n'][k] * o; z0 = r['h'][k] + r['x'][k] * o
                if onpad(p, 1.)[0] or within(p[None], np.array([z0]), .6, flat=3.)[0] or (P and min(np.hypot(*(np.array(P) - p).T)) < 9): continue
                g_ = top(p[None], np.array([z0]))[0]; z = max(g_, z0 - .2) if abs(g_ - z0) < 2.5 else z0
                P.append(p); t_, m = t[k], r['n'][k]; side_ = m * -sd; one = N[r['own'][k]]['one']
                for d in ((1,) if one else (1, -1)):       # faces the driver, turned a little into the road
                    f = -t_ * d * .85 + side_ * .5; f /= np.hypot(*f); u = np.array([-f[1], f[0]]); arrow = 1 if (u @ -side_) * -1 > 0 else -1; B = np.array([[*(p + u * s * .42 + f * .03 * d), z + y] for s, y in ((-1, 1.25), (1, 1.25), (1, 2.1), (-1, 2.1))]); uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float); uv[:, 0] = uv[:, 0] if arrow > 0 else 1 - uv[:, 0]; put('arrow', B, [[0, 1, 2], [0, 2, 3]], uv, mt); put('arrowback', B - np.r_[f * .02, 0], [[0, 2, 1], [0, 3, 2]], uv, STEEL)
                box(np.r_[p, z - .6], np.r_[p, z + 2.05], .07, STEEL); n += 1
    lap(f'{n} arrow boards')


def box(p, q, w, mat, surface=None):
    d = q - p; d /= np.linalg.norm(d); u = np.cross(d, (0, 0, 1.) if abs(d[2]) < .9 else (1., 0, 0)); u /= np.linalg.norm(u); v = np.cross(d, u); c = [(1, 1), (-1, 1), (-1, -1), (1, -1), (1, 1)]
    A = np.stack([np.stack([p + (u * x + v * y) * w / 2, q + (u * x + v * y) * w / 2]) for x, y in c]); V = np.concatenate([A[i:i + 2].reshape(-1, 3) for i in range(4)]); T = np.vstack([np.array([[0, 1, 3], [0, 3, 2]]) + 4 * i for i in range(4)]); m = V.mean(0); nn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); k = ((V[T].mean(1) - m) * nn).sum(1) < 0; T[k] = T[k][:, ::-1]; put('box', V, T, np.zeros((16, 2)), mat, surface)


def ribbed():
    """Cream concrete with upright ribs, as beside the tunnel's ramps in the films; streaks from the rain."""
    x = np.arange(256) / 256; rib = .5 + .5 * np.tanh(6 * np.sin(2 * np.pi * x * 5)); r_ = np.random.default_rng(3); st = cv2.GaussianBlur(r_.normal(size=(256, 256)).astype('f4'), (0, 0), sigmaX=2, sigmaY=40); st /= st.std(); im = np.array([176, 168, 146], 'f4') * (.70 + .30 * rib[None, :, None]) * (1 + .05 * st[..., None]) + r_.normal(0, 4, (256, 256, 1)); return im.clip(0, 255).astype('u1')


def facade(k):
    """Made-up building fronts, 4 bays wide and 4 floors high, 512 x 512: 0 office with bands of glass, 1 grey block with single windows, 2 brick flats, 3 white flats with balconies, 4 glass curtain wall, 5 warehouse or shop with few openings."""
    r = np.random.default_rng(k + 20); S = 512; F = S // 4; base = np.array([(150, 147, 140), (124, 123, 120), (118, 84, 68), (168, 164, 155), (70, 74, 76), (146, 140, 128)][k], 'f4'); n1 = cv2.GaussianBlur(r.normal(size=(S, S)).astype('f4'), (0, 0), 22); n1 /= n1.std(); st = cv2.GaussianBlur(r.normal(size=(S, S)).astype('f4'), (0, 0), sigmaX=2, sigmaY=45); st /= st.std(); im = base * (1 + .035 * n1 + .04 * st)[..., None] * np.ones((1, 1, 3), 'f4')
    if k == 2: y, x = np.mgrid[:S, :S]; row = y // 6; joint = (y % 6 < 1) | ((x + (row % 2) * 8) % 16 < 1); im = np.where(joint[..., None], im * 1.18, im * (1 + .10 * (r.random((S // 6 + 1, S // 16 + 2))[row, (x + (row % 2) * 8) // 16] - .5))[..., None])
    def pane(x0, y0, x1, y1, bars=1):
        g_ = np.array((46, 50, 52), 'f4') * r.uniform(.6, 1.25); h_ = y1 - y0; v = np.linspace(1.35, .75, h_)[:, None, None]; im[y0:y1, x0:x1] = g_ * v
        if r.random() < .38: b_ = int(h_ * r.uniform(.2, .8)); im[y0:y0 + b_, x0:x1] = np.array((132, 126, 112), 'f4') * r.uniform(.55, 1.)      # a blind, partly down
        fr = base * (.55 if k != 4 else .8); im[y0:y1, x0:x0 + 3] = im[y0:y1, x1 - 3:x1] = fr; im[y0:y0 + 3, x0:x1] = im[y1 - 3:y1, x0:x1] = fr
        for b in range(1, bars + 1): c = x0 + (x1 - x0) * b // (bars + 1); im[y0:y1, c - 1:c + 2] = fr
        im[y1:min(y1 + 4, S), max(x0 - 3, 0):x1 + 3] = base * 1.12; im[y1 + 4:min(y1 + 12, S), x0:x1] *= .86
    for i in range(4):
        y0 = i * F
        if k == 5 and i % 2 == 0: continue
        for j in range(4):
            x0 = j * F
            if k == 0: pane(x0 + 2, y0 + 34, x0 + F - 2, y0 + 96, 2)
            elif k == 1: [pane(x0 + o, y0 + 34, x0 + o + 40, y0 + 98, 0) for o in (14, 74)]
            elif k == 2: pane(x0 + 20, y0 + 32, x0 + 70, y0 + 98, 1); pane(x0 + 88, y0 + 40, x0 + 112, y0 + 84, 0)
            elif k == 3: pane(x0 + 12, y0 + 24, x0 + 90, y0 + 108, 2); im[y0 + 78:y0 + 112, x0 + 4:x0 + 104] = im[y0 + 78:y0 + 112, x0 + 4:x0 + 104] * .35 + np.array((120, 122, 120), 'f4') * .65; im[y0 + 112:y0 + 120, x0:x0 + 108] = base * .72
            elif k == 4: pane(x0 + 1, y0 + 2, x0 + F // 2 - 1, y0 + 92, 0); pane(x0 + F // 2 + 1, y0 + 2, x0 + F - 1, y0 + 92, 0); im[y0 + 96:y0 + F, x0:x0 + F] = base * r.uniform(.75, .95)
            elif j % 2: pane(x0 + 10, y0 + 40, x0 + 100, y0 + 90, 3)
    return (im + r.normal(0, 2.5, (S, S, 1))).clip(0, 255).astype('u1')


def town():
    Z = pickle.load(open(DATA / 'town.pkl', 'rb')); F = [twin(a.plain(f'front_{k}', a.tex(f'front_{k}', facade(k)), .6)) for k in range(6)]; B = {}; n = 0; rng = np.random.default_rng(5)
    for b in Z['buildings']:
        p = b['p']; p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > .2]]; area = .5 * (p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum()
        if len(p) < 3 or abs(area) < 15 or b['tags'].get('building') in ('roof', 'bridge') or b['tags'].get('man_made') == 'tower': continue
        p = p if area > 0 else p[::-1]; gz = ground(p); lev = b['tags'].get('building:levels', ''); h = b['z'] if b['z'] else gz.min() + (float(lev) * 3.3 if lev.replace('.', '').isdigit() else 7.)
        if h - gz.min() < 2.3 or within(np.vstack([p, p.mean(0)[None]]), np.r_[gz, gz.mean()], -.5, flat=4.).any(): continue
        g_ = np.stack(np.meshgrid(np.arange(p[:, 0].min(), p[:, 0].max(), 2.), np.arange(p[:, 1].min(), p[:, 1].max(), 2.)), -1).reshape(-1, 2); g_ = np.vstack([p, g_[[cv2.pointPolygonTest(p.astype('f4'), (float(u_), float(v_)), False) >= 0 for u_, v_ in g_]].reshape(-1, 2)])
        if within(g_, np.full(len(g_), h), .3, flat=1.6).any(): print('   a roof that came up through a road, left out:', p.mean(0).round()); continue
        k = int(rng.integers(0, 6)) if h - gz.min() > 9 else int(rng.choice([0, 2, 3, 5])); q = np.vstack([p, p[:1]]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; lo = gz.min() - .5
        A = np.stack([np.stack([np.c_[q[i:i + 2], np.full(2, y)] for y in (lo, h)], 1) for i in range(len(p))]).reshape(-1, 3); f = np.vstack([np.array([[0, 2, 3], [0, 3, 1]]) + 4 * i for i in range(len(p))]); u = np.stack([np.stack([np.c_[s[i:i + 2] / 12.8, np.full(2, -y / 13.2)] for y in (lo, h)], 1) for i in range(len(p))]).reshape(-1, 2); t = triangle.triangulate(dict(vertices=p, segments=np.c_[np.arange(len(p)), np.roll(np.arange(len(p)), -1)]), 'p')
        if 'triangles' not in t: continue
        c = tuple(np.floor(p.mean(0) / 250).astype(int)); B.setdefault((c, F[k]), []).append((A, f, u)); v = t['vertices']; B.setdefault((c, ROOF[int(rng.integers(0, 3))]), []).append((np.c_[v, np.full(len(v), h)], t['triangles'], v / 6)); n += 1
    for (c, m), L in B.items(): b = np.cumsum([0] + [len(x[0]) for x in L]); put('house', np.vstack([x[0] for x in L]), np.vstack([x[1] + o for x, o in zip(L, b)]), np.vstack([x[2] for x in L]), m, up=m in ROOF)
    lap(f'{n} buildings'); (__import__("skytower").build(sys.modules[__name__])); trees(Z['trees'])


def trees(P):
    """Every crown the laser saw, as two crossed pictures; kinds by height, not surveyed."""
    S = json.loads(a.CARD_SIZE.read_text()); info = json.loads(str(np.load(a.PLANTS)['info'])); rng = np.random.default_rng(2); kinds = {'low': ['coprosma0', 'whitey1', 'karamu0'], 'mid': ['pohu0', 'mahoe1', 'kanuka0', 'pohu2', 'karamu1'], 'high': ['pohu1', 'spread0', 'kohe0', 'kanuka1', 'norfolk0']}; z = ground(P[:, :2]); bad = within(P[:, :2], z, 1.2, flat=25.); 
    for d in D: xy = np.round(P[:, :2] - d['o']).astype(int); H, W = d['m'].shape; k = (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < W) & (xy[:, 1] < H); k[k] &= d['m'][xy[k, 1], xy[k, 0]]; bad |= k
    m = np.zeros((NY, NX), 'u1'); [cv2.fillPoly(m, [np.round(b['p'] - (X0, Y0)).astype('i4')], 1) for b in pickle.load(open(DATA / 'town.pkl', 'rb'))['buildings']]; m = cv2.dilate(m, np.ones((3, 3), 'u1')); q = np.round(P[:, :2] - (X0, Y0)).astype(int).clip(0, (NX - 1, NY - 1)); roof_ = m[q[:, 1], q[:, 0]] > 0; print('   trees on roofs left out:', int((roof_ & ~bad).sum())); bad |= roof_ | onpad(P[:, :2], 1.5)
    S_ = []; gr = green(); bm = m                          # dense shrubs from the barrier up the bank, where the photo is green (films)
    for o in RIMS:
        for lo_, hi_, st in ((1.2, 2.6, 2), (2.8, 5.0, 3), (5.2, 8.5, 4)): k = np.arange(rng.integers(0, st), len(o['p']), st); k = k[~o['cut'][k]]; S_.append(np.c_[o['p'][k] - o['n'][k] * rng.uniform(lo_, hi_, (len(k), 1)) + rng.normal(0, .4, (len(k), 2)), rng.gamma(9., .2, len(k)).clip(.9, 3.4)])
    gy, gx = np.gradient(cv2.GaussianBlur(GROUND.astype('f4'), (0, 0), 1.5)); yy, xx = np.nonzero((np.hypot(gx, gy) > .22) & gr & (rng.random(gr.shape) < 1 / 7.)); q = np.c_[xx + X0, yy + Y0] + rng.uniform(-.5, .5, (len(xx), 2)); big_ = SKIND.astype(bool); far = cKDTree(SC[big_]).query(q, distance_upper_bound=42.)[0]; q = q[(far > 8) & np.isfinite(far)]; q = q[rng.permutation(len(q))[:38000]]; S_.append(np.c_[q, rng.gamma(9., .27, len(q)).clip(1.2, 4.6)]); print('   shrubs on the banks:', len(q))      # steep ground by the motorway is planted all over (drives of 2 Jan 2027)
    S_ = np.vstack(S_); q = np.round(S_[:, :2] - (X0, Y0)).astype(int); k = (q >= 0).all(1) & (q[:, 0] < NX) & (q[:, 1] < NY); S_, q = S_[k], q[k]; k = gr[q[:, 1], q[:, 0]] & (bm[q[:, 1], q[:, 0]] == 0) & (TURNLAND[q[:, 1], q[:, 0]] < .3); S_ = S_[k]; zs = np.array(map_coordinates(GROUND, [S_[:, 1] - Y0, S_[:, 0] - X0], order=1)); no = within(S_[:, :2], zs, 1.0, flat=25.) | onpad(S_[:, :2], 1.)
    for d in D: xy = np.round(S_[:, :2] - d['o']).astype(int); H, W = d['m'].shape; k = (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < W) & (xy[:, 1] < H); k[k] &= d['m'][xy[k, 1], xy[k, 0]]; no |= k
    S_, zs = S_[~no], zs[~no]; print('   shrubs along the edges:', len(S_)); P, z = np.vstack([P[~bad], S_]), np.r_[z[~bad], zs]; B = {}; d_, j_ = TREE.query(P[:, :2], 160); e_ = P[:, None, :2] - SC[j_]; side_ = np.where((np.abs((e_ * ST[j_]).sum(2)) < 4) & (SH[j_] > z[:, None] - 5) & (SH[j_] < z[:, None] + P[:, 2:] + 1), np.abs((e_ * SN[j_]).sum(2)) - SLW[j_] / 2, 99.).min(1); lim = np.maximum((side_ + .3) / .6, 1.)         # a crown is up to 1.2 times as wide as the tree is tall
    lim = lim; print('   trees and shrubs made smaller so that no branch hangs in a lane:', int((P[:, 2] > lim).sum())); P[:, 2] = np.minimum(P[:, 2], lim)
    for (x, y, h), g_ in zip(P, z):
        q = kinds['low' if h < 4 else 'mid' if h < 10 else 'high']; s = q[int(rng.integers(len(q)))]; m, w = a.CARD(s, np.ones(3) * 1.0, S[s]); f = (h * 1.05) / w; w2 = w * f * rng.uniform(.9, 1.15) / 2; t = rng.uniform(0, np.pi); c = (int(x // 120), int(y // 120)); Q = []
        for q in (t, t + np.pi / 2): u = np.array([np.cos(q), np.sin(q)]) * w2; Q += [[x - u[0], y - u[1], g_ - .1], [x + u[0], y + u[1], g_ - .1], [x + u[0], y + u[1], g_ + w * f], [x - u[0], y - u[1], g_ + w * f]]
        B.setdefault((c, m), []).append(np.array(Q))
    for (c, m), L in B.items():
        V = np.vstack(L); k = len(L); T = (np.arange(2 * k)[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3); V3 = ax(V); a.add('plants', V3, np.tile((0., .8, .6), (len(V), 1)), np.tile([[0, 1], [1, 1], [1, 0], [0, 0]], (2 * k, 1)).astype(float), T, m, 0., 1500., shadow=True)
    lap(f'{len(P)} trees')


def waves():
    """Small waves, a picture that fits on to itself."""
    n = 1024; y, x = np.mgrid[0:n, 0:n] / n * 2 * np.pi; r = np.random.default_rng(8); h = np.zeros((n, n), 'f4')
    for _ in range(90): k = 5 * 2 ** r.uniform(0, 3.6); t = r.normal(.6, .7); i, j = round(k * np.cos(t)), round(k * np.sin(t)); h += np.sin(i * x + j * y + r.uniform(0, 6.3)).astype('f4') / k ** .55
    h /= h.std(); return (np.array((30, 88, 92)) + (h * 5. + np.clip(h - 1.4, 0, 2) * 9)[..., None] * np.array((.8, 1., 1.))).clip(0, 255).astype('u1')


def pits():
    """Original game only: the ground under the pit boxes and the lane beside them as a surface of its own, PITS, or its drivers steer from the box straight for the driving line. Stops well before both ends of the lane."""
    import re, routes; from shapely.geometry import LineString, Polygon; from matplotlib.path import Path as P_
    p, _ = routes.pitline(sys.modules[__name__]); area = P_(np.array(LineString(p[66:161]).buffer(3.6).union(Polygon(p[72:158]).buffer(0)).simplify(.05).exterior.coords)); new = []; n = 0
    for m in a.MESH:
        if not re.match(r'\d+(ROAD|YARD|GRASS)_', m[0]): new.append(m); continue
        T = m[2].reshape(-1, 3); c = m[1][T][:, :, :3].mean(1); k = area.contains_points(np.c_[c[:, 0], -c[:, 2]])
        for q, name in ((~k, m[0]), (k, re.sub(r'^(\d+)[A-Z]+_', r'9\g<1>PITS_', m[0]))):
            if q.any(): used, inv = np.unique(T[q], return_inverse=True); v = m[1][used]; lo, hi = v[:, :3].min(0), v[:, :3].max(0); new.append((name, v, inv.astype('<u2').ravel(), *m[3:8], (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2))); n += int(q.sum()) * name.count('PITS')
    a.MESH[:] = new; lap(f'{n} faces of pit surface')


if __name__ == '__main__':
    import shutil; [shutil.rmtree(OUTD / q, ignore_errors=True) for q in ('ai', 'data', 'ui', 'freeroam', 'grafton', 'ramps')]; [(OUTD / q).unlink(missing_ok=True) for q in ('models.ini', 'map.png')]; OUTD.mkdir(parents=True, exist_ok=True); CONC = a.plain('concrete', a.tex('concrete', aged((140, 137, 129), 3)), .9); PANEL = a.plain('panel', a.tex('panel', aged((134, 132, 126), 5, .15, 4)), .9); FOLD = a.plain('folded', a.tex('folded', folded()), .9); CONC2 = colour('concrete_dark', (128, 125, 118)); CONC3 = colour('concrete_pale', (196, 194, 188)); CREAM = colour('cream', (206, 192, 156)); RIBBED = a.plain('ribbed', a.tex('ribbed', ribbed()), .9); LIGHT = colour('lightstrip', (255, 236, 190), glow=3.); DARK = colour('dark', (40, 40, 40)); STEEL = colour('steel', (150, 153, 155), .6); [twin(m) for m in (CONC, CONC2, CREAM, RIBBED, PANEL, FOLD)]; WATER = a.plain('water', a.tex('water', waves()), .08); WHITE = colour('white_paint', (226, 226, 220), .8, 4); ROOF = [colour('roof_a', (118, 118, 116)), colour('roof_b', (150, 150, 148)), colour('roof_c', (104, 84, 76))]
    land(); walls(); screens(); decks(); covered(); holes(); edges(); guard(); close_edges(); lines(); lamps(); gantries(); overhead(); bends(); import bridge; bridge.build(sys.modules[__name__]); import roadside; roadside.build(sys.modules[__name__]); import noses; noses.build(sys.modules[__name__]); town()
    np.save(DATA / 'lamps.npy', np.array(LAMPS)); painted(); import routes; E = routes.make(sys.modules[__name__]); os.environ.get('ORIGINAL') and pits(); lap('routes')
    with ThreadPoolExecutor(6) as ex: [None for _ in ex.map(lambda n: len(a.packed(n)), list(a.TEX))]
    lap('pictures packed'); a.write(OUTD / f'{ID}.kn5')
    for stem, e in E.items(): a.write(OUTD / f'start_{stem}.kn5', e); a.ini(OUTD / f'models_{stem}.ini', [(f'MODEL_{i}', dict(FILE=f, POSITION='0,0,0', ROTATION='0,0,0')) for i, f in enumerate((f'{ID}.kn5', f'start_{stem}.kn5'))])
    lap('written')
