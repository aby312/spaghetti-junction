"""Where cars start, the computer drivers' line, map and the small text files, for three layouts of the same roads.
freeroam: the line is one closed grand tour, over the Harbour Bridge to Onewa Road and back; ramps: six kilometres of real off and on ramps (both: ways.py); everybody else may drive anywhere. grafton: a drift loop of a kilometre, Port ramp, Stanley Street, hairpin on the crossing, Grafton Road."""
import json, os, struct
import cv2, networkx as nx, numpy as np
from scipy.ndimage import gaussian_filter1d as G1


PARKS = dict(freeroam=60 + 7 * np.arange(24), ramps=60 + 7 * np.arange(12))                       # freeroam: 24 places along the left edge of the motorway, 120 to 442 m after the line, 14 m apart and turned 22 degrees towards the road, so that a car drives off past the one in front (no pit lane there); points of the line, 2 m each
LOOP = ((1022., 423.), (1192., 500.), (1335., 622.), (1331., 607.), (1197., 458.), (1089., 328.), (1064., 437.))       # places the drift loop goes by, in order


def loop(W):
    """The drift loop: shortest way on the roads as they are driven from the Port ramp to Grafton Road and back."""
    M = nx.DiGraph(); near = lambda q: int(W.R[W.SR[j]]['own'][W.SI[j]]) if (j := int(W.TREE.query(q)[1])) >= 0 else None
    for i, w in enumerate(W.N): L = float(np.hypot(*np.diff(w['p'], axis=0).T).sum()); M.add_edge(w['n'][0], w['n'][-1], way=i, len=L); w['one'] or M.add_edge(w['n'][-1], w['n'][0], way=-i - 1, len=L)
    A, B = near(LOOP[0]), near(LOOP[5]); go = lambda u, v: (lambda n: [M[x][y]['way'] for x, y in zip(n, n[1:])])(nx.dijkstra_path(M, W.N[u]['n'][-1], W.N[v]['n'][0], weight='len')); return [A] + go(A, B) + [B] + go(B, A)


def hairpin(p, C, r=10.):
    """The line through the crossing: swings left, then round C to the right, instead of two square corners. p: closed line, a point each metre."""
    from scipy.interpolate import CubicSpline
    d = np.hypot(*(p - C).T); k = np.flatnonzero(d < 30); assert np.diff(k).max() == 1, 'the crossing is at the end of the line'; a, b = k[0], k[-1]; u = p[a + 4] - p[a]; u /= np.hypot(*u); right = np.array([u[1], -u[0]]); f = np.radians(np.arange(8, 173, 12)); arc = C + r * (-right * np.cos(f)[:, None] + u * np.sin(f)[:, None]); q = np.vstack([p[a - 12:a + 1:4], arc, p[b:b + 13:4]]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; q = CubicSpline(s, q)(np.arange(0, s[-1], 1.)); return np.vstack([p[:a - 12], q, p[b + 13:]])


def corner(p, C, cut=17.):
    """One even curve in place of a square corner of the network near C."""
    t = np.roll(p, -3, 0) - np.roll(p, 3, 0); a_ = np.arctan2(t[:, 1], t[:, 0]); bend = np.abs(np.angle(np.exp(1j * (np.roll(a_, -4) - np.roll(a_, 4))))) * (np.hypot(*(p - C).T) < 14); i = int(bend.argmax()); c = int(cut); A, B = p[i - c], p[i + c]; u, v = p[i - c + 2] - p[i - c - 2], p[i + c + 2] - p[i + c - 2]; m = np.linalg.solve(np.c_[u, -v], B - A)[0]; K = A + u * m; s = np.linspace(0, 1, 60)[:, None]; q = A * (1 - s) ** 2 + 2 * K * s * (1 - s) + B * s ** 2; return np.vstack([p[:i - c], q[:-1], p[i + c:]])


def make(W): import ways; return dict(freeroam=layout(W, 'freeroam', W.NAME, ways.tour(W.N)), ramps=layout(W, 'ramps', W.NAME + ' - Ramps', ways.ramps(W.N)), grafton=layout(W, 'grafton', W.NAME + ' - Grafton Drift', loop(W)))


def pitline(W):
    """The pit lane through the car park beside Stanley Street, a point each metre: layers.PITS. Off every lane that is raced on, or the game takes passing cars for cars in the pits."""
    from scipy.interpolate import PchipInterpolator
    P = np.array(W.PITS); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; q = np.arange(0, s[-1], 1.); p = G1(np.c_[np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])], 1.8, axis=0, mode='nearest'); return p, W.ground(p)


def onto(p, z, L, ground):
    """The pit line carried on over to the driving line L and 4 m along it: the original game's drivers do not leave their boxes if it ends short (6.5 m here)."""
    from scipy.interpolate import CubicHermiteSpline
    p, z = p[:-6], z[:-6]; k = int(np.hypot(*(L - p[-1]).T).argmin()); s = np.r_[0, np.cumsum(np.hypot(*np.diff(np.roll(L, -k, 0)[:40], axis=0).T))]; at = lambda v, q: np.interp(v, s, np.roll(q, -k, 0)[:40]); e = lambda v: np.array([at(v, L[:, 0]), at(v, L[:, 1])]); u = p[-1] - p[-4]; u /= np.hypot(*u); m = s[11]; w = e(m + 1) - e(m - 1); w /= np.hypot(*w); g = np.hypot(*(e(m) - p[-1])); q = CubicHermiteSpline([0, g], [p[-1], e(m)], [u, w])(np.linspace(0, g, int(g) + 1)[1:]); q = np.vstack([q, [e(v) for v in np.linspace(m, s[13], 5)[1:]]]); return np.vstack([p, q]), np.r_[z, ground(q)]


def pitlane(W, D, road=None):
    p, z = pitline(W); p, z = onto(p, z, *road) if road else (p, z); A = W.ax(np.c_[p, z]); n = len(p); ds = np.r_[0, np.linalg.norm(np.diff(A, axis=0), axis=1)]; f = np.gradient(A, axis=0); f /= np.linalg.norm(f, axis=1)[:, None]; Q = np.zeros(n, [('p', '<3f4'), ('d', '<f4'), ('i', '<i4')]); Q['p'] = A + (0, .35, 0); Q['d'] = np.cumsum(ds); Q['i'] = np.arange(n)
    X = np.array([[14., 1, 0, 0, 200., 2., 2., 0, 0, 0, 1, 0, ds[i], *f[i], 0, 0] for i in range(n)], '<f4'); (D / 'ai/pit_lane.ai').write_bytes(struct.pack('<4i', 7, n, int(ds.sum() / 14 * 1000), 0) + Q.tobytes() + struct.pack('<i', n) + X.tobytes() + W.a.near_points(Q['p']))


OWN = [(76, 3.2, 0), (86, 4., -15), (96, 4., -15), (108, 4.8, 0), (136, 3.2, 0), (146, 4., 0), (154, 4., -15)]            # original game: seven pit boxes: metres along the pit line, metres to its left, degrees turned (less than 0: towards the line). The most for which each car can pull out while all others stand (src/pit_check.py)
def boxes(W):
    """24 places in rows of seven and five, clear of the bends, each facing the way the lane beside it runs: the converter refuses cars that stand across it."""
    out = []
    if os.environ.get('ORIGINAL'):
        p, _ = pitline(W); t = np.gradient(p, axis=0); t /= np.hypot(*t.T)[:, None]; h = lambda e: float(W.ground(np.atleast_2d(e))[0])
        for j, (i, o, y) in enumerate(OWN): f = t[i]; q = p[i] + np.array([-f[1], f[0]]) * o; c_, s_ = np.cos(np.radians(y)), np.sin(np.radians(y)); f = np.array([f[0] * c_ - f[1] * s_, f[0] * s_ + f[1] * c_]); l = np.array([-f[1], f[0]]); s = lambda e: np.array([e[0], (h(q + e * 1.5) - h(q - e * 1.5)) / 3, -e[1]]); F = s(f); F /= np.linalg.norm(F); L = s(l); L -= F * (F @ L); L /= np.linalg.norm(L); out.append((f'AC_PIT_{j}', np.array([[*L, 0], [*np.cross(F, L), 0], [*F, 0], [*W.ax(np.c_[q[None], [h(q)]])[0] + (0, .3, 0), 1]])))
        return out
    for j in range(24):
        v, up, u = ((.3, -2.4)[j // 7], -1., 8. + 5.3 * (j % 7)) if j < 14 else ((-6.6, -9.3)[(j - 14) // 5], 1., 7.5 + 5.7 * ((j - 14) % 5)); q = np.array([W.LOT(u, v)]); f = np.array([.7071, .7071]) * up; l = np.array([-f[1], f[0]]); h = lambda e: float(W.ground(np.atleast_2d(e))[0]); g3 = lambda e: np.array([e[0], (h(q[0] + e * 1.5) - h(q[0] - e * 1.5)) / 3, -e[1]]); F = g3(f); F /= np.linalg.norm(F); L = g3(l); L -= F * (F @ L); L /= np.linalg.norm(L); out.append((f'AC_PIT_{j}', np.array([[*L, 0], [*np.cross(F, L), 0], [*F, 0], [*W.ax(np.c_[q, [h(q[0])]])[0] + (0, .3, 0), 1]])))
    return out


BEGIN = dict(freeroam=(-1500, -990), grafton=(1250, 531), ramps=(830, -1060))        # where the lap begins, on a straight that runs east


def layout(W, stem, name, path):
    drift = stem == 'grafton'; PARK = PARKS.get(stem); a, g, ax, D = W.a, W.g, W.ax, W.OUTD; P, Z = [], []
    where = {}                                             # stations of every piece, in its own direction
    for r in W.R:
        for q in np.unique(r['own']): where[q] = r, np.flatnonzero(r['own'] == q)
    for w in path:
        r, k = where[w if w >= 0 else -w - 1]; k = k if w >= 0 else k[::-1]; c, h = r['c'][k], r['h'][k]; lan = W.N[r['own'][k[0]]]['lanes']; P.append(c); Z.append(h)
    p, z = np.vstack(P), np.concatenate(Z); k = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > .5]; p, z = p[k], z[k]
    if drift:                                              # begin on Stanley Street, a point each metre, round the crossing in one sweep
        i = int(np.argmin(np.hypot(*(p - LOOP[1]).T))); p, z = np.roll(p, -i, 0), np.roll(z, -i); s = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T))]; q = np.arange(0, s[-1], 1.); p0, z0 = np.c_[np.interp(q, s, np.r_[p[:, 0], p[0, 0]]), np.interp(q, s, np.r_[p[:, 1], p[0, 1]])], np.interp(q, s, np.r_[z, z[0]]); p = corner(hairpin(p0, np.array(W.PADS[0][0])), np.array(W.PADS[1][0]) + 4.); d = np.abs(np.arange(len(p))[:, None] / len(p) - np.arange(len(p0))[None] / len(p0)); d = np.minimum(d, 1 - d); z = z0[(np.hypot(p[:, None, 0] - p0[None, :, 0], p[:, None, 1] - p0[None, :, 1]) + 400 * d).argmin(1)]
    else:                                                  # square corners of the network made round, as on the drift loop
        i = int(np.argmin(np.hypot(*(p - BEGIN[stem]).T))); p, z = np.roll(p, -i, 0), np.roll(z, -i); s = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T))]; q = np.arange(0, s[-1], 1.); p0, z0 = np.c_[np.interp(q, s, np.r_[p[:, 0], p[0, 0]]), np.interp(q, s, np.r_[p[:, 1], p[0, 1]])], np.interp(q, s, np.r_[z, z[0]]); p = corner(p0, np.array(W.PADS[2][0]), 15.)
        if stem == 'ramps': p = corner(hairpin(p, np.array(W.PADS[0][0])), np.array(W.PADS[1][0]) + 4.)
        far = lambda v, m: np.c_[v, np.linspace(0, .3 * len(p0), m, endpoint=False)]; z = z0[W.cKDTree(far(p0, len(p0))).query(far(p, len(p)))[1]]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T))]; n = int(s[-1] / 2); q = np.linspace(0, s[-1], n, endpoint=False); f = lambda v: np.interp(q, s, np.r_[v, v[0]]); p = np.c_[f(p[:, 0]), f(p[:, 1])]; z = f(z); p = G1(p, 1.2 if drift else 2. if stem == 'ramps' else 5., axis=0, mode='wrap')
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0); t /= np.hypot(*t.T)[:, None]; N = np.c_[-t[:, 1], t[:, 0]]; und = np.zeros(n, bool); d, j = W.TREE.query(p, 8); ok = np.abs(W.SH[j] - z[:, None]) < 1.; j = j[np.arange(n), np.where(ok.any(1), ok.argmax(1), 0)]; e = p - W.SC[j]; own = W.SH[j] + W.SG[j] * (e * W.ST[j]).sum(1) + W.SX[j] * (e * W.SN[j]).sum(1); z = np.where(W.SL[j] == -1, own, W.top(p, own)); half = np.where(W.onpad(p), 3., W.SW[j] / 2); x = W.SX[j] * np.sign((W.ST[j] * t).sum(1)); L, R = half.copy(), half.copy()
    if not drift:                                          # between the walls, and early in the lanes it needs
        import line; own_ = W.SR[j]; T_ = W.cKDTree(p); W.mend(line.mend(p, z, x, half, W.solid(False), lambda q, h, own=False: W.within(q, h, -.25 if own else -.05, skip=None if own else own_[T_.query(q)[1]], lanes=True, flat=2.))); p, L, R = line.ease(p, z, x, half, W.solid()); t, N = line.frame(p); d, j = W.TREE.query(p, 8); ok = np.abs(W.SH[j] - z[:, None]) < 1.; j = j[np.arange(n), np.where(ok.any(1), ok.argmax(1), 0)]; e = p - W.SC[j]; own = W.SH[j] + W.SG[j] * (e * W.ST[j]).sum(1) + W.SX[j] * (e * W.SN[j]).sum(1); z = np.where(W.SL[j] == -1, own, W.top(p, own)); x = W.SX[j] * np.sign((W.ST[j] * t).sum(1))
    half, off = (L + R) / 2, (R - L) / 2
    # begin on the long straight of the Northwestern, west of the junction
    i0 = int(np.argmin(np.hypot(*(p - BEGIN[stem]).T) + 1e3 * (t[:, 0] < 0))); roll = lambda v: np.roll(v, -i0, 0); p, z, t, N, half, off, x = map(roll, (p, z, t, N, half, off, x)); L, R = half - off, half + off
    if not drift:                                          # grid and parked cars: the field stays together in the middle
        edge = L.copy(); k = np.arange(-130, PARK[-1] + 8); m = L.copy(); m[k] = np.minimum(m[k], 5.); L = np.minimum(L, line.early(m, 2.)); m = R.copy(); m[k] = np.minimum(m[k], 5.); R = np.minimum(R, line.early(m, 2.)); half, off = (L + R) / 2, (R - L) / 2
    A = ax(np.c_[p, z]); w = np.linspace(-1, 1, 7); O = half[:, None] * w; RV = ax(np.concatenate([p[:, None] + N[:, None] * O[..., None], (z[:, None] + x[:, None] * O)[..., None]], -1).reshape(-1, 3)).reshape(n, 7, 3); Lf = np.c_[N[:, 0], 0 * z, -N[:, 1]]; ds = np.r_[0, np.linalg.norm(np.diff(A, axis=0), axis=1)]; pay, _, S, _ = g.line_data(A, A, Lf, O, RV, half, off); r = np.array([q['radius'] for q in pay]); v = np.minimum(np.sqrt(9. * r), 55.)
    for _ in range(2):
        v[0] = min(v[0], v[-1])
        for i in range(1, n): v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 6 * ds[i]))
        v[-1] = min(v[-1], v[0])
        for i in range(n - 2, -1, -1): v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 13 * ds[i + 1]))
    acc = np.gradient(v ** 2 / 2) / np.maximum(ds, .5); X = np.array([[v[i], acc[i] > -.5, np.clip(-acc[i] / 9, 0, 1), 0, q['radius'], q['sides_0'], q['sides_1'], q['camber'], q['direction'], *[q['normal'][c] for c in 'xyz'], ds[i], *[q['forwardVector'][c] for c in 'xyz'], 0, q['grade']] for i, q in enumerate(pay)], '<f4'); sec = float((ds[1:] / v[1:]).sum()); UI = D / 'ui' / stem; D = D / stem; [k.mkdir(parents=True, exist_ok=True) for k in (D / 'ai', D / 'data', UI)]
    def ai(name, m): Q = np.zeros(m, [('p', '<3f4'), ('d', '<f4'), ('i', '<i4')]); Q['p'] = A[:m] + (0, .35, 0); Q['d'] = S[:m]; Q['i'] = np.arange(m); (D / 'ai' / name).write_bytes(struct.pack('<4i', 7, m, int(sec * 1000), 0) + Q.tobytes() + struct.pack('<i', m) + X[:m].tobytes() + a.near_points(Q['p']))
    ai('fast_lane.ai', n); pitlane(W, D, (p, W.ground) if os.environ.get('ORIGINAL') and drift else None)
    if os.environ.get('ORIGINAL') and not drift: k = np.arange(PARK[0] - 6, PARK[-1] + 25); m = len(k); Q = np.zeros(m, [('p', '<3f4'), ('d', '<f4'), ('i', '<i4')]); Q['p'] = A[k] + (0, .35, 0); Q['d'] = S[k] - S[k[0]]; Q['i'] = np.arange(m); (D / 'ai/pit_lane.ai').write_bytes(struct.pack('<4i', 7, m, int((ds[k[1:]] / v[k[1:]]).sum() * 1000), 0) + Q.tobytes() + struct.pack('<i', m) + X[k].tobytes() + a.near_points(Q['p']))          # no pit lane there: a piece of the driving line beside the places
    def spot(i, o, up, turn=0.): i = i % n; c_, s_ = np.cos(np.radians(turn)), np.sin(np.radians(turn)); d_ = t[i] * c_ + N[i] * s_; f = np.r_[d_, (z[(i + 2) % n] - z[i - 2]) / 8]; f = np.array([f[0], f[2], -f[1]]); f /= np.linalg.norm(f); l = np.array([-d_[1], 0, -d_[0]]); u = np.cross(f, l); q = p[i] + N[i] * o; return np.array([[*l, 0], [*u, 0], [*f, 0], [*ax(np.array([[*q, z[i] + x[i] * o]]))[0] + (0, up, 0), 1]])
    E = [(f'AC_{k}_{j}', spot(-6 - 5 * (j // 3), (-3.5, 0., 3.5)[j % 3], .3) if drift else spot(-6 - 4 * j, (1.9, -1.9)[j % 2], .3)) for k in ('START', 'PIT') for j in range(24)] + [('AC_HOTLAP_START_0', spot(-60, 0., .3))]; E = [e for e in E if '_PIT_' not in e[0]] + (boxes(W) if drift else [(f'AC_PIT_{j}', spot(i, edge[i] - 1.4, .3, -22.)) for j, i in enumerate(PARK)])
    for k in range(3): i = n * k // 3; E += [(f'AC_TIME_{k}_L', spot(i, L[i] + 1, 1.)), (f'AC_TIME_{k}_R', spot(i, -R[i] - 1, 1.))]
    # map: every road, not only the tour
    own = [ax(np.vstack([np.c_[p, z], np.c_[p, z][:1]]))[:, [0, 2]]]; allp = np.vstack(own if drift else [ax(np.c_[r['c'], r['h']])[:, [0, 2]] for r in W.R]); lo, hi = allp.min(0), allp.max(0); sc = max(hi - lo) / 1400; im = np.zeros((int((hi - lo)[1] / sc) + 40, int((hi - lo)[0] / sc) + 40, 4), 'u1')
    for q in own if drift else [ax(np.c_[r['c'], r['h']])[:, [0, 2]] for r in W.R]: cv2.polylines(im, [np.round(((q - lo) / sc + 20) * 16).astype('i4')], False, (255, 255, 255, 255), 9 if drift else 3, cv2.LINE_AA, 4)
    cv2.imwrite(str(D / 'map.png'), im); a.ini(D / 'data/map.ini', [('PARAMETERS', dict(WIDTH=im.shape[1], HEIGHT=im.shape[0], MARGIN=20, SCALE_FACTOR=round(sc, 5), MAX_SIZE=1600, X_OFFSET=round(-lo[0] + 20 * sc, 3), Z_OFFSET=round(-lo[1] + 20 * sc, 3), DRAWING_SIZE=10))])
    sf = lambda key, fr, valid=1, **x: dict(KEY=key, FRICTION=fr, DAMPING=0, WAV='', WAV_PITCH=0, FF_EFFECT='NULL', DIRT_ADDITIVE=0, IS_VALID_TRACK=valid, BLACK_FLAG_TIME=0, SIN_HEIGHT=0, SIN_LENGTH=0, IS_PITLANE=0, VIBRATION_GAIN=0, VIBRATION_LENGTH=0) | x
    a.ini(D / 'data/surfaces.ini', [(f'SURFACE_{i}', s) for i, s in enumerate((sf('ROAD', 1.), sf('YARD', .97), sf('GRASS', .62, WAV='grass.wav', DAMPING=.03, DIRT_ADDITIVE=1, SIN_HEIGHT=.03, SIN_LENGTH=.5, VIBRATION_GAIN=.2, VIBRATION_LENGTH=.6), *([sf('PITS', 1.) | dict(IS_PITLANE=int(drift))] if os.environ.get('ORIGINAL') else [])))]); a.ini(D / 'data/lighting.ini', [('LIGHTING', dict(SUN_PITCH_ANGLE=50, SUN_HEADING_ANGLE=30))])
    cams = list(range(0, n, 110)); SEE = W.sight(); EYE = []; blind = []
    for i in cams:                                         # of sixteen places beside the road, the one from which most of its stretch can be seen
        k = np.arange(i + 4, min(i + 110, n), 7) % n; car = np.c_[p[k], z[k] + .9]; best = None
        for sd in (1, -1):
            for dk in (60, 46, 74, 32):
                for up_ in (3., 4.6):
                    m = (i + dk) % n; o = (L[m] - .3) if sd > 0 else -(R[m] - .3); e = np.r_[p[m] + N[m] * o, z[m] + x[m] * o + up_]; f_ = np.linspace(.06, .94, 40)[:, None, None]; q = (e + (car - e) * f_).reshape(-1, 3); free = (SEE.query(q)[0] > .45).reshape(40, -1).all(0); sc = free.mean() + .02 * (dk == 60) + .01 * (sd > 0)
                    if best is None or sc > best[0]: best = sc, e, free.mean(), m
        EYE.append(best[1]); best[2] < .6 and blind.append((i * 2, round(float(best[2]), 2)))
    print(f'   {stem}: {len(cams)} cameras; less than 60 % of the stretch in view:', blind[:20])
    def cam(j, i): e = ax(EYE[j][None])[0]; to = ax(np.r_[p[(i + 60) % n], z[(i + 60) % n] + .8][None])[0] - e; to = to if np.hypot(to[0], to[2]) > 1. else -spot(i + 60, 0, 0)[2, :3]; return e, to / np.linalg.norm(to)
    a.ini(D / 'data/cameras.ini', [('HEADER', dict(VERSION=3, CAMERA_COUNT=len(cams), SET_NAME='Roadside'))] + [(f'CAMERA_{j}', (lambda e, q: dict(NAME=j, POSITION=' ,'.join(f'{c:.3f}' for c in e), FORWARD=' ,'.join(f'{c:.4f}' for c in q), UP='0 ,1 ,0', MIN_FOV=12, MAX_FOV=55, IN_POINT=round(i / n, 6), OUT_POINT=round(min(i + 110, n) / n, 6), SHADOW_SPLIT0=15, SHADOW_SPLIT1=80, SHADOW_SPLIT2=300, NEAR_PLANE=.3, FAR_PLANE=8000, MIN_EXPOSURE=0, MAX_EXPOSURE=10000, DOF_FACTOR=0, DOF_RANGE=10000, DOF_FOCUS=0, DOF_MANUAL=0, SPLINE='', SPLINE_ROTATION=0, FOV_GAMMA=.5, SPLINE_ANIMATION_LENGTH=15, IS_FIXED=0))(*cam(j, i))) for j, i in enumerate(cams)])
    km = sum(len(r['c']) for r in W.R) * W.STEP / 1e3; (UI / 'ui_track.json').write_text(json.dumps(dict(name=name, description='Alpha, an early version. ' + ("A drift loop of a kilometre in Auckland's Grafton Gully: the banked Port ramp loop down to Stanley Street, a hairpin on the crossing, back and up round the corner into Grafton Road, over the bridge above itself. The rest of the junction is open too." if drift else 'Off the motorway and on again: Wellesley Street, Grafton Road, the Port ramp, Stanley Street, then south to Gillies Avenue and back. Real roads all the way round, and the rest of the map is open too.' if stem == 'ramps' else f"Auckland's Central Motorway Junction at true scale, from laser survey data: {km:.0f} km of motorway, ramps, viaducts, tunnel and city streets, with the Harbour Bridge and the universities, all joined up. Open two-directional roads to drive as you like; the line is one grand tour."), tags=['drift', 'circuit', 'city', 'original', 'New Zealand'] if drift else [stem if stem == 'ramps' else 'freeroam', 'motorway', 'city', 'original', 'New Zealand'], geotags=['-36.8630', '174.7590'], country='New Zealand', city='Auckland', length=str(int(S[-1])), width='6' if drift else '14', pitboxes=str(sum('_PIT_' in e[0] for e in E)), run='open' if stem == 'freeroam' else 'clockwise', author='Spaghetti Junction NZ project'), indent=1)); b = np.zeros((200, 355, 3), 'u1'); k = 200 / max(im.shape[:2]); q = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); y = np.zeros((200, 355, 4), 'u1'); oy, ox = (200 - q.shape[0]) // 2, (355 - q.shape[1]) // 2; y[oy:oy + q.shape[0], ox:ox + q.shape[1]] = q; cv2.imwrite(str(UI / 'outline.png'), y); pre = W.OUT_ / 'preview.jpg'; cv2.imwrite(str(UI / 'preview.png'), cv2.resize(cv2.imread(str(pre)), (355, 200), interpolation=cv2.INTER_AREA) if pre.exists() else y[..., :3])
    print(f'{stem}: tightest radius {r.min():.0f} m, line {S[-1] / 1e3:.2f} km, about {sec / 60:.1f} min; {len(path)} pieces'); np.savez(W.DATA / dict(freeroam='tour.npz').get(stem, stem + '.npz'), p=p - N * off[:, None], z=z, half=half, line=p, x=x, L=L, R=R); return E
