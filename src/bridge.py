"""The Auckland Harbour Bridge round the decks that src/layers.py makes. Places and heights measured in the laser survey (class 17); shapes checked against photos (docs/films.md), sizes of single members by eye."""
import cv2, numpy as np
O, U = np.array([-1433.02, 2543.23]), np.array([.46290, .88641]); W = np.array([-U[1], U[0]])          # start of the bridge in the south, along it, to its left (west)
TOP = np.array([(610, 41.4), (625, 42.2), (640, 44.9), (655, 48.4), (670, 52.2), (685, 55.8), (700, 59.0), (715, 60.8), (730, 62.3), (745, 63.3), (760, 63.9), (775, 64.3), (790, 64.4), (805, 64.4), (820, 64.3), (835, 63.9), (850, 63.3), (865, 62.3), (880, 60.8), (895, 58.9), (910, 56.0), (925, 52.1), (940, 48.5), (955, 45.0), (970, 42.3), (985, 41.4)])      # metres along, height of the upper chord
DECK = np.array([(0, 9.8), (100, 15.), (200, 20.), (300, 25.), (400, 29.9), (500, 34.8), (600, 39.7), (650, 42.), (700, 44.3), (750, 45.9), (797, 46.3), (850, 45.7), (900, 44.2), (950, 41.9), (1000, 39.3), (1100, 34.1), (1200, 29.), (1400, 19.)])      # the road along the bridge
MID, PANEL = 797.5, 15.25                          # crown, metres from one upright to the next; every second one ends in a peak of the bracing
PIER, ARCH = (157., 259., 375., 498., 675.5, 919.5), (675.5, 919.5)              # metres along; the two that carry the arch
GANTRY = (373.5, 671., 922.)                     # lane signals
WEST, EAST = 4.7, -10.                           # the trusses, off the middle line


def w_at(s, w, z): return np.r_[O + U * s + W * (-1.5 - (s - 100) * .0218 + w), z]
def at(s, left, z): return w_at(s, (WEST if left else EAST) - .0022 * (s - 700), z)
def deck(s): return float(np.interp(s, *DECK.T))
def top(s): return float(np.interp(s, *TOP.T)) - .4
def edge(s, left): return (16.2 - (s - 300) * .0028) if left else (-19.2 - (s - 300) * .0026)


def prism(B, name, L, mat, surface=None):
    """Cross sections (each the same number of corners) joined to a closed body."""
    L = np.asarray(L, float); n, m = L.shape[:2]; L = np.concatenate([L, L[:, :1]], 1); mid = L[:, :-1].mean((0, 1)); V = []
    for j in range(m):                              # every side its own corners, so that edges stay sharp
        A = L[:, j:j + 2]; F = B.rows(A); P = A.reshape(-1, 3); c = L[:, :-1].mean(1).repeat(2, 0); nn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); out = ((P[F].mean(1) - c[F].mean(1)) * nn).sum(1).sum(); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A[:, 0], axis=0), axis=1))]; B.put(name, P, F if out > 0 else F[:, ::-1], np.stack([np.repeat(d[:, None] / 7, 2, 1), np.repeat([[0, .5]], n, 0)], -1).reshape(-1, 2), mat, surface)
    for k, s in ((0, -1), (-1, 1)):
        P = L[k, :-1]; F = np.array([[0, i, i + 1] for i in range(1, m - 1)]); nn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]).sum(0); ax = L[-1].mean(0) - L[0].mean(0); B.put(name, P, F if (nn @ ax) * s > 0 else F[:, ::-1], P[:, :2] / 7, mat, surface)


FOOT, FDIR = np.array([-690.70, 1615.16]), np.array([.459, .888])      # Jacobs Ladder footbridge at St Marys Bay: middle and direction
def foot(d):
    """Is this deck that footbridge? It gets a steel truss, no concrete edge."""
    y, x = np.nonzero(d['m']); return 200 < len(x) < 900 and np.hypot(x.mean() + d['o'][0] - FOOT[0], y.mean() + d['o'][1] - FOOT[1]) < 8


def ladder(B):
    """Its truss: floor 11.2 to 11.6 m and roof 3.1 m above from the laser survey, 4.6 m wide; the zigzag from a drive under it."""
    G = B.colour('foot_steel', (132, 138, 134), .5); n = np.array([-FDIR[1], FDIR[0]]); S = np.linspace(-52, 46, 29); z = lambda s: float(np.interp(s, (-52, -4, 46), (11.15, 11.62, 11.15))); P = lambda s, w, h: np.r_[FOOT + FDIR * s + n * (w + .012 * s), z(s) + h]
    for i, (a, b) in enumerate(zip(S, S[1:])):
        m = (a + b) / 2
        for w in (-2.3, 2.3):
            B.box(P(a, w, .05), P(b, w, .05), .24, G); B.box(P(a, w * .8, 3.05), P(b, w * .8, 3.05), .2, G); B.box(P(a, w, .1), P(m, w * .8, 3.), .13, G); B.box(P(m, w * .8, 3.), P(b, w, .1), .13, G); B.box(P(a, w, 1.1), P(b, w, 1.1), .06, G)
        B.box(P(m, -1.84, 3.05), P(m, 0, 3.4), .11, G); B.box(P(m, 0, 3.4), P(m, 1.84, 3.05), .11, G); B.box(P(a, 0, 3.4), P(b, 0, 3.4), .1, G)
    B.lap('the footbridge at St Marys Bay has its steel truss')


def build(B):
    """B: the builder (src/build.py), for its materials and shapes."""
    G = B.colour('bridge_steel', (196, 201, 200), .5, 4); D = B.colour('bridge_steel_dark', (150, 157, 157), .6, 4); C = B.colour('bridge_pier', (164, 161, 152), .9, 7); R = B.colour('bridge_rail', (120, 126, 126), .5); up, low = top, lambda s: deck(s) + .7; n = 0; K = np.arange(-10, 11); S = MID + K * PANEL
    for left in (True, False):                      # the arch: two chords, uprights, bracing, a hand rail for the walk over the top
        E = np.r_[612., S, 983.]
        for a, b in zip(E, E[1:]):
            lowest = min(up(a) - low(a), up(b) - low(b)); B.box(at(a, left, up(a)), at(b, left, up(b)), .5 if lowest < 2.5 else .8, G, 'wall' if lowest < 3 else None)
            for h in (.95, 1.45): B.box(at(a, left, up(a) + h), at(b, left, up(b) + h), .05, R)
            for s in np.linspace(a, b, 5)[:-1]: B.box(at(s, left, up(s) + .2), at(s, left, up(s) + 1.45), .05, R)
        for a, b in zip(S, S[1:]): B.box(at(a, left, low(a) - .1), at(b, left, low(b) - .1), .26, R, 'wall'); B.box(at(a, left, low(a) + .4), at(b, left, low(b) + .4), .16, R, 'wall')
        for k, s in zip(K, S):
            if up(s) - low(s) < 2: continue
            B.box(at(s, left, low(s) - 1), at(s, left, up(s)), .34 if k % 2 == 0 else .42, G, 'wall'); n += 1
            if k % 2:
                B.box(at(s - 1.3, left, up(s) - .6), at(s + 1.3, left, up(s) - .6), .62, G)                 # the plates where members meet
                for j in (k - 1, k + 1):
                    t = MID + j * PANEL
                    if S[0] <= t <= S[-1]: B.box(at(s, left, up(s)), at(t, left, low(t) - .6), .46, G, 'wall')
    for k, s in zip(K, S):                          # overhead, only where a lorry fits below
        if up(s) - low(s) < 8: continue
        a, b = at(s, True, up(s)), at(s, False, up(s)); B.box(a, b, .42, G)
        if up(s) - low(s) > 11:
            c, d = a - (0, 0, 3.2), b - (0, 0, 3.2); B.box(c, d, .22, G); L = np.linspace(0, 1, 7); [B.box(a + (b - a) * u - (0, 0, 3.2 * (i % 2)), a + (b - a) * v - (0, 0, 3.2 * ((i + 1) % 2)), .12, G) for i, (u, v) in enumerate(zip(L, L[1:]))]
        if k < K[-1] and up(s + PANEL) - low(s + PANEL) >= 8: e, f = at(s + PANEL, True, up(s + PANEL)), at(s + PANEL, False, up(s + PANEL)); B.box(a, f, .2, G); B.box(b, e, .2, G)
    # below the road: the old bridge's girders, deeper over the piers, none under the arch; and the box girders of the lanes added in 1969
    X = np.r_[np.arange(64., 700., 8.85), np.arange(893., 1044., 8.85)]; near = lambda s, q: min(abs(s - p) for p in q); under = lambda s: deck(s) - 8.6 - 5. * max(0., 1 - near(s, PIER) / 30.) if not 675.5 < s < 919.5 else deck(s) - 1.5 - 12. * max(0., 1 - near(s, ARCH) / 27.) ** 1.5
    for left in (True, False):
        for i, (a, b) in enumerate(zip(X, X[1:])):
            if b - a > 9: continue
            g = max(ground(B, a, left), -9.)
            if under(a) < g + 1.: continue
            B.box(at(a, left, under(a)), at(b, left, under(b)), .55, D); B.box(at(a, left, deck(a) - 1.3), at(b, left, deck(b) - 1.3), .5, D); B.box(at(a, left, deck(a) - 1.3), at(a, left, under(a)), .28, D); p, q = (deck(a) - 1.3, under(b)) if i % 2 else (under(a), deck(b) - 1.3); B.box(at(a, left, p), at(b, left, q), .34, D)
            if left: B.box(at(a, True, under(a)), at(a, False, under(a)), .24, D); B.box(at(a, True, under(a)), at(b, False, under(b)), .18, D)
    Y = np.arange(70., 1180., 10.)
    for lo, hi in ((5.9, 14.6), (-18.2, -11.2)):
        A = []
        for s in Y: z = deck(s); h = 2.9 + 3. * max(0., 1 - near(s, PIER + (1040.,)) / 45.); t = (s - 300) * .0027; A.append([w_at(s, lo - t, z - .9), w_at(s, hi - t, z - .9), w_at(s, hi - t - 1.2, z - h), w_at(s, lo - t + 1.2, z - h)])
        prism(B, 'girder', A, G)
    for s in PIER:                                  # a solid wall that widens to a shelf at half its height; steel brackets on the shelf carry the outer lanes
        z = deck(s); f = z * .52; big = 2.5 if s in ARCH else 1.9; sec = lambda w0, w1, y, t: [w_at(s - t, w0, y), w_at(s + t, w0, y), w_at(s + t, w1, y), w_at(s - t, w1, y)]
        prism(B, 'bridgepier', [sec(-14.2, 9.2, -6., big * 1.25), sec(-13.4, 8.4, 1., big), sec(-12.9, 7.9, f - 8. if f > 12 else f * .4, big * .92), sec(-18.9, 13.9, f - 1.6, big * .95), sec(-18.9, 13.9, f, big * .95)], C); prism(B, 'bridgepier', [sec(-11.6, 6.4, f, big * .8), sec(-11.6, 6.4, under(s - .5) + .2, big * .7)], C)
        for w0, w1 in ((13., 11.2), (-18., -15.6)):
            for t in (-big * .6, big * .6): B.box(w_at(s + t, w0, f), w_at(s + t, w1, z - 5.6), .95, D)
    for s in np.arange(96., 1420., 34.):            # street lights along both edges, bent over the road
        for left in (True, False):
            e, d, z = edge(s, left) + (.75 if left else -.75), -1 if left else 1, deck(s); P = [w_at(s, e, z + .2), w_at(s, e, z + 7.6), w_at(s, e + d * .35, z + 8.9), w_at(s, e + d * 1.1, z + 9.6), w_at(s, e + d * 2.7, z + 9.9)]; [B.box(p, q, t, B.STEEL) for p, q, t in zip(P, P[1:], (.17, .13, .12, .11))]; B.box(P[-1], w_at(s, e + d * 3.4, z + 9.9), .24, B.DARK); B.LAMPS.append(P[-1] - (0, 0, .15))
    signals(B); flags(B); ladder(B); B.lap(f'Harbour Bridge: {n} uprights, {len(PIER)} piers')


def ground(B, s, left): return float(B.ground(at(s, left, 0.)[None, :2])[0])


def signals(B):
    """Gantries with the lane signals: green arrows for the lanes that run this way, a red cross for the others."""
    S = B.STEEL; mats = []
    for nm, rgb in (('go', (60, 255, 110)), ('stop', (255, 46, 36))):
        im = np.full((128, 128, 3), 14, 'u1')
        if nm == 'go': cv2.line(im, (64, 22), (64, 78), rgb, 16); cv2.fillPoly(im, [np.array([(26, 64), (102, 64), (64, 108)])], rgb)
        else: cv2.line(im, (26, 26), (102, 102), rgb, 16); cv2.line(im, (102, 26), (26, 102), rgb, 16)
        m = B.a.plain('signal_' + nm, B.a.tex('signal_' + nm, im), .5); B.a.MAT[m][2]['ksEmissive'] = 2.; mats.append(m)
    for s in GANTRY:
        z, e0, e1 = deck(s), edge(s, False) - .1, edge(s, True) + .1; spans = [(e0, e1)] if s < 600 else [(e0, EAST - .2), (WEST + .2, e1)]
        for a, b in spans:
            q = np.arange(a, b + .01, (b - a) / round((b - a) / 1.7))
            for y in (5.9, 7.6):
                for t in (-.6, .6): B.box(w_at(s + t, a, z + y), w_at(s + t, b, z + y), .15, S)
            for i, (u, v) in enumerate(zip(q, q[1:])):
                for t in (-.6, .6): B.box(w_at(s + t, u, z + (5.9 if i % 2 else 7.6)), w_at(s + t, v, z + (7.6 if i % 2 else 5.9)), .08, S)
                B.box(w_at(s - .6, u, z + 5.9), w_at(s + .6, u, z + 5.9), .08, S)
        for o in (e0, e1): B.box(w_at(s, o, z - .5), w_at(s, o, z + 7.7), .42, S, 'wall')
        for o, north in ((12.6, 1), (8.4, 1), (2.6, 1), (-.9, 1), (-4.7, 0), (-8.1, 0), (-13., 0), (-17., 0)):
            if s > 600 and EAST < o < WEST: continue
            B.box(w_at(s, o - .66, z + 5.65), w_at(s, o + .66, z + 5.65), 1.3, B.DARK)
            for face, d in ((1, -.76), (0, .76)):    # 1: seen by those who drive north
                e = -1 if face else 1; P = [w_at(s + d, o - e * .55, z + 5.1), w_at(s + d, o + e * .55, z + 5.1), w_at(s + d, o + e * .55, z + 6.2), w_at(s + d, o - e * .55, z + 6.2)]; F = np.array([[0, 1, 2], [0, 2, 3]]); nn = np.cross(P[1] - P[0], P[2] - P[0])[:2] @ U; F = F if (nn < 0) == bool(face) else F[:, ::-1]; B.put('signal', np.array(P), F, [[0, 1], [1, 1], [1, 0], [0, 0]], mats[0 if north == face else 1])


def flags(B):
    """New Zealand's flag on both poles of the arch."""
    h, w = 256, 512; im = np.full((h, w, 3), (1, 33, 105), 'u1'); R, V = (200, 16, 46), (255, 255, 255); J = np.full((128, 256, 3), (1, 33, 105), 'u1')
    for a, b in (((0, 0), (255, 127)), ((255, 0), (0, 127))): cv2.line(J, a, b, V, 26); cv2.line(J, a, b, R, 9)
    J[:, 107:149] = V; J[43:85] = V; J[:, 115:141] = R; J[51:77] = R; im[:128, :256] = J
    for x, y, r in ((384, 52, 17), (384, 208, 20), (334, 112, 17), (430, 98, 15)):
        for q, c in ((r + 6, V), (r, R)): t = np.arange(10) * np.pi / 5 - np.pi / 2; l = np.where(np.arange(10) % 2, .42, 1.) * q; cv2.fillPoly(im, [np.round(np.c_[x + l * np.cos(t), y + l * np.sin(t)]).astype('i4')], c, cv2.LINE_AA)
    m = B.a.plain('flag_nz', B.a.tex('flag_nz', im), .8); u = np.linspace(0, 1, 13); d = np.array([.94, -.34]); n = np.array([.34, .94])
    for left in (True, False):
        B.box(at(MID, left, top(MID)), at(MID, left, 75.5), .16, B.WHITE); p = at(MID, left, 0)[:2]; L = np.stack([np.c_[p + d * (.1 + 6.4 * u)[:, None] + n * (.5 * u * np.sin(7 * u))[:, None], 75.2 - v - .7 * u ** 2] for v in (3.2, 0.)], 1); F = B.rows(L); T = np.stack([np.repeat(u[:, None], 2, 1), np.repeat([[1., 0.]], 13, 0)], -1).reshape(-1, 2); B.put('flag', L.reshape(-1, 3), F, T, m); B.put('flag', L.reshape(-1, 3) + np.r_[n * .02, 0], F[:, ::-1], np.c_[T[:, 0], T[:, 1]], m)
