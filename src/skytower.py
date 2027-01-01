"""The Sky Tower: heights and widths from the laser survey to half a metre, colours and parts from photos (docs/films.md). Heights are NZVD2016."""
import numpy as np
C = np.array([309.9, 1088.7]); SEG = 48
#        from (height, radius) to (height, radius), what: s bare shaft, c pale cladding, b black band, g glass, f flared windows with white bars, w white edge
RINGS = [((24, 6), (183, 6), 's'), ((183, 8.9), (197.5, 10), 'c'), ((197.5, 10.05), (207, 10.15), 'b'), ((207, 10.15), (208.7, 10.2), 'c'), ((208.7, 10.3), (214.4, 12.4), 'f'), ((214.4, 16.4), (215.1, 16.9), 'w'), ((215.1, 16.9), (216.1, 16.9), 'c'), ((216.1, 13.2), (217.6, 14.2), 'g'), ((217.6, 14.3), (221.5, 16.3), 'g'), ((221.5, 17), (222.3, 17), 'w'), ((222.3, 15.2), (225, 15.2), 'g'), ((225, 17.1), (225.9, 17.1), 'w'), ((225.9, 9.4), (229.6, 9.4), 'b'), ((229.6, 10.), (230.3, 9.8), 'w'), ((230.3, 9.6), (242, 6.9), 'c'), ((242, 8.6), (243, 8.6), 'w'), ((243, 7.1), (250.2, 8.8), 'g'), ((250.2, 10.9), (250.9, 10.9), 'w'), ((250.9, 6.9), (259.5, 4.5), 'c'), ((259.5, 4.3), (262, 4.6), 'c'), ((262, 6.3), (262.7, 6.3), 'w'), ((262.7, 2.2), (299.6, 2.1), 'm'), ((299.6, 2.9), (300.2, 2.9), 'w'), ((300.2, 1.3), (317.8, 1.3), 'm'), ((317.8, 2.5), (318.5, 2.5), 'w'), ((318.5, .95), (332.8, .85), 'm'), ((332.8, 1.8), (333.4, 1.8), 'w'), ((333.4, .5), (347, .45), 'm'), ((347, .22), (355, .1), 'm')]
GRID = dict(s=(2, 1 / 13.2), c=(12, 1 / 4.4), b=(12, 1 / 4.8), g=(6, None), f=(3, None), w=(1, .1), m=(1, .1))                    # times the picture goes round, and per metre of height (none: once)


def pictures():
    r = np.random.default_rng(4); y, x = np.mgrid[0:256, 0:256]; o = {}
    g = np.zeros((128, 512, 3), 'f4') + np.array((32, 66, 74)); Y, X = np.mgrid[0:128, 0:512]; g *= (r.uniform(.75, 1.35, 16)[X // 32] * (1.3 - .6 * Y / 128))[..., None]; g[(X % 32 < 2) | (Y < 3)] = (120, 132, 134); o['g'] = g
    f = np.zeros((128, 512, 3), 'f4') + np.array((36, 74, 80)); f *= (1.25 - .5 * Y / 128)[..., None]; f[(X % 64 < 11) | (Y < 8) | (Y > 119)] = (214, 217, 216); o['f'] = f
    c = np.zeros((256, 256, 3), 'f4') + np.array((206, 210, 212)); c *= r.uniform(.96, 1.03, (4, 4))[y // 64, x // 64][..., None]; c[(x % 64 < 1) | (y % 64 < 2)] = (160, 166, 168); o['c'] = c
    b = np.zeros((256, 256, 3), 'f4') + np.array((30, 33, 40)); b *= r.uniform(.85, 1.2, (4, 4))[y // 64, x // 64][..., None]; b[(x % 64 < 1) | (y % 64 < 2)] = (58, 62, 68); o['b'] = b
    s = np.zeros((512, 512, 3), 'f4') + np.array((172, 171, 165)); q, p = np.mgrid[0:512, 0:512]; s *= r.uniform(.95, 1.04, 4)[q // 128][..., None]; s += r.normal(0, 3, (512, 512, 1)); s *= (1 - .05 * r.random(512)[p] * (q % 128 / 128))[..., None]; s[q % 128 < 2] = (128, 127, 121); s[(p % 128 < 1)] *= .93; o['s'] = s
    return {k: v.clip(0, 255).astype('u1') for k, v in o.items()}


def build(B):
    """All parts of one material as one body: small ones would vanish first when seen from the bridge, three kilometres off."""
    one, L = B.put, {}; B.put = lambda name, V, T, U, mat, *_, **k: L.setdefault(mat, []).append((np.asarray(V, float), np.asarray(T), np.asarray(U, float)))
    try: parts(B)
    finally: B.put = one
    for mat, q in L.items(): at = np.cumsum([0] + [len(v) for v, _, _ in q]); B.put('skytower', np.vstack([v for v, _, _ in q]), np.vstack([t + o for (_, t, _), o in zip(q, at)]), np.vstack([u for _, _, u in q]), mat)
    B.lap('Sky Tower: 355 m above the sea')


def parts(B):
    P = pictures(); M = {k: B.a.plain('tower_' + k, B.a.tex('tower_' + k, P[k]), q) for k, q in dict(s=.9, c=.35, b=.25, g=.1, f=.2).items()}; M['w'] = M['m'] = H = B.colour('tower_white', (222, 225, 225), .5, 3); w = np.linspace(0, 2 * np.pi, SEG + 1); cs = np.c_[np.cos(w), np.sin(w)]; ring = lambda z, r: np.c_[C + cs * r, np.full(SEG + 1, z)]
    def put(A, mat, u=5., v=1.): F = B.rows(A); V = A.reshape(-1, 3); m = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); out = (m * (V[F].mean(1) - [*C, 0]))[:, :2].sum(); B.put('skytower', V, F if out > 0 else F[:, ::-1], np.stack([np.repeat(w[:, None] / (2 * np.pi) * u, 2, 1), np.repeat([[v, 0.]], SEG + 1, 0)], -1).reshape(-1, 2), mat)
    def flat(z, r0, r1, up): A = np.stack([ring(z, r0), ring(z, r1)], 1); F = B.rows(A); V = A.reshape(-1, 3); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 2].sum(); B.put('skytower', V, F if (n > 0) == up else F[:, ::-1], np.zeros((len(V), 2)), H)
    for i, ((a, ra), (b, rb), k) in enumerate(RINGS):
        u, v = GRID[k]; put(np.stack([ring(a, ra), ring(b, rb)], 1), M[k], u, (b - a) * v if v else 1.)
        if i and abs(ra - RINGS[i - 1][1][1]) > .02: r0 = RINGS[i - 1][1][1]; flat(a, min(ra, r0), max(ra, r0), ra < r0)          # a step out shows its underside, a step in its top
    E = lambda t: np.array([np.cos(t), np.sin(t)]); p = lambda t, r, z: np.r_[C + E(t) * r, z]
    for k in range(32):                             # the walk round the deck: a ring on spokes, a wire rail over it
        t, d = k * np.pi / 16, np.pi / 16; B.box(p(t, 16.4, 221.9), p(t, 20.1, 221.9), .3, H); B.box(p(t, 20.1, 221.9), p(t + d, 20.1, 221.9), .55, H); B.box(p(t, 20., 222), p(t, 19.6, 224.4), .07, B.STEEL); B.box(p(t, 19.6, 224.4), p(t + d, 19.6, 224.4), .07, B.STEEL)
    for k in range(8):                              # eight round legs that lean in, a collar, and their ends running out up the shaft; eight fins below the pod
        t = np.radians(22.5 + 45 * k); pipe(B, p(t, 10.3, 24), p(t, 8.1, 60), 1.35, M['s']); pipe(B, p(t, 7.6, 66), p(t, 5.3, 92), 1.05, M['s'])
        a = np.radians(45 * k); n = np.array([-np.sin(a), np.cos(a)]) * .28; Q = np.array([p(a, 5.9, 163), p(a, 8.7, 183), p(a, 5.9, 183)]); L = Q + np.r_[n, 0]; R = Q - np.r_[n, 0]; V = np.vstack([L, R, L[:2], R[:2]]); F = np.array([[0, 1, 2], [3, 5, 4], [6, 8, 7], [7, 8, 9]]); nn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); want = np.array([np.r_[n, 0], np.r_[-n, 0], p(a, 1, 0) - p(a, 0, 0), p(a, 1, 0) - p(a, 0, 0)]); F[(nn * want).sum(1) < 0] = F[(nn * want).sum(1) < 0][:, ::-1]; B.put('skytower', V, F, V[:, [0, 2]] / 8, M['s'])
    put(np.stack([ring(58, 9.9), ring(66.5, 8.9)], 1), M['s'], 2, .6); flat(58, 6, 9.9, False); put(np.stack([ring(66.5, 8.9), ring(67.5, 6)], 1), M['s'], 2, .1)
    for t in np.radians((52, 76, 104, 128)):        # the lifts' windows, up the harbour side
        for z in np.arange(93, 179, 4.4): B.box(p(t, 5.9, z), p(t, 5.9, z + 2.9), .1, B.DARK); n = np.array([-np.sin(t), np.cos(t)]) * .85; V = np.array([np.r_[C + E(t) * 6.03 + n * q, h] for q, h in ((-1, z), (1, z), (1, z + 3.), (-1, z + 3.))]); F = np.array([[0, 1, 2], [0, 2, 3]]); nn = np.cross(V[1] - V[0], V[2] - V[0]); B.put('skytower', V, F if nn[:2] @ E(t) > 0 else F[:, ::-1], [[0, .9], [.12, .9], [.12, .1], [0, .1]], M['b'])
    for z, r, l in [(z, 2.15, .8) for z in np.arange(271, 298, 2.2)] + [(z, 1.3, .8) for z in np.arange(307, 317, 2.)] + [(z, .5, .7) for z in np.arange(335, 347, 1.6)]:           # aerials up the mast
        for t in (.3, 1.87, 3.44, 5.01): B.box(p(t, r - .1, z), p(t, r + l, z), .09, B.STEEL); B.box(p(t, r + l, z - .8), p(t, r + l, z + .8), .08, B.STEEL)


def pipe(B, a, b, r, mat, n=16):
    w = np.linspace(0, 2 * np.pi, n + 1); d = (b - a) / np.linalg.norm(b - a); u = np.cross(d, (0, 1., 0)); u /= np.linalg.norm(u); v = np.cross(d, u); c = (np.cos(w)[:, None] * u + np.sin(w)[:, None] * v) * r; A = np.stack([a + c, b + c], 1); F = B.rows(A); V = A.reshape(-1, 3); out = (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) * np.repeat(c[:-1] + c[1:], 2, 0)[:len(F)]).sum(); mid = (V[F].mean(1) - (a + b) / 2); mid -= (mid @ d)[:, None] * d; out = (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) * mid).sum(); L = np.linalg.norm(b - a); B.put('skytower', V, F if out > 0 else F[:, ::-1], np.stack([np.repeat(w[:, None] / 6.3, 2, 1), np.repeat([[L / 13.2, 0.]], n + 1, 0)], -1).reshape(-1, 2), mat)
