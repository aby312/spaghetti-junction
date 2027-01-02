"""What two drives of 2 January 2027 showed beside the lanes: white chevrons in the points between roads that part or join, yellow and black boards where a barrier begins there, clear noise walls at St Marys Bay. Places by rule from src/edges_check.py."""
import cv2, numpy as np
NOISE = (-700., 1580.), (-1390., 2119.)            # the noise wall, on the left going north


def nose_board():
    im = np.zeros((128, 128, 3), 'u1'); im[:] = (240, 190, 24)
    for y in (-44, 4, 52, 100): cv2.fillPoly(im, [np.array([[0, y + 62], [64, y], [128, y + 62], [128, y + 86], [64, y + 24], [0, y + 86]])], (22, 22, 22))
    return im


def pane():
    """Posts, rails and faint streaks with air between: the leaf shader shows a pixel or leaves it out."""
    im = np.zeros((256, 256, 4), 'u1'); im[..., :3] = (126, 138, 136); im[:, :12, 3] = im[:, -6:, 3] = 255; im[:9, :, 3] = im[-12:, :, 3] = im[124:129, :, 3] = 255; im[:, ::16, 3] = 255; im[:, 1::16, 3] = 255; return im


def build(B):
    import edges_check as C
    R = B.R; A = C.classify(B.solid_('\\d+WALL_(?!bank|pole|box)')); row = {(q[0], q[1], q[2]): (q[3], q[4]) for q in A}; J = [q for q in A if q[3] == 'joins' and q[7] and q[2] == 1 and 1.4 < q[4] < 7.5]; V, T, b, n, nb = [], [], 0, 0, 0
    M = B.a.plain('nose', B.a.tex('nose', nose_board()), .6)
    for _, i, sd, s0, s1, _, _ in C.runs_of(J, 'joins'):
        r = R[i]; k = np.arange(s0 // 2, s1 // 2 + 1)
        if len(k) < 6: continue
        g = np.array([row[i, 2 * q, 1][1] for q in k]); g = B.G1(g, 2., mode='nearest'); lw = B.seal(r)[k] / 2; part = g[-3:].mean() > g[:3].mean(); long_ = len(k) > 150
        at = lambda u, o: (lambda p, z: np.c_[p, np.where(np.abs(B.top(p, z) - z) < .4, B.top(p, z), z) + .014])(np.c_[np.interp(u, k * 2, r['c'][k, 0] + r['n'][k, 0] * lw), np.interp(u, k * 2, r['c'][k, 1] + r['n'][k, 1] * lw)] + np.c_[np.interp(u, k * 2, r['n'][k, 0]), np.interp(u, k * 2, r['n'][k, 1])] * o[:, None], np.interp(u, k * 2, r['h'][k] + r['x'][k] * lw) + np.interp(u, k * 2, r['x'][k]) * o)
        for s in np.arange(k[0] * 2 + 6., k[-1] * 2 - 5., 24. if long_ else 12.):
            w = float(np.interp(s, k * 2, g)) - .15
            if w < 1.3: continue
            for half in (0, 1):                    # the point of the V towards the traffic where roads part, away from it where they join
                f = np.linspace(0, 1, 5); o = .1 + w / 2 * (f if half == 0 else 2 - f); u = s + (1 - f if part else f - 1) * min(w, 3.5) * .9 * 1.; L = np.stack([at(u, o), at(u + .55, o)], 1); P = L.reshape(-1, 3); F = B.rows(L); c = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])[:, 2].sum(); V.append(P); T.append((F if c > 0 else F[:, ::-1]) + b); b += len(P)
            n += 1
        nxt = [row.get((i, 2 * q, 1), ('', 9.)) for q in range(k[-1] + 1, k[-1] + 7)]
        if part and sum(q[0] == 'solid' for q in nxt) >= 4:      # a barrier begins where the roads have parted
            u, o = np.array([k[-1] * 2. - .5]), np.array([g[-1] / 2]); p = at(u, o)[0]; t = r['t'][k[-1]]; side = r['n'][k[-1]]; Q = np.array([[*(p[:2] + side * x), p[2] + y] for x, y in ((.5, .12), (-.5, .12), (-.5, 1.12), (.5, 1.12))]); uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float); F = np.array([[0, 1, 2], [0, 2, 3]]); c = np.cross(Q[1] - Q[0], Q[2] - Q[0])[:2] @ t; F = F if c < 0 else F[:, ::-1]; B.put('noseboard', Q, F, uv, M); B.put('noseback', Q + np.r_[t * .03, 0], F[:, ::-1], uv, B.STEEL); nb += 1
    V, T = np.vstack(V), np.vstack(T); c = np.floor(V[T].mean(1)[:, :2] / 200).astype(int)
    for q_, q in enumerate(np.unique(c, axis=0)): e, inv = np.unique(T[(c == q).all(1)], return_inverse=True); B.put(f'chevrons_{q_}', V[e], inv.reshape(-1, 3), np.full((len(e), 2), .5), B.WHITE, up=True, shadow=False)
    G = B.a.leaf('noisewall', B.a.tex('noisewall', pane())); tot = 0.; near = lambda c: min(((np.hypot(*(r['c'] - c).T).min(), i) for i, r in enumerate(R) if B.N[r['own'][int(np.hypot(*(r['c'] - c).T).argmin())]]['kind'] == 'motorway' and r['t'][int(np.hypot(*(r['c'] - c).T).argmin())] @ (-.8, .6) > .3))[1]
    i = near(np.array(NOISE[0])); r = R[i]; k0, k1 = (int(np.where(r['t'] @ (-.8, .6) > .3, np.hypot(*(r['c'] - np.array(c)).T), 1e9).argmin()) for c in NOISE); k = np.arange(min(k0, k1), max(k0, k1)); q = [row[i, 2 * v, 1] for v in k]; ok = np.array([v[0] == 'solid' for v in q])
    for e in B.runs(ok, 10):
        j = k[e]; o = B.seal(r)[j] / 2 + B.G1(np.array([q[v][1] for v in e]), 3., mode='nearest') + .28; p = r['c'][j] + r['n'][j] * o[:, None]; z = r['h'][j] + r['x'][j] * o; A_ = np.stack([np.c_[p, z + .8], np.c_[p, z + 3.1]], 1); F = B.rows(A_); d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))] / 2.5; B.put('noisewall', A_.reshape(-1, 3), np.vstack([F, F[:, ::-1]]), np.stack([np.repeat(d[:, None], 2, 1), np.tile([1., 0.], (len(p), 1))], -1).reshape(-1, 2), G); tot += d[-1] * 2.5
    B.lap(f'{n} chevrons, {nb} boards where barriers begin, {tot:.0f} m of clear noise wall')
