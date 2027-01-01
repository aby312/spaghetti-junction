"""The exact edge of the seal: closed lines round all road that lies on the ground, with the height of the road on one side and of the land on the other.
A 1 m lattice cannot hold a retaining wall or a clean barrier foot; these lines are cut into the ground's triangles instead (build.py, land())."""
import cv2, numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d as G1, map_coordinates
from scipy.spatial import cKDTree
from world import *
OUT_BY, FINE = .55, .25                                          # metres past the seal; metres per pixel of the inside map
WALL, STEEP = 1.3, 1.15                                          # a wall is at least this high, over ground that rises this much in a metre


def mask(lev, grow, r_=.5):
    m = np.zeros((int(NY / r_), int(NX / r_)), 'u1'); st = 1500
    for y in range(0, m.shape[0], st):
        for x in range(0, m.shape[1], st): h, w = min(st, m.shape[0] - y), min(st, m.shape[1] - x); m[m.shape[0] - y - h:m.shape[0] - y, x:x + w] = ribbons(X0 + x * r_, Y0 + (y + h) * r_, (h, w), r_, lev, grow=grow) > .5
    return m


def lines(m, r_=.5, least=24, step=1.6, soft_=4.):
    """Outlines of a mask as smooth closed lines in metres, road on the left."""
    out = []
    for q in cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        if len(q) < least: continue
        p = np.c_[X0 + (q[:, 0, 0] + .5) * r_, Y0 + (m.shape[0] - q[:, 0, 1] - .5) * r_]; p = G1(p, soft_, axis=0, mode='wrap'); L = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T))]; n = max(int(L[-1] / step), 8); w = np.linspace(0, L[-1], n, endpoint=False); p = np.vstack([p, p[:1]]); p = np.c_[np.interp(w, L, p[:, 0]), np.interp(w, L, p[:, 1])]; a = .5 * (p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum(); out.append((p, a))
    return out


def side(p): t = np.roll(p, -1, 0) - np.roll(p, 1, 0); t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]; return np.c_[-t[:, 1], t[:, 0]]


def close(ok, gap, least):
    """On a closed line: gaps of up to `gap` stations filled, then runs shorter than `least` dropped."""
    n = len(ok)
    if ok.all() or not ok.any(): return ok
    def fill(v, k):
        s = int(np.flatnonzero(v)[0]); q = np.roll(v, -s); e = np.flatnonzero(np.diff(np.r_[1, q.astype(int), 1])); q = q.copy()
        for a, b in zip(e[::2], e[1::2]):
            if b - a <= k: q[a:b] = True
        return np.roll(q, s)
    ok = fill(ok, gap); return ok if ok.all() else ~fill(~ok, least - 1)


def inside_map(rings):
    m = np.zeros((int((NY - 1) / FINE) + 1, int((NX - 1) / FINE) + 1), 'u1'); s = 16; cv2.fillPoly(m, [np.round((p - (X0, Y0)) / FINE * s).astype('i4') for p in rings], 1, 8, 4); return m > 0


def look(m, p): i = np.round((p - (X0, Y0)) / FINE).astype(int); return m[i[:, 1].clip(0, m.shape[0] - 1), i[:, 0].clip(0, m.shape[1] - 1)]


def slit(m, r_=.5):
    """Where two carriageways lie side by side at different heights: a gap a metre wide between them, for the wall that stands there."""
    q = np.zeros(m.shape, 'u1'); lo = np.minimum(G, 1e9); a = (np.abs(np.diff(G, axis=1)) > .38) & ROAD[:, 1:] & ROAD[:, :-1]; b = (np.abs(np.diff(G, axis=0)) > .38) & ROAD[1:] & ROAD[:-1]
    for g, dx, dy in ((a, .5, 0.), (b, 0., .5)):
        y, x = np.nonzero(g); c = np.c_[x + X0 + dx, y + Y0 + dy].astype(float); z1 = G[y, x].astype(float); z2 = G[y + (dy > 0), x + (dx > 0)].astype(float); dq, jq = TREE.query(c, 14); eq = c[:, None] - SC[jq]; hq = SH[jq] + SG[jq] * (eq * ST[jq]).sum(2) + SX[jq] * (eq * SN[jq]).sum(2); j1, j2 = (jq[np.arange(len(c)), (np.abs(hq - zq[:, None]) * 6 + dq * .1).argmin(1)] for zq in (z1, z2)); k = (np.abs(z1 - z2) > 1.2) | ((ST[j1] * ST[j2]).sum(1) < -.3) | ~within(c, z1, -.25, lanes=True, flat=.3) & ~within(c, z2, -.25, lanes=True, flat=.3); y, x = y[k], x[k]                 # not through a lane: there two roads run into one another
        for ox in (-.25, .25):
            for oy in (-.25, .25): i, j = np.round(m.shape[0] - (y + dy + oy) / r_ - .5).astype(int), np.round((x + dx + ox) / r_ - .5).astype(int); k = (i >= 0) & (j >= 0) & (i < m.shape[0]) & (j < m.shape[1]); q[i[k], j[k]] = 1
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(q, np.ones((3, 3), 'u1'))); long = np.maximum(st[:, 2], st[:, 3]) > 16; long[0] = False; return (cv2.erode(cv2.dilate(q, np.ones((3, 3), 'u1')), np.ones((2, 2), 'u1')) > 0) & long[lab]


def make():
    """Every line: p, n (towards the road), zr (road side), zo (land side), wall (a wall stands here), cut (the line runs across a road that goes on as a deck or under cover)."""
    m = mask((0,), OUT_BY); gap = slit(m); m[gap] = 0; gap = cv2.dilate(gap.astype('u1'), np.ones((7, 7), 'u1')) > 0; L = [(p, a) for p, a in lines(m) if abs(a) > 25 or len(p) > 60]; ins = inside_map([p for p, _ in L]); raw = lambda q: map_coordinates(G0, [q[:, 1] - Y0, q[:, 0] - X0], order=1, mode='nearest'); O = []
    for p, a in L:
        n = side(p); flip = look(ins, p + n * .8).mean() < look(ins, p - n * .8).mean()
        if flip: p = p[::-1]; n = side(p)
        # smoothing rounds the corners where a road begins at a tunnel mouth or a deck: there the line goes back out to the road's own edge
        g_ = np.median([ground(p + n * o) for o in (1.8, 2.5, 3.2)], 0); d, j = TREE.query(p, 16, distance_upper_bound=15.); ok = np.isfinite(d); j = np.where(ok, j, 0); e = p[:, None] - SC[j]; v = (e * SN[j]).sum(2); ok &= (SL[j] == 0) & (np.abs(SH[j] - g_[:, None]) < 1.2) & (np.abs((e * ST[j]).sum(2)) < STEP * .8) & (np.abs(v) > SW[j] * .22) & (np.abs(v) < SW[j] / 2 + .3); b = np.where(ok, np.abs(v), 99.).argmin(1); a_ = np.arange(len(p)); jj = j[a_, b]; sg = np.sign(v[a_, b]); along = ST[jj] * (e * ST[j]).sum(2)[a_, b][:, None]; ends = np.array([(SL[max(q - 6, 0):q + 7][SR[max(q - 6, 0):q + 7] == SR[q]] != 0).any() for q in jj]); todo = ok.any(1) & ends
        for far in (SW[jj] / 2 + OUT_BY, SW[jj] / 2, SLW[jj] / 2 + .6):      # as far out as another road leaves room
            to = SC[jj] + SN[jj] * (sg * far)[:, None] + along; go = todo & (far > np.abs(v[a_, b])) & ~within(to, g_, .2, skip=SR[jj], flat=14.); p = np.where(go[:, None], to, p); todo &= ~go
        n = side(p)
        zr = np.median([ground(p + n * o) for o in (1.8, 2.5, 3.2)], 0); d, j = TREE.query(p, 12, distance_upper_bound=15.); ok = np.isfinite(d); j = np.where(ok, j, 0); e = p[:, None] - SC[j]; u, v = (e * ST[j]).sum(2), (e * SN[j]).sum(2); h = SH[j] + SG[j] * u + SX[j] * v; off = np.where(ok & (SL[j] == 0) & (np.abs(h - zr[:, None]) < 1.2), np.abs(v) - SW[j] / 2, 99.); b = off.argmin(1); near = j[np.arange(len(p)), b]; off = off.min(1); own = h[np.arange(len(p)), b]; q = p + n * 1.3; e2 = q - SC[near]; own2 = SH[near] + SG[near] * (e2 * ST[near]).sum(1) + SX[near] * (e2 * SN[near]).sum(1); zi = ground(q) + own - own2; zr = np.where(off < 4, np.where(np.abs(zi - own) < .35, zi, own), zr)
        gp, gi = ground(p), ground(p + n * .5); own = (np.abs(zr - gp) > .25) & (np.abs(gi - gp) < .12); zr = np.where(own, gp, zr)          # level ground round a point: its own height, not that of the road 3 m on
        cut = within(p - n * 1.6, zr, 0., flat=.32) | (within(p, zr, .1, flat=.32)) | (within(p, zr, .1, flat=1.2, only=SL != 0)); cut |= UNDER[tuple(np.round(p[:, ::-1] - (Y0, X0)).astype(int).clip(0, (NY - 1, NX - 1)).T)]
        nb = np.stack([np.roll(zr, q) for q in range(-4, 5)]); md = np.median(nb, 0); odd = (np.abs(zr - md) > .7) & (np.abs(np.roll(md, 3) - np.roll(md, -3)) < 1.5); zr = np.where(odd, md, zr)         # a point that took the height of the road next door
        split = gap[np.round(m.shape[0] - (p[:, 1] - Y0) / .5 - .5).astype(int).clip(0, m.shape[0] - 1), np.round((p[:, 0] - X0) / .5 - .5).astype(int).clip(0, m.shape[1] - 1)]; cut &= ~(split & (np.abs((n * ST[near]).sum(1)) < .55))
        s = np.arange(-.5, 5.1, .5); Z = np.stack([raw(p - n * o) for o in s], 1); r1 = Z[:, 2:] - Z[:, :-2]; up = r1.max(1); dn = r1.min(1); sg = np.where(up > -dn, 1, -1); k = np.where(sg > 0, r1.argmax(1), r1.argmin(1)); steep = np.abs(r1) > .8; end = np.array([next((i for i in range(k[q], steep.shape[1]) if not steep[q, i]), steep.shape[1] - 1) for q in range(len(p))]) + 1; end = np.minimum(end, len(s) - 1); zt = Z[np.arange(len(p)), end]; w = (np.maximum(up, -dn) > STEEP) & (np.abs(zt - zr) > WALL) & ~cut
        w = close(w, 7, 11) & ~cut; w = close(w, 0, 6); f = np.where(w, 1., np.nan); reach = np.where(w, s[end], 0.)
        if w.any():                                         # the top of the wall in one soft line; where it was filled in, between its neighbours
            good = w & (np.abs(zt - zr) > .8); i = np.arange(len(p)); g = np.flatnonzero(good); x = np.r_[g - len(p), g, g + len(p)]; top_ = np.interp(i, x, np.tile(zt[g], 3)); far = np.interp(i, x, np.tile(reach[g], 3)); med = np.stack([np.roll(top_, q) for q in range(-3, 4)]); top_ = G1(np.median(med, 0), 2., mode='wrap'); far = np.stack([np.roll(far, q) for q in range(-3, 4)]).max(0); a_ = w.astype(float); a_ = np.minimum(a_, np.stack([np.roll(a_, q) for q in range(-1, 2)]).min(0) * .5 + .5) if not w.all() else a_; zo = np.where(w, zr + (top_ - zr) * a_, zr); reach = np.where(w, far, 0.)
        else: zo = zr.copy()
        O.append(dict(p=p, n=n, zr=zr, zo=zo, wall=w, cut=cut, reach=reach, near=near, off=off, area=abs(a)))
    # two edges facing one another over a narrow gap: one wall, on the low side, up to the height of the high road
    P = np.vstack([o['p'] for o in O]); NN = np.vstack([o['n'] for o in O]); ZR = np.concatenate([o['zr'] for o in O]); t = cKDTree(P); b = 0
    for o in O:
        d, j = t.query(o['p'] - o['n'] * 1.5, 12, distance_upper_bound=3.2); ok = np.isfinite(d); j = np.where(ok, j, 0); e = P[j] - o['p'][:, None]; ok &= ((e * -o['n'][:, None]).sum(2) > .1) & ((NN[j] * o['n'][:, None]).sum(2) < -.5); dd = np.where(ok, np.hypot(e[..., 0], e[..., 1]), 99.); k = dd.argmin(1); has = ok.any(1); z2 = ZR[j[np.arange(len(k)), k]]; dz = np.where(has, z2 - o['zr'], 0.)
        up = close(has & (dz > .35), 3, 3) & ~o['cut']; dn = has & (dz < .1); o['wall'] = (o['wall'] & ~dn & ~has) | up; o['reach'] = np.where(has, 0., o['reach']); o['zo'] = np.where(up, np.where(has & (dz > 0), z2, o['zr'] + .35), np.where(has, o['zr'], o['zo']))
    # that wall stands in the middle of the gap, not on the low road's edge: the line, rounded off, ran up to 50 cm inside the lane
    Q = np.vstack([o['p'] for o in O]); move = 0.
    for o in O:
        o['between'] = np.zeros(len(o['p']), bool)
        if not o['wall'].any(): continue
        e = Q[t.query(o['p'] - o['n'] * 1.5, 12, distance_upper_bound=3.2)[1].clip(0, len(Q) - 1)] - o['p'][:, None]; nn = NN[t.query(o['p'] - o['n'] * 1.5, 12, distance_upper_bound=3.2)[1].clip(0, len(Q) - 1)]; a = (e * -o['n'][:, None]).sum(2); a = np.where((a > .1) & ((nn * o['n'][:, None]).sum(2) < -.5) & (np.hypot(e[..., 0], e[..., 1]) < 3.4), a, 99.).min(1); k = o['wall'] & (a < 3.4); o['between'] = close(k, 4, 4); m = np.where(k, (a / 2 - .15).clip(0, 1.3), 0.); w = G1(k.astype(float), 2., mode='wrap'); m = np.where(w > .05, G1(m, 2., mode='wrap'), 0.); o['p'] = o['p'] - o['n'] * m[:, None]; move = max(move, float(m.max()))
    print(f'   walls between carriageways moved to the middle of their gap, by up to {move:.2f} m'); return O, inside_map([o['p'] for o in O])


def land_height(O, ins):
    """The lattice outside the lines: from the line's own height on the land side into the measured ground."""
    yy, xx = np.mgrid[0:NY, 0:NX]; q = np.c_[xx.ravel() + X0, yy.ravel() + Y0].astype(float); road = look(ins, q); P = np.vstack([o['p'] for o in O]); zo, re, cut = (np.concatenate([o[k] for o in O]) for k in ('zo', 'reach', 'cut')); d, j = cKDTree(P).query(q, distance_upper_bound=9.); ok = np.isfinite(d); j = np.where(ok, j, 0); H = G.ravel().astype(float).copy(); out = ~road; g = G0.ravel()
    ease = 1.5 + np.clip(np.abs(zo[j] - g) * 1.2, 0, 3.5); f = np.clip((d - re[j] - .3) / ease, 0, 1); f = f * f * (3 - 2 * f); H[out] = np.where(ok & ~cut[j], zo[j] * (1 - f) + g * f, np.where(ok, G.ravel(), g))[out]; return H.reshape(NY, NX), road.reshape(NY, NX), np.where(ok, d, 9.).reshape(NY, NX)


if __name__ == '__main__':
    O, ins = make(); L = lambda k: sum(o[k].sum() for o in O) * 1.6 / 1e3; print(len(O), 'lines,', round(sum(len(o['p']) for o in O) * 1.6 / 1e3, 1), 'km; walls', round(L('wall'), 2), 'km, highest', round(max(float(np.abs(o['zo'] - o['zr']).max()) for o in O), 1), 'm; across roads', round(L('cut'), 2), 'km; road side of the lines right:', round(float(np.mean([look(ins, o['p'] + o['n'] * .8).mean() for o in O])), 3))
