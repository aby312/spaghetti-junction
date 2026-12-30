"""Reads the finished track back and drives every road in it on paper: python src/check.py -> ends ALL GOOD or says what is wrong and where.
For every 1 m of all roads, at five places across the lanes: is there a surface at the right height, does it step, does anything solid stand in the lane, is there headroom?"""
import json, pathlib, pickle, re, struct, sys
import numpy as np, numba as nb
from paths import DATA, OUT, ID
sys.modules.pop('paths'); D = OUT / 'ac' / ID; from roads import STEP, seal_width; [sys.modules.pop(m, None) for m in ('paths', 'roads', 'points')]
sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); sys.argv = sys.argv[:1]; import check_ac
bad = []; say = lambda ok, w: (print(('ok   ' if ok else 'BAD  ') + w, flush=True), ok or bad.append(w))


@nb.njit(cache=True)
def bins(T, x0, y0, c, nx, ny, fill, start, out):
    n = 0
    for t in range(len(T)):
        a, b = T[t, :, 0], T[t, :, 1]; i0, i1, j0, j1 = int((a.min() - x0) / c), int((a.max() - x0) / c), int((b.min() - y0) / c), int((b.max() - y0) / c)
        for j in range(max(j0, 0), min(j1, ny - 1) + 1):
            for i in range(max(i0, 0), min(i1, nx - 1) + 1):
                k = j * nx + i
                if fill: out[start[k]] = t; start[k] += 1
                else: start[k + 1] += 1
                n += 1
    return n


@nb.njit(cache=True, parallel=True)
def cast(T, x0, y0, c, nx, ny, start, idx, P, lo, hi, best):
    """best: 0 = surface nearest to P's own height; 1 = lowest thing between P.z + lo and P.z + hi."""
    out = np.full(len(P), np.nan)
    for q in nb.prange(len(P)):
        x, y, z = P[q]; i, j = int((x - x0) / c), int((y - y0) / c)
        if i < 0 or j < 0 or i >= nx or j >= ny: continue
        k = j * nx + i; e = 1e9
        for s in range(start[k], start[k + 1]):
            t = T[idx[s]]; ax, ay = t[0, 0], t[0, 1]; d = (t[1, 0] - ax) * (t[2, 1] - ay) - (t[2, 0] - ax) * (t[1, 1] - ay)
            if abs(d) < 1e-9: continue
            u = ((x - ax) * (t[2, 1] - ay) - (t[2, 0] - ax) * (y - ay)) / d; v = ((t[1, 0] - ax) * (y - ay) - (x - ax) * (t[1, 1] - ay)) / d
            if u < -1e-5 or v < -1e-5 or u + v > 1.00001: continue
            h = t[0, 2] + u * (t[1, 2] - t[0, 2]) + v * (t[2, 2] - t[0, 2]) - z
            if h < lo or h > hi: continue
            w = abs(h) if best == 0 else h
            if w < e: e = w; out[q] = h
    return out


class Hit:
    def __init__(s, T, c=4.):
        s.T, s.c = T.astype('f8'), c; s.x0, s.y0 = T[:, :, 0].min() - 1, T[:, :, 1].min() - 1; s.nx, s.ny = int((T[:, :, 0].max() - s.x0) / c) + 2, int((T[:, :, 1].max() - s.y0) / c) + 2; st = np.zeros(s.nx * s.ny + 1, np.int64); n = bins(s.T, s.x0, s.y0, c, s.nx, s.ny, False, st, np.zeros(0, np.int64)); st = np.cumsum(st); s.idx = np.zeros(n, np.int64); bins(s.T, s.x0, s.y0, c, s.nx, s.ny, True, st[:-1].copy(), s.idx); s.start = st
    def __call__(s, P, lo, hi, best=0): return cast(s.T, s.x0, s.y0, s.c, s.nx, s.ny, s.start, s.idx, P.astype('f8'), lo, hi, best)


def spots(at, what, most=12):
    at = np.asarray(at); out = []
    while len(at) and len(out) < most: k = np.hypot(*(at[:, :2] - at[0, :2]).T) < 40; out.append(f'{at[0].round(1).tolist()} x{k.sum()}'); at = at[~k]
    return f'{what}: ' + '; '.join(out)


if __name__ == '__main__':
    name, tx, ms, dm, me, left = check_ac.read(D / f'{ID}.kn5'); say(left == 0, f'{name} read to its last byte: {len(me)} meshes, {sum(len(m[2]) for m in me) / 1e6:.2f} million faces, {len(tx)} pictures, {sum(map(len, tx.values())) >> 20} MB of them'); say(all(len(m[1]) <= 65535 and m[2].max() < len(m[1]) and np.isfinite(m[1]).all() for m in me), 'corner numbers fit, no broken numbers'); say(len({m[0] for m in me}) == len(me), 'names all different')
    tri = lambda f: np.concatenate([V[I][:, :, [0, 2, 1]] * (1, -1, 1) for n, V, I, *_ in me if f(n)]); flat, wall = tri(lambda n: re.match(r'\d+(ROAD|YARD|GRASS)', n)), tri(lambda n: re.match(r'\d+WALL', n)); every = tri(lambda n: 'plants' not in n and 'lines_' not in n); up = [(lambda c: (c[np.abs(c) > .02] > 0).mean() if (np.abs(c) > .02).any() else 1.)(np.cross(V[I[:, 1], :3].astype('f8') - V[I[:, 0], :3], V[I[:, 2], :3].astype('f8') - V[I[:, 0], :3])[:, 1]) for n, V, I, *_ in me if re.match(r'\d+(ROAD|YARD|GRASS)', n)]; nn = [n for n, *_ in me if re.match(r'\d+(ROAD|YARD|GRASS)', n)]; say(min(up) > .99, f'ground faces up ({min(up):.4f} at worst, {[(nn[i], round(up[i], 2)) for i in np.argsort(up)[:4]]}, {sum(u < .99 for u in up)} of {len(up)} meshes)')
    for part in ('barrier', 'coping', 'parapet', 'median'):  # inside out until 30 Dec 2026: nearly black in the game
        c = np.concatenate([np.cross(V[I[:, 1], :3].astype('f8') - V[I[:, 0], :3], V[I[:, 2], :3].astype('f8') - V[I[:, 0], :3]) for n, V, I, *_ in me if n.endswith('_' + part)]); c /= np.maximum(np.linalg.norm(c, axis=1), 1e-12)[:, None]; flat_ = np.abs(c[:, 1]) > .9; say((c[flat_, 1] > 0).mean() > .99, f'{part}: right side out')
    rf = tri(lambda n: re.match(r'\d+ROAD_(land|deck)', n)); c = np.cross(rf[:, 1] - rf[:, 0], rf[:, 2] - rf[:, 0]); k = (np.abs(c[:, 2]) < .5 * np.maximum(np.linalg.norm(c, axis=1), 1e-9)) & (np.ptp(rf[:, :, 2], axis=1) > 1); say(not k.any(), spots(rf[k].mean(1), f'{k.sum()} road faces standing like a wall') if k.any() else 'no road face stands like a wall')
    R = pickle.load(open(DATA / 'roads2.pkl', 'rb')); N = pickle.load(open(DATA / 'net.pkl', 'rb')); P, S = [], []
    for i, r in enumerate(R):
        s = np.arange(0, len(r['c']) - 1, .5); f = lambda v: np.interp(s, np.arange(len(r['c'])), v); c, n = np.c_[f(r['c'][:, 0]), f(r['c'][:, 1])], np.c_[f(r['n'][:, 0]), f(r['n'][:, 1])]; w = f(seal_width(N, r)) / 2 - .6
        for k, o in enumerate((-1, -.5, 0, .5, 1)): P.append(np.c_[c + n * (o * w)[:, None], f(r['h']) + f(r['x']) * o * w]); S.append(np.c_[np.full(len(s), i), np.full(len(s), k), s])
    P, S = np.vstack(P), np.vstack(S); H = Hit(flat); h = H(P, -.6, .6); from scipy.spatial import cKDTree; wt = cKDTree(np.concatenate([wall.mean(1), wall[:, 0], wall[:, 1], wall[:, 2]])[:, :2]); no = np.isnan(h); hole = no & (wt.query(P[:, :2])[0] > 1.3); say(not hole.any(), spots(np.c_[P, S][hole], f'{hole.sum()} of {len(P)} places with no road and no wall there (x, y, z, road, lane, station)') if hole.any() else f'a surface under all {len(P)} places, but for {no.sum()} at lane edges where a wall stands')
    k = np.abs(h) > .12; say(k.sum() < 1, spots(np.c_[P, h][k], f'{k.sum()} places over 12 cm from the measured road') if k.any() else f'surface within {np.nanmax(np.abs(h)) * 100:.0f} cm of the measured road, typically {np.nanmedian(np.abs(h)) * 1000:.0f} mm'); z = P[:, 2] + h; same = (S[1:, 0] == S[:-1, 0]) & (S[1:, 1] == S[:-1, 1]); same[1:] &= same[:-1]; j = np.flatnonzero(same); j = j[(j > 0)]; kink = np.abs(z[j + 1] - 2 * z[j] + z[j - 1]); k = kink > .045; say(k.sum() == 0, spots(np.c_[P[j], kink[:]][k], f'{k.sum()} steps over 4.5 cm in a metre') if k.any() else f'no step over 4.5 cm; 99.9 % under {np.nanpercentile(kink, 99.9) * 1000:.0f} mm')
    mid = np.isin(S[:, 1], (1, 2, 3)); top = Hit(every)(np.c_[P[:, :2], P[:, 2]], .35, 3.6, 1); blk = mid & (np.isfinite(top) | hole | (np.abs(np.nan_to_num(H(P, -.6, .6))) > .25)); say(not blk.any(), spots(np.c_[P, S][blk], f'{blk.sum()} places BLOCKED away from the lane edges', 40) if blk.any() else 'nothing blocks a road away from its lane edges'); k = np.isfinite(top); say(not k.any(), spots(np.c_[P, top][k], f'{k.sum()} places with something 0.35 to 3.6 m over the lanes') if k.any() else 'headroom of 3.6 m everywhere')
    q = np.concatenate([wall @ np.array([1, 0, 0]) if 0 else wall.mean(1), (wall[:, 0] + wall[:, 1]) / 2, (wall[:, 1] + wall[:, 2]) / 2, (wall[:, 0] + wall[:, 2]) / 2, wall[:, 0], wall[:, 1], wall[:, 2]]); d, i = cKDTree(P[:, :2]).query(q[:, :2], 8, distance_upper_bound=.35); i = np.where(np.isfinite(d), i, 0); k = (np.isfinite(d) & (q[:, 2, None] - P[i][:, :, 2] > .1) & (q[:, 2, None] - P[i][:, :, 2] < 2.2)).any(1); say(not k.any(), spots(q[k], f'{k.sum()} bits of wall more than 25 cm inside a lane') if k.any() else 'no wall in any lane')
    for lay in ('freeroam', 'grafton'):
     dm = check_ac.read(D / f'start_{lay}.kn5')[3]; b = (D / lay / 'ai/fast_lane.ai').read_bytes(); n = struct.unpack_from('<4i', b)[1]; L = np.frombuffer(b, [('p', '<3f4'), ('d', '<f4'), ('i', '<i4')], n, 16)['p'][:, [0, 2, 1]] * (1, -1, 1); h = H(L, -1., 1.); say(not np.isnan(h).any() and np.nanmin(-h) > .25 and np.nanmax(-h) < .45, f'{lay}: computer drivers\' line {n} points, {np.isnan(h).sum()} off the ground, {np.nanmin(-h) * 100:.0f} to {np.nanmax(-h) * 100:.0f} cm over it'); A = np.array([v[3, :3] for k, v in dm.items() if re.match('AC_(START|PIT|HOTLAP)', k)])[:, [0, 2, 1]] * (1, -1, 1); h = H(A, -1.5, 1.5); say(len(A) == 49 and not np.isnan(h).any() and (-h > .1).all() and (-h < .7).all(), f'{lay}: {len(A)} start places, {np.nanmin(-h):.2f} to {np.nanmax(-h):.2f} m over the ground')
    for lay, f in (('freeroam', 'tour'), ('grafton', 'grafton')):   # a car nearer to the pit lane's line than to the driving line counts as in the pits
        t = np.load(DATA / f'{f}.npz'); p, z, w = t['p'], t['z'], t['half']; d = np.roll(p, -1, 0) - np.roll(p, 1, 0); d /= np.hypot(*d.T)[:, None]; m = np.c_[-d[:, 1], d[:, 0]]; o = np.linspace(-1, 1, 9); q = (p[:, None] + m[:, None] * (o * (w[:, None] + .5))[..., None]); q = np.c_[q.reshape(-1, 2), np.repeat(z, 9)]; b = (D / lay / 'ai/pit_lane.ai').read_bytes(); n = struct.unpack_from('<4i', b)[1]; L = np.frombuffer(b, [('p', '<3f4'), ('d', '<f4'), ('i', '<i4')], n, 16)['p'][:, [0, 2, 1]] * (1, -1, 1); e, i = cKDTree(L).query(q); k = e < cKDTree(np.c_[p, z]).query(q)[0]; inner = k & (i > 14) & (i < n - 14); print(f'     {lay}: pit lane {n} m, {k.sum()} race places nearer to it, all at its ends: {not inner.any()}; away from its ends never closer than {e[(i > 14) & (i < n - 14)].min() if ((i > 14) & (i < n - 14)).any() else 99:.1f} m'); say(not inner.any(), f'{lay}: pit lane clear of the race lanes'); dm = check_ac.read(D / f'start_{lay}.kn5')[3]; M = np.array([v for kk, v in dm.items() if '_PIT_' in kk]); B = M[:, 3, [0, 2]] * (1, -1); fw = M[:, 2, [0, 2]] * (1, -1); T_ = np.gradient(L[:, :2], axis=0); T_ /= np.hypot(*T_.T)[:, None]; dd, jj = cKDTree(L[:, :2]).query(B, 5); an = np.degrees(np.arccos(np.clip((T_[jj] * fw[:, None]).sum(2), -1, 1))).max(1); gap = cKDTree(B).query(B, 2)[0][:, 1].min(); say(an.max() < 35 and gap > 2.3, f'{lay}: {len(B)} pit boxes, at most {an.max():.0f} degrees off the lane, {gap:.1f} m apart'); h = H(L, -.6, .6); say(not np.isnan(h).any() and np.abs(h + .35).max() < .15, f'{lay}: pit lane on the ground, {np.nanmin(-h) * 100:.0f} to {np.nanmax(-h) * 100:.0f} cm over it, steepest {np.abs(np.diff(L[:, 2])).max() * 100:.0f} %')
    print('ALL GOOD' if not bad else f'{len(bad)} THINGS WRONG')
