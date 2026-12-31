"""The pits of the original game's copy, by calculation: ORIGINAL=1 python src/pit_check.py. Each box on the pit surface; each car, 2 m wide and 4.7 m long, driven from its box to the pit line and on to where the line joins the road, with all other boxes full; nothing solid in the way; the pit surface off every lane that is raced on. Exit 1 = something is wrong."""
import re, struct, sys, pathlib
import numpy as np
from scipy.spatial import cKDTree
from hits import Hit, solid_points
sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); import check_ac
D = pathlib.Path(__file__).parents[1] / 'out2/original/spaghetti_nz'; me = check_ac.read(D / 'spaghetti_nz.kn5')[4]; F = lambda p: np.concatenate([(V[I][:, :, [0, 2, 1]] * (1, -1, 1)).astype(float) for n, V, I, *_ in me if re.match(p, n)]); PIT, REST, W = Hit(F(r'\d+PITS_')), Hit(F(r'\d+(ROAD|YARD|GRASS)_')), cKDTree(solid_points(F(r'\d+WALL_'))); bad = 0


def ai(f): b = f.read_bytes(); n = struct.unpack_from('<4i', b)[1]; return np.frombuffer(b, [('p', '<3f4'), ('d', '<f4'), ('i', '<i4')], n, 16)['p'][:, [0, 2, 1]].astype(float) * (1, -1, 1)
def say(ok, t): global bad; bad += not ok; print('ok  ' if ok else 'BAD ', t)
def car(p, f, grow=0.): u, v = np.meshgrid(np.linspace(-2.35 - grow, 2.35 + grow, 9), np.linspace(-1. - grow, 1. + grow, 5)); return p + u.reshape(-1, 1) * f + v.reshape(-1, 1) * np.array([-f[1], f[0]])
def inside(q, p, f): e = q - p; return ((np.abs(e @ f) < 2.35) & (np.abs(e @ np.array([-f[1], f[0]])) < 1.)).any()


for lay in ('grafton', 'freeroam', 'ramps'):
    dm = check_ac.read(D / f'start_{lay}.kn5')[3]; B = [(M[3, [0, 2]] * (1, -1), M[2, [0, 2]] * (1, -1) / np.hypot(*M[2, [0, 2]]), M[3, 1]) for k, M in sorted(dm.items(), key=lambda q: int(q[0].split('_')[-1]) if q[0].split('_')[-1].isdigit() else 0) if '_PIT_' in k]; L, R = ai(D / lay / 'ai/pit_lane.ai'), ai(D / lay / 'ai/fast_lane.ai'); K = cKDTree(L[:, :2]); print(lay, len(B), 'boxes')
    P = np.array([b[0] for b in B]); say(cKDTree(P).query(P, 2)[0][:, 1].min() > 8.2, f'nearest two boxes {cKDTree(P).query(P, 2)[0][:, 1].min():.1f} m apart'); say(K.query(P)[0].max() < 11, f'boxes {K.query(P)[0].min():.1f} to {K.query(P)[0].max():.1f} m from the pit line')
    X = np.frombuffer((D / lay / 'ai/pit_lane.ai').read_bytes(), '<f4', len(L) * 18, 16 + 20 * len(L) + 4).reshape(-1, 18); g = [np.hypot(*(R[:, :2] - L[i, :2]).T).min() for i in (0, -1)]; say(max(g) < 1.1, f'pit line begins and ends {g[0]:.1f} and {g[1]:.1f} m from the driving line'); say(not (X[:, 2] > 0).any() and (X[:5, 1] == 1).all(), 'no brake in the pit line, throttle at its start'); s_ = np.diff(L, axis=0); say(np.abs(s_[:, 2] / np.linalg.norm(s_, axis=1)).max() < .12 and .3 < np.linalg.norm(s_, axis=1).min() and np.abs(np.diff(s_[:, 2])).max() < .08, f'pit line without jumps: {np.linalg.norm(s_, axis=1).min():.1f} to {np.linalg.norm(s_, axis=1).max():.1f} m between points')
    if lay == 'grafton':
        on = [np.isfinite(PIT(np.c_[car(p, f), np.full(45, h)], -1., 1.)).all() for p, f, h in B]; say(all(on), f'{sum(on)} of {len(B)} boxes wholly on pit surface'); s = np.isfinite(PIT(L, -1., .6)); k = np.flatnonzero(s); say(len(k) and s[k[0]:k[-1] + 1].all(), f'pit surface along the line from {k[0]} to {k[-1]} m of {len(L)}, in one piece; its ends {np.hypot(*(R[:, :2] - L[k[0], :2]).T).min():.0f} and {np.hypot(*(R[:, :2] - L[k[-1], :2]).T).min():.0f} m from the driving line')
    for l2 in ('freeroam', 'ramps', 'grafton'):
        r = ai(D / l2 / 'ai/fast_lane.ai'); t = np.roll(r, -1, 0)[:, :2] - np.roll(r, 1, 0)[:, :2]; t /= np.hypot(*t.T)[:, None]; q = np.concatenate([np.c_[r[:, :2] + np.c_[-t[:, 1], t[:, 0]] * o, r[:, 2]] for o in np.arange(-6, 6.1, 1.)]); lay == 'grafton' and say(not np.isfinite(PIT(q, -1.5, 1.)).any(), f'no pit surface within 6 m of the {l2} driving line')
    worst = 99.; hit = []; wall = 99.; hole = 0; turn = 0.
    for j, (p, f, h) in enumerate(B):
        i = int(K.query(p)[1]); pos, d = p.copy(), f.copy(); end = len(L) - 3 if lay == 'grafton' else min(len(L) - 1, i + 40); step = 0
        while step < 700:                                   # like a driver: aims at the line 7 m ahead, turns at most on a 6.5 m radius
            step += 1; i = max(i, i + int(np.hypot(*(L[i:i + 12, :2] - pos).T).argmin())); 
            if i >= end: break
            m = 7 if lay == 'grafton' else 4; e = L[min(i + m, len(L) - 1), :2] - pos; e /= np.hypot(*e); a = np.arctan2(d[0] * e[1] - d[1] * e[0], d @ e); turn = max(turn, abs(np.degrees(a))); a = np.clip(a, -.25 / 6.5, .25 / 6.5); d = np.array([d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a)]); pos = pos + d * .25; c = car(pos, d); z = np.full(len(c), L[i, 2] - .35)
            for k, (p2, f2, _) in enumerate(B):
                if k != j and np.hypot(*(p2 - pos)) < 8: worst = min(worst, cKDTree(car(p2, f2)).query(c)[0].min()); inside(c, p2, f2) and hit.append((j, k))
            wall = min(wall, W.query(np.c_[c, z + .5])[0].min()); g = REST(np.c_[c, z], -1.3, 1.3); g2 = PIT(np.c_[c, z], -1.3, 1.3); hole += int((np.isnan(g) & np.isnan(g2)).sum())
        else: hit.append((j, 'never arrives'))
    say(not hit, f'every car gets from its box to the {"join" if lay == "grafton" else "road"} past the full boxes' + (f': NOT {sorted(set(hit), key=str)[:8]}' if hit else f', {worst:.1f} m clear of the others')); say(wall > .5, f'nearest solid thing {wall:.1f} m'); say(not hole, f'{hole} places without ground under the car')
    n = [q for q in (D / lay / 'data/surfaces.ini').read_text().split('[') if 'KEY=PITS' in q]; say(len(n) == 1 and f'IS_PITLANE={int(lay == "grafton")}' in n[0], f'PITS in surfaces.ini, IS_PITLANE={int(lay == "grafton")}'); say(f'"pitboxes": "{len(B)}"' in (D / f'ui/{lay}/ui_track.json').read_text(), 'pitboxes in the menu file')
sys.exit(int(bad > 0))
