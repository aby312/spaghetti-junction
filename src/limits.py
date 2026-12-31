"""The drivers' own side limits put into the finished EVO track: python src/limits.py <track folder> [freeroam|ramps]
The converter measures the road again and widens the limits in places (from 2 to 9 m at the first split, where the wall has just ended), and keeps a second pair "with curbs" that ignores mine. The game spreads cars out to the limits, so they have to be right. Not for Grafton; safe to run twice."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); from kspkg import message
LAY = sys.argv[2] if len(sys.argv) > 2 else 'freeroam'; q = np.load('C:/Data/spaghetti-nz-2/' + dict(freeroam='tour').get(LAY, LAY) + '.npz'); p, z, x, L, R = (q[k] for k in ('line', 'z', 'x', 'L', 'R')); n = len(p); t = np.roll(p, -1, 0) - np.roll(p, 1, 0); t /= np.hypot(*t.T)[:, None]; N = np.c_[-t[:, 1], t[:, 0]]; T = cKDTree(p)


def load(f, kind): m = message(kind)(); m.ParseFromString(f.read_bytes()); return m


def at(P):
    """Sides at points on the line, between its stations."""
    i = T.query(P)[1]; u = ((P - p[i]) * t[i]).sum(1) / np.hypot(*(np.roll(p, -1, 0) - p).T)[i]; j = (i + np.where(u > 0, 1, -1)) % n; f = np.clip(np.abs(u), 0, 1); return L[i] * (1 - f) + L[j] * f, R[i] * (1 - f) + R[j] * f


def write(d):
    f = d / f'layouts/layout_{LAY}.ideal_line.aisplinedata'; m = load(f, 'AISplineData'); P = np.array([[v.point.x, -v.point.z] for v in m.spline_data.points]); far = T.query(P)[0].max(); assert far < 1.5, f'another line: {far:.1f} m off'; a, b = at(P); old = np.array([[v.sides_0, v.sides_1] for v in m.payloads])
    for v, l, r in zip(m.payloads, a, b):
        v.sides_0 = v.sides_with_curbs_0 = v.effective_track_limits_0 = float(l); v.sides_1 = v.sides_with_curbs_1 = v.effective_track_limits_1 = float(r)
    f.write_bytes(m.SerializeToString()); print(f'{LAY}: limits written at {len(P)} points; the converter had {(np.abs(old - np.c_[a, b]).max(1) > .5).sum()} more than 50 cm off')
    f = d / f'containers/layout_{LAY}.scene'; m = load(f, 'SceneData'); done = 0
    for c in m.scene_actors:
        sd = 1 if 'track_limits_left' in c.tags else -1 if 'track_limits_right' in c.tags else 0
        if not sd: continue
        V = c.actor.spline.data.nodes; k = np.arange(len(V)) * n / len(V); i = k.astype(int); w = (k - i)[:, None]; o = (L if sd > 0 else R) * sd; E = np.c_[p + N * o[:, None], z + x * o + .1]; E = E[i] * (1 - w) + E[(i + 1) % n] * w; first = np.hypot(V[0].transform.position.x - E[0, 0], -V[0].transform.position.z - E[0, 1]); assert first < 25, f'the limits do not start with the line: {first:.0f} m'
        for v, e in zip(V, E): g = v.transform.position; g.x, g.y, g.z = float(e[0]), float(e[2]), float(-e[1])
        done += 1
    assert done == 2, 'no limit lines'; f.write_bytes(m.SerializeToString())


if __name__ == '__main__': write(Path(sys.argv[1]))
