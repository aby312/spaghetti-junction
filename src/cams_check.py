"""Do the trackside cameras hand over? For every set of every camera file: how far each camera starts before the last one ends, in driving direction: python src/cams_check.py [track folder ...]
Stock tracks: 0.3 to 2.3 m, 0.83 m in the middle. 0 = the picture freezes on F3's second and third press. Reads only."""
import pathlib, sys
import numpy as np
from cams_awake import SETS, load, middle


def check(d):
    bad = 0; at = lambda g: np.array([g.pos.x, g.pos.y, g.pos.z])
    for p in sorted(q for q in (d / 'containers').glob('*.scene') if q.stem.split('_')[0] in ('tv1', 'tv2', 'vr')):
        m = load(p); L = middle(d, p.stem.split('_', 1)[1].removeprefix('cameras_')); assert L, f'no middle line for {p.name}'; L = L[0]; T = np.gradient(L, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
        for s in ('TV_set1', *(x[0] for x in SETS)):
            C = [a.actor.camera.tvProperties for a in m.scene_actors if s in a.tags and a.actor.HasField('camera')]
            if not C: continue
            B, E = (np.array([at(getattr(c, k)) for c in C]) for k in ('startSegment', 'endSegment')); o = []; free = 0
            for i, e in enumerate(E):
                g = np.linalg.norm(B - e, axis=1); g[i] = 1e9; j = g.argmin()
                if g[j] > 20: free += 1; continue
                o.append(-float(T[np.linalg.norm(L - e, axis=1).argmin()] @ (B[j] - e)))
            o = np.array(o); n = int((o < .3).sum()); bad += n; print(f'{d.name}/{p.name} {s}: {len(C)} cameras, overlap {o.min():.2f} to {o.max():.2f} m, {n} too small, {free} with no camera after it')
    return bad


if __name__ == '__main__': sys.exit(sum([check(pathlib.Path(a)) for a in sys.argv[1:]]) > 0)
