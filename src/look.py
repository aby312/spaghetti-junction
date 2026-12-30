"""The finished file from the driver's seat, without the game, on the processor: python src/look.py out.jpg road,station[,back][,up] ... or x,y,z/x,y,z
Shapes, pictures, sun and shadow only; the game's own light is not here."""
import io, os, pickle, sys
import cv2, numpy as np
from PIL import Image
from paths import DATA, OUT, ID
for m in ('paths',): sys.modules.pop(m)
sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); A = sys.argv[1:]; sys.argv = sys.argv[:1]
import check_ac
from see import picture
TEXC = {}


def scene(f, eye, reach):
    _, tx, ms, dm, me, _ = f; e = np.array([eye[0], eye[2], -eye[1]]); M = []
    for n, V, I, mat, near, far, show in me:
        lo, hi = V[:, :3].min(0), V[:, :3].max(0); d = np.linalg.norm(np.maximum(np.maximum(lo - e, e - hi), 0))
        if not show or d > (reach if hi[1] - lo[1] < 25 else reach * 4) or (far and np.linalg.norm((lo + hi) / 2 - e) > far): continue
        t = dict((a, b) for a, _, b in ms[mat]['tex'])['txDiffuse']
        if t not in TEXC:
            im = np.asarray(Image.open(io.BytesIO(tx[t])).convert('RGBA')); im = im if ms[mat]['mode'][1] else im[..., :3]; TEXC[t] = im
        P, N = V[:, :3], V[:, 3:6]; M.append((np.c_[P[:, 0], -P[:, 2], P[:, 1]], V[:, 6:8], np.c_[N[:, 0], -N[:, 2], N[:, 1]], I, TEXC[t]))
    return M


if __name__ == '__main__':
    F = check_ac.read(OUT / 'ac' / ID / f'{ID}.kn5'); R = pickle.load(open(DATA / 'roads2.pkl', 'rb')); im = []
    for s in A[1:]:
        if '/' in s: q = [[float(v) for v in p.split(',')] for p in s.split('/')]; eye, aim = q[:2]
        else:
            q = s.split(','); r = R[int(q[0])]; k = int(q[1]); b = -1 if 'back' in q else 1; up = 14. if 'up' in q else 1.35; c = r['c'][k] + r['n'][k] * 1.7; eye = [*c, r['h'][k] + up]; t = r['t'][k] * b; j = int(np.clip(k + 12 * b, 0, len(r['c']) - 1)); aim = [*(c + t * 24), r['h'][j] + (1.6 if up < 5 else 6.)]
        M = scene(F, eye, float(os.environ.get('REACH', 700))); p = picture(M, eye, aim, 1000, 560, 66., sun=(.35, .55, .75), shadows=3000).copy(); cv2.putText(p, s, (8, 20), 0, .55, (255, 255, 255), 1, cv2.LINE_AA); im.append(p)
    if len(im) % 2 and len(im) > 1: im.append(im[0] * 0)
    cv2.imwrite(str(OUT / A[0]), (np.vstack([np.hstack(im[i:i + 2]) for i in range(0, len(im), 2)]) if len(im) > 1 else im[0])[..., ::-1], [1, 90])
