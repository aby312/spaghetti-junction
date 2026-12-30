"""The finished file from the driver's seat, without the game, on the processor: python src/look.py out.jpg @x,y[,back][,up] ... (the nearest road there, east and north of the origin) or x,y,z/x,y,z (eye/aim)
Shapes, pictures, sun and shadow only; the game's own light is not here."""
import io, os, pickle, sys
import cv2, numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                      # in the helpers the other project may stand first
from paths import DATA, OUT, ID
for m in ('paths',): sys.modules.pop(m)
sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); A = sys.argv[1:]; sys.argv = sys.argv[:1]
import check_ac
from see import picture
TEXC = {}


def scene(f, eye, reach, aim):
    _, tx, ms, dm, me, _ = f; e = np.array([eye[0], eye[2], -eye[1]]); w = np.array([aim[0], aim[2], -aim[1]]) - e; w /= np.linalg.norm(w); M = []
    for n, V, I, mat, near, far, show in me:
        lo, hi = V[:, :3].min(0), V[:, :3].max(0); d = np.linalg.norm(np.maximum(np.maximum(lo - e, e - hi), 0))
        mid, rad = (lo + hi) / 2 - e, np.linalg.norm(hi - lo) / 2; f_ = mid @ w
        if f_ < -rad - 40 or np.linalg.norm(mid - f_ * w) > max(f_, 0) * .85 + rad + 60: continue          # out of the picture, with room for shadows
        if not show or d > (reach if hi[1] - lo[1] < 25 else reach * 4) or (far and np.linalg.norm((lo + hi) / 2 - e) > far): continue
        t = dict((a, b) for a, _, b in ms[mat]['tex'])['txDiffuse']
        if t not in TEXC:
            im = np.asarray(Image.open(io.BytesIO(tx[t])).convert('RGBA')); im = im if ms[mat]['mode'][1] else im[..., :3]; im = im if d < 120 or max(im.shape) <= 256 else im[::4, ::4]; TEXC[t] = im
        P, N = V[:, :3], V[:, 3:6]; M.append((np.c_[P[:, 0], -P[:, 2], P[:, 1]], V[:, 6:8], np.c_[N[:, 0], -N[:, 2], N[:, 1]], I, TEXC[t]))
    return M


def view(s):
    global F, R
    if 'F' not in globals(): F = check_ac.read(OUT / 'ac' / ID / f'{ID}.kn5'); R = pickle.load(open(DATA / 'roads2.pkl', 'rb'))
    if '/' in s: eye, aim = [[float(v) for v in p.split(',')] for p in s.split('/')][:2]
    else:
        q = s[1:].split(','); at = np.array([float(q[0]), float(q[1])]); r = min(R, key=lambda r: np.hypot(*(r['c'] - at).T).min()); k = int(np.hypot(*(r['c'] - at).T).argmin()); b = -1 if 'back' in q else 1; up = 14. if 'up' in q else 1.35; c = r['c'][k] + r['n'][k] * 1.7 * b; eye = [*c, r['h'][k] + up]; j = int(np.clip(k + 14 * b, 0, len(r['c']) - 1)); aim = [*(r['c'][j] + r['n'][j] * 1.7 * b), r['h'][j] + (1.6 if up < 5 else 6.)]
    p = picture(scene(F, eye, float(os.environ.get('REACH', 700)), aim), eye, aim, 1000, 560, 66., sun=(.35, .55, .75), shadows=2500).copy(); cv2.putText(p, s, (8, 20), 0, .55, (255, 255, 255), 1, cv2.LINE_AA); return p


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex: im = list(ex.map(view, A[1:]))
    if len(im) % 2 and len(im) > 1: im.append(im[0] * 0)
    cv2.imwrite(str(OUT / A[0]), (np.vstack([np.hstack(im[i:i + 2]) for i in range(0, len(im), 2)]) if len(im) > 1 else im[0])[..., ::-1], [1, 90])
