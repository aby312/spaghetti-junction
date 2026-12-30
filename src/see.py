"""A piece of the photo with our lines over it: python src/see.py x y half name"""
import sys, pickle, cv2, numpy as np
from paths import DATA, OUT
from points import photo
x, y, h = map(float, sys.argv[1:4]); r = 2 * h / 1500; im = photo(x - h, y - h, x + h, y + h, r)[..., ::-1].copy()
for w in pickle.load(open(DATA / 'net.pkl', 'rb')):
    q = np.c_[(w['p'][:, 0] - x + h) / r, (y + h - w['p'][:, 1]) / r].round().astype('i4'); cv2.polylines(im, [q], False, (60, 60, 255) if w['bridge'] else (255, 60, 255) if w['tunnel'] else (0, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(str(OUT / sys.argv[4]), im)

if len(sys.argv) > 5:                                      # with the lanes as built
    from roads import LANE, seal_width
    im = photo(x - h, y - h, x + h, y + h, r)[..., ::-1].copy(); N = pickle.load(open(DATA / 'net.pkl', 'rb'))
    for q in pickle.load(open(DATA / 'roads.pkl', 'rb')):
        k = np.flatnonzero((np.abs(q['c'] - (x, y)) < h + 5).all(1)); lan = np.array([N[o]['lanes'] for o in q['own']]); w = seal_width(N, q)
        for e in np.unique(lan[k]) if len(k) else []:
            for j in range(e + 1):
                m = k[lan[k] == e]; p = q['c'] + q['n'] * (w * (j / e - .5))[:, None]
                for g in np.split(m, np.flatnonzero(np.diff(m) > 1) + 1): cv2.polylines(im, [np.c_[(p[g, 0] - x + h) / r, (y + h - p[g, 1]) / r].round().astype('i4')], False, (0, 0, 255) if j in (0, e) else (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / sys.argv[4]), im)
