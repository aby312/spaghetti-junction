"""A piece of the photo with our lines over it: python src/see.py x y half name"""
import sys, pickle, cv2, numpy as np
from paths import DATA, OUT
from points import photo
x, y, h = map(float, sys.argv[1:4]); r = 2 * h / 1500; im = photo(x - h, y - h, x + h, y + h, r)[..., ::-1].copy()
for w in pickle.load(open(DATA / 'net.pkl', 'rb')):
    q = np.c_[(w['p'][:, 0] - x + h) / r, (y + h - w['p'][:, 1]) / r].round().astype('i4'); cv2.polylines(im, [q], False, (60, 60, 255) if w['bridge'] else (255, 60, 255) if w['tunnel'] else (0, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(str(OUT / sys.argv[4]), im)
