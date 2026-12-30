"""Paints the surface pictures build.py asks for, side by side, and keeps them: python src/pictures.py jobs.pkl
A picture is made again only when its place, the roads, the decks or paint() change."""
import hashlib, inspect, pathlib, pickle, sys, time
import cv2, numpy as np
from paths import DATA
CACHE = DATA / 'pictures'; CACHE.mkdir(exist_ok=True)


def stamp():
    import points
    src = (pathlib.Path(__file__).parent / 'world.py').read_text(encoding='utf8'); src = src[src.index('def noise'):]; return hashlib.blake2b((src + ''.join(str(f.stat().st_size) + str(f.stat().st_mtime_ns) for f in (DATA / 'roads2.pkl', DATA / 'decks.pkl'))).encode(), digest_size=8).hexdigest()


def where(job, s): return CACHE / f'{s}_{hashlib.blake2b(repr(job).encode(), digest_size=10).hexdigest()}.png'


def one(a):
    job, f = a; import world; cv2.setNumThreads(1); x0, y0, w, h, res, k, size = job; im = world.paint(x0, y0, w, h, res, None if k is None else world.D[k]); im = im if size is None else cv2.resize(im, size, interpolation=cv2.INTER_AREA); t = f.with_suffix('.part.png'); cv2.imwrite(str(t), im[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]); t.replace(f); return 1


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    J = pickle.load(open(sys.argv[1], 'rb')); s = stamp(); todo = [(j, where(j, s)) for j in J]; todo = [q for q in todo if not q[1].exists()]; t = time.time()
    if todo:
        with ProcessPoolExecutor(6) as ex: list(ex.map(one, todo, chunksize=4))
    print(f'{len(J)} pictures, {len(todo)} painted now in {time.time() - t:.0f} s')
