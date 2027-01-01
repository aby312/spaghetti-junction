"""Paints the surface pictures build.py asks for, side by side, and keeps them: python src/pictures.py jobs.pkl
A picture is made again only when its place, the roads, the decks or paint() change."""
import hashlib, inspect, pathlib, pickle, sys, time
import os
import cv2, numpy as np
from paths import DATA
DDS = DATA / 'dds'; DDS.mkdir(exist_ok=True)
CACHE = DATA / 'pictures'; CACHE.mkdir(exist_ok=True)


def stamp():
    src = (pathlib.Path(__file__).parent / 'world.py').read_text(encoding='utf8'); src = src[src.index('def noise'):]; return hashlib.blake2b((src + repr(__import__('layers').PADS)).encode(), digest_size=8).hexdigest()


def where(job, s):
    """The file of a picture: named by the painter and by the roads and decks within 20 m of the place, so that a change repaints only what it touches."""
    import world as W
    if not hasattr(where, 'S'): where.S = np.c_[W.SC, W.SH, W.SX, W.SW, W.SLW, W.SL, W.SLAN, W.SKIND, W.ST, W.SR, W.SI].astype('f4')
    x0, y1, w, h = job[:4]; k = (W.SC[:, 0] > x0 - 20) & (W.SC[:, 0] < x0 + w + 20) & (W.SC[:, 1] > y1 - h - 20) & (W.SC[:, 1] < y1 + 20); q = hashlib.blake2b(repr((s, job[:5], job[6])).encode() + where.S[k].tobytes(), digest_size=12)
    for n, d in enumerate(W.D):
        a, b = x0 - 20 - d['o'][0], y1 - h - 20 - d['o'][1]; i0, j0 = max(int(a), 0), max(int(b), 0); i1, j1 = int(a + w + 40), int(b + h + 40)
        if i1 > 0 and j1 > 0: c = d['m'][j0:j1, i0:i1]; (c.any() or n == job[5]) and q.update(np.packbits(c).tobytes() + repr((c.shape, n == job[5], i0 + d['o'][0], j0 + d['o'][1])).encode() + (d['h'][j0:j1, i0:i1].tobytes() if n == job[5] else b''))
    t = W.TURNLAND[max(int(y1 - h - W.Y0), 0):int(y1 - W.Y0) + 1, max(int(x0 - W.X0), 0):int(x0 + w - W.X0) + 1]; q.update(t.tobytes() if t.any() else b''); return CACHE / f'{q.hexdigest()}.png'


def key(im): return hashlib.blake2b(np.ascontiguousarray(im).tobytes() + repr((im.shape, None)).encode(), digest_size=12).hexdigest()


def dds(im):
    """Packed as the writer of the Scenic Drive project does it (src/ac.py), without starting that project."""
    import importlib.util, struct
    global BC
    if 'BC' not in globals():
        (DATA / 'numba').mkdir(exist_ok=True); os.environ['NUMBA_CACHE_DIR'] = str(DATA / 'numba'); import numba; numba.config.reload_config()          # compiled code of our own: kept beside bc.py it was saved in a form nobody could load again
        q = importlib.util.spec_from_file_location('bc_', 'C:/Projects/scenic-drive-nz/src/bc.py'); sys.path.append('C:/Projects/scenic-drive-nz/src'); BC = importlib.util.module_from_spec(q); sys.modules['bc_'] = BC; q.loader.exec_module(BC)
    f = im.astype('f4'); h, w = f.shape[:2]; out, H, W = [], h, w
    while True:
        q = np.zeros((-(-H // 4) * 4, -(-W // 4) * 4, 4), 'f4'); q[..., :3] = np.pad(f, ((0, -H % 4), (0, -W % 4), (0, 0)), 'edge'); out.append(BC._blocks(q, False).tobytes())
        if H == W == 1: break
        H, W = max(H // 2, 1), max(W // 2, 1); f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA).reshape(H, W, -1)
    return b'DDS ' + struct.pack('<7I44x', 124, 0xA1007, h, w, len(out[0]), 0, len(out)) + struct.pack('<2I4s5I', 32, 4, b'DXT1', 0, 0, 0, 0, 0) + struct.pack('<5I', 0x401008, 0, 0, 0, 0) + b''.join(out)


def move(a, b):
    """Two workers can finish the same picture at once, and Windows refuses the second while the first is being put in place: either will do."""
    try: a.replace(b)
    except PermissionError:
        time.sleep(.5)
        if b.exists(): a.unlink(missing_ok=True)
        else: a.replace(b)


def one(a):
    job, f = a; import world; cv2.setNumThreads(1); x0, y0, w, h, res, k, size = job; im = world.paint(x0, y0, w, h, res, None if k is None else world.D[k]); im = im if size is None else cv2.resize(im, size, interpolation=cv2.INTER_AREA); t = f.with_suffix(f'.{os.getpid()}.part.png'); cv2.imwrite(str(t), im[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]); move(t, f); c = DDS / f'{key(im)}.dds'
    if not c.exists(): w_ = c.with_suffix(f'.{os.getpid()}.part'); w_.write_bytes(dds(im)); move(w_, c)
    return 1


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    J = pickle.load(open(sys.argv[1], 'rb')); s = stamp(); todo = [(j, where(j, s)) for j in J]; todo = [q for q in todo if not q[1].exists()]; t = time.time()
    if todo:
        with ProcessPoolExecutor(6) as ex: list(ex.map(one, todo, chunksize=4))
    print(f'{len(J)} pictures, {len(todo)} painted now in {time.time() - t:.0f} s')
    now = {q for _, q in [(j, where(j, s)) for j in J]}; old = [f for f in CACHE.glob('*.png') if f not in now]                                            # made for roads that have moved since
    for f in old: f.unlink()
    print(f'   {len(old)} pictures of older versions removed')
