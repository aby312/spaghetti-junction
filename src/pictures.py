"""Paints the surface pictures build.py asks for, side by side, and keeps them: python src/pictures.py jobs.pkl
A picture is made again only when its place, the roads, the decks or paint() change."""
import hashlib, inspect, pathlib, pickle, sys, time
import os
import cv2, numpy as np
from paths import DATA
DDS = DATA / 'dds'; DDS.mkdir(exist_ok=True)
CACHE = DATA / 'pictures'; CACHE.mkdir(exist_ok=True)


def stamp():
    import points
    src = (pathlib.Path(__file__).parent / 'world.py').read_text(encoding='utf8'); src = src[src.index('def noise'):]; return hashlib.blake2b((src + ''.join(str(f.stat().st_size) + str(f.stat().st_mtime_ns) for f in (DATA / 'roads2.pkl', DATA / 'decks.pkl'))).encode(), digest_size=8).hexdigest()


def where(job, s): return CACHE / f'{s}_{hashlib.blake2b(repr(job).encode(), digest_size=10).hexdigest()}.png'


def key(im): return hashlib.blake2b(np.ascontiguousarray(im).tobytes() + repr((im.shape, None)).encode(), digest_size=12).hexdigest()


def dds(im):
    """Packed as the writer of the Scenic Drive project does it (src/ac.py), without starting that project."""
    import importlib.util, struct
    global BC
    if 'BC' not in globals(): q = importlib.util.spec_from_file_location('bc_', 'C:/Projects/scenic-drive-nz/src/bc.py'); sys.path.append('C:/Projects/scenic-drive-nz/src'); BC = importlib.util.module_from_spec(q); q.loader.exec_module(BC)
    f = im.astype('f4'); h, w = f.shape[:2]; out, H, W = [], h, w
    while True:
        q = np.zeros((-(-H // 4) * 4, -(-W // 4) * 4, 4), 'f4'); q[..., :3] = np.pad(f, ((0, -H % 4), (0, -W % 4), (0, 0)), 'edge'); out.append(BC._blocks(q, False).tobytes())
        if H == W == 1: break
        H, W = max(H // 2, 1), max(W // 2, 1); f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA).reshape(H, W, -1)
    return b'DDS ' + struct.pack('<7I44x', 124, 0xA1007, h, w, len(out[0]), 0, len(out)) + struct.pack('<2I4s5I', 32, 4, b'DXT1', 0, 0, 0, 0, 0) + struct.pack('<5I', 0x401008, 0, 0, 0, 0) + b''.join(out)


def one(a):
    job, f = a; import world; cv2.setNumThreads(1); x0, y0, w, h, res, k, size = job; im = world.paint(x0, y0, w, h, res, None if k is None else world.D[k]); im = im if size is None else cv2.resize(im, size, interpolation=cv2.INTER_AREA); t = f.with_suffix('.part.png'); cv2.imwrite(str(t), im[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]); t.replace(f); c = DDS / f'{key(im)}.dds'
    if not c.exists(): w_ = c.with_suffix(f'.{os.getpid()}.part'); w_.write_bytes(dds(im)); w_.replace(c)
    return 1


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    J = pickle.load(open(sys.argv[1], 'rb')); s = stamp(); todo = [(j, where(j, s)) for j in J]; todo = [q for q in todo if not q[1].exists()]; t = time.time()
    if todo:
        with ProcessPoolExecutor(6) as ex: list(ex.map(one, todo, chunksize=4))
    print(f'{len(J)} pictures, {len(todo)} painted now in {time.time() - t:.0f} s')
    old = [f for f in CACHE.glob('*.png') if not f.name.startswith(s)]                                            # made for roads that have moved since
    for f in old: f.unlink()
    print(f'   {len(old)} pictures of older versions removed')
