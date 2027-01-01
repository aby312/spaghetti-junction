"""The EVO zip for other people: FROM=<folder holding spaghetti_nz> python src/pack.py -> C:/Data/spaghetti-nz-2/release/SpaghettiJunctionNZ_EVO.zip. Nothing is published by this.
Every file is searched for anything private, packed, read back and compared with the installed track. It differs from the installed one only by read_me.txt, CREDITS.txt and acecm_track.json, the mark without which ACECM takes a dropped zip for half a car.
The list of private words is kept in another project that is not public."""
import hashlib, json, os, sys, time, zipfile
from pathlib import Path
sys.path.insert(0, 'C:/Projects/scenic-ohakune/src'); os.environ.setdefault('TRACK', 'ohakune'); from pack_ohakune import WORDS, MORE, TEXT           # read only
ID = 'spaghetti_nz'; T = Path(os.environ.get('FROM', 'C:/Data/spaghetti-nz-2/final')) / ID; OUT = Path(os.environ.get('RELEASE', 'C:/Data/spaghetti-nz-2/release')); LIVE = Path.home() / f'Saved Games/ACE/mods/content/tracks/{ID}'; NAME = 'SpaghettiJunctionNZ_EVO.zip'
READ = """SPAGHETTI JUNCTION NZ (alpha) for Assetto Corsa EVO

Auckland's Spaghetti Junction, the Harbour Bridge and the streets round the universities: 72 km, all driveable. It's an early version and rougher than my other tracks.

INSTALL
Close the game and drop the zip on ACECM 2.2.3 or newer. Don't unzip it. If a game update removes the track, do it again.

LAYOUTS
Freeroam: drive anywhere.
Ramps: a 6 km lap on real off and on ramps.
Grafton Drift: a 1 km drift loop.

KNOWN PROBLEMS
There are small bumps, mostly at lane edges. AI cars can't pit on Freeroam or Ramps.

It's a game track, not a map.
"""
CREDITS = """Laser survey, heights and aerial photos: LINZ Data Service and OpenTopography, licensed by Auckland Council and Regional Software Holdings Limited, CC BY 4.0 (creativecommons.org/licenses/by/4.0). Changed by me.
Roads and buildings: (c) OpenStreetMap contributors, ODbL, openstreetmap.org/copyright
Textures: Poly Haven and ambientCG, CC0.
Not made or endorsed by any of them or by Kunos Simulazioni.
Free to share. Please don't sell it.
"""
sha = lambda b: hashlib.sha256(b).hexdigest()


def private(b, name): return {w.group() for r in (WORDS, MORE) for w in r.finditer(b) if Path(name).suffix.lower() in TEXT or len(w.group()) > 5} | {w.group() for r in (WORDS, MORE) for w in r.finditer(name.encode())}


READ_AC = READ[:READ.index('INSTALL')].replace('for Assetto Corsa EVO', 'for the original Assetto Corsa') + """INSTALL
Unzip it into your Assetto Corsa folder, so that content\\tracks\\spaghetti_nz exists.

LAYOUTS
Freeroam: drive anywhere. Up to 24 cars.
Grafton Drift: a 1 km drift loop. Up to 7 cars.

KNOWN PROBLEMS
Small bumps, and some walls poke into the lane edge. No pit stops in Freeroam. The turnarounds, sign positions and building fronts are made up.

It's a game track, not a map.
"""


def original():
    """python src/pack.py original -> SpaghettiJunctionNZ_AssettoCorsa.zip: out/original for other people, searched, packed, read back."""
    T = Path(__file__).parents[1] / 'out2/original' / ID; F = sorted(p for p in T.rglob('*') if p.is_file()); want = {f'content/tracks/{ID}/{p.relative_to(T).as_posix()}': p.read_bytes() for p in F}; want |= {'Spaghetti Junction - read me.txt': READ_AC.encode(), f'content/tracks/{ID}/credits.txt': CREDITS.encode()}
    bad = [(n, w) for n, b in want.items() for w in [private(b, n)] if w]; print(len(F), 'files searched,', len(bad), 'with something private', bad[:9]); assert not bad; OUT.mkdir(parents=True, exist_ok=True); out = OUT / 'SpaghettiJunctionNZ_AssettoCorsa.zip'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z: [z.writestr(n, b) for n, b in want.items()]
    with zipfile.ZipFile(out) as z: assert {n: sha(z.read(n)) for n in z.namelist()} == {n: sha(b) for n, b in want.items()}, 'read back different'
    print(f'{out}\n{len(want)} files, all read back the same; {out.stat().st_size} bytes; sha256 {sha(out.read_bytes())}')


if __name__ == '__main__':
    if 'original' in sys.argv: original(); sys.exit()
    t = time.time(); assert WORDS.search(b'C:/Users/' + os.environ['USERNAME'].encode()) and MORE.search(b'x/AppData/'), 'the search itself does not work'
    F = sorted(p for p in T.rglob('*') if p.is_file()); bad, want = [], {}
    for p in F: b = p.read_bytes(); n = p.relative_to(T).as_posix(); w = private(b, n); bad += [(n, w)] if w else []; want[n] = sha(b)
    for n, s in (('read_me.txt', READ), ('CREDITS.txt', CREDITS)): w = private(s.encode(), n); bad += [(n, w)] if w else []
    print(len(F), 'files searched,', len(bad), 'with something private', f'{time.time() - t:.0f} s', flush=True); [print('  FOUND', *b) for b in bad[:30]]
    if bad or 'search' in sys.argv: sys.exit(bool(bad))
    live = {p.relative_to(LIVE).as_posix(): p for p in LIVE.rglob('*') if p.is_file()}; diff = [n for n in want if n not in live or sha(live[n].read_bytes()) != want[n]]; print('compared with the installed track:', len(live), 'files there,', len(diff), 'differ', diff[:5], flush=True)
    d = json.loads((T / 'ui/track_decl.json').read_text(encoding='utf8')); extra = {'read_me.txt': READ.encode(), 'CREDITS.txt': CREDITS.encode(), 'acecm_track.json': json.dumps(dict(folder=ID, display_name=d['display_name']), indent=1).encode()}; OUT.mkdir(parents=True, exist_ok=True); part, out = OUT / (NAME + '.part'), OUT / NAME
    with zipfile.ZipFile(part, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in F: z.write(p, f'{ID}/{p.relative_to(T).as_posix()}')
        for n, b in extra.items(): z.writestr(f'{ID}/{n}', b)
    print(f'packed {time.time() - t:.0f} s', flush=True)
    with zipfile.ZipFile(part) as z: got = {i.filename.split('/', 1)[1]: sha(z.read(i)) for i in z.infolist()}
    assert got == want | {n: sha(b) for n, b in extra.items()}, 'read back different'; part.replace(out); size = out.stat().st_size; h = hashlib.file_digest(open(out, 'rb'), 'sha256').hexdigest()
    print(f'{out}\n{len(got)} files, all read back the same; {size} bytes, {"fits" if size < 2 ** 31 else "TOO LARGE for"} one GitHub file; sha256 {h}; {time.time() - t:.0f} s')
