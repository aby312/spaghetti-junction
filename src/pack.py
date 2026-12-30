"""The EVO zip for other people: FROM=<folder holding spaghetti_nz> python src/pack.py -> C:/Data/spaghetti-nz/release/SpaghettiJunctionNZ_EVO.zip. Nothing is published by this.
Every file is searched for anything private, packed, read back and compared with the installed track. It differs from the installed one only by read_me.txt, CREDITS.txt and acecm_track.json, the mark without which ACECM takes a dropped zip for half a car.
The list of private words is kept in another project that is not public."""
import hashlib, json, os, sys, time, zipfile
from pathlib import Path
sys.path.insert(0, 'C:/Projects/scenic-ohakune/src'); os.environ.setdefault('TRACK', 'ohakune'); from pack_ohakune import WORDS, MORE, TEXT           # read only
ID = 'spaghetti_nz'; T = Path(os.environ.get('FROM', 'C:/Data/spaghetti-nz/final')) / ID; OUT = Path(os.environ.get('RELEASE', 'C:/Data/spaghetti-nz/release')); LIVE = Path.home() / f'Saved Games/ACE/mods/content/tracks/{ID}'; NAME = 'SpaghettiJunctionNZ_EVO.zip'
READ = """SPAGHETTI JUNCTION NZ (alpha) for Assetto Corsa EVO
This is an early version, and rougher than our other New Zealand tracks.

Auckland's Central Motorway Junction at true scale: 46 km of motorway, ramps, viaducts, Victoria Park Tunnel and city streets, all joined up. There are no dead ends.

INSTALL
Close the game, then drop the zip, not unzipped, on the window of ACECM 2.2.3 or newer (github.com/WhoaThatCombo/AC-evo-content-manager-). It takes a few minutes and about 2.5 GB of disk. A game update takes the track out again: drop the zip on ACECM once more.

LAYOUTS
Freeroam: every road is open. The game's drivers follow one closed tour of 17.5 km that uses all three ends of the map.
Grafton Drift: a closed drift loop of 1.04 km through Grafton Gully: a hairpin, a long climbing corner, a bridge over the road you came from, and a ramp that winds down through more than half a circle.

KNOWN ROUGH SPOTS
In some places a wall stands slightly inside the edge of a lane, where two carriageways overlap in the map data. About 330 small bumps are left on 46 km of road. On Freeroam the game's drivers cannot make pit stops: the pits are in a car park beside the Grafton loop.
Made up, not surveyed: the turnarounds at the three ends of the map, the wide paving at the hairpin and at the tight corner of the drift loop, bridge piers, lamp posts, most signs, building fronts and the kinds of trees. Two overhead sign gantries carry the wording seen in films of the real road; where they stand is by eye.
This is a game track, not a map: do not judge the real roads by it. On the real ones, keep to the speed limit, and do not drift.
"""
CREDITS = """SPAGHETTI JUNCTION NZ: CREDITS
Laser survey, heights and aerial photos of Auckland: sourced from the LINZ Data Service and OpenTopography, licensed by Auckland Council and Regional Software Holdings Limited for reuse under CC BY 4.0. Changed: thinned, smoothed, recoloured and turned into roads, land, bridges, buildings and trees; the roads are repainted.
Roads and building outlines: (c) OpenStreetMap contributors, Open Database Licence, openstreetmap.org/copyright
Grain and plant pictures: Poly Haven and ambientCG, CC0.
CC BY 4.0: creativecommons.org/licenses/by/4.0
Not made or endorsed by any of them, by Kunos Simulazioni, by NZ Transport Agency Waka Kotahi or by Auckland Transport.
Free to share. Please do not sell it.
"""
sha = lambda b: hashlib.sha256(b).hexdigest()


def private(b, name): return {w.group() for r in (WORDS, MORE) for w in r.finditer(b) if Path(name).suffix.lower() in TEXT or len(w.group()) > 5} | {w.group() for r in (WORDS, MORE) for w in r.finditer(name.encode())}


if __name__ == '__main__':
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
