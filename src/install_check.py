"""For install_evo.ps1. before IDS: notes the rows of every track in the game's lists. after FROM IDS: every file installed as built (sha256), our rows there, all other tracks' rows as before."""
import hashlib, json, pathlib, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); from kspkg import Reader, decode                           # read only
NOTE = pathlib.Path('C:/Data/spaghetti-nz/lists_before_install.json'); MODS = pathlib.Path.home() / 'Saved Games/ACE/mods/content/tracks'; NAMES = {'spaghetti_nz': 'Spaghetti Junction'}


def lists():
    r = Reader(); out = {}
    for n in ('tracks', 'track_containers', 'track_layouts'):
        for l in decode('TableData', r.read(f'system\\{n}.table'))['preset']['lines']:
            q = next(iter(l.values())); out.setdefault(n, {}).setdefault(q.get('track_name') or q.get('name') or '?', []).append(json.dumps(l, sort_keys=True, default=str))
    return {n: {k: sorted(v) for k, v in d.items()} for n, d in out.items()}


sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
if sys.argv[1] == 'before': NOTE.parent.mkdir(parents=True, exist_ok=True); L = lists(); NOTE.write_text(json.dumps(L)); print('lists noted:', {n: (len(d), 'tracks', sum(map(len, d.values())), 'rows') for n, d in L.items()}); sys.exit()
src, ids = pathlib.Path(sys.argv[2]), sys.argv[3:]; bad = 0; old, new = json.loads(NOTE.read_text()), lists()
for i in ids:
    A = {str(p.relative_to(src / i)): p for p in (src / i).rglob('*') if p.is_file()}; B = {str(p.relative_to(MODS / i)): p for p in (MODS / i).rglob('*') if p.is_file()}; both = sorted(A.keys() & B.keys())
    with ThreadPoolExecutor(6) as ex: ha, hb = list(ex.map(sha, (A[k] for k in both))), list(ex.map(sha, (B[k] for k in both)))
    diff = [k for k, a, b in zip(both, ha, hb) if a != b]; one = hashlib.sha256('\n'.join(f'{h} {k}' for k, h in zip(both, hb)).encode()).hexdigest(); print(f'{i}: {len(B)} files installed, {len(A)} built, {len(diff)} differ {diff[:4]}, missing {sorted(A.keys() - B.keys())[:4]}, all of them together sha256 {one}'); bad |= bool(diff or A.keys() - B.keys())
ours = {NAMES[i] for i in ids}
for n in old: rest = {k for k in old[n].keys() | new[n].keys() if k not in ours and old[n].get(k) != new[n].get(k)}; print(f'{n}: our rows', {k: len(new[n].get(k, [])) for k in sorted(ours)}, 'other tracks changed:', sorted(rest) or 'none'); bad |= bool(rest) or (n != 'track_layouts' and any(k not in new[n] for k in ours))
print('INSTALL GOOD' if not bad else 'INSTALL NOT GOOD'); sys.exit(int(bad))
