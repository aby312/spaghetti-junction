"""Collision shapes stored once, not once for every layout: python src/share.py <track folder>   Safe to run twice.
The game has room for 12,000 collision shapes (static meshes with a surface) in all scene files of a track together, whatever layout is driven, and crashes while loading if there are more: std::out_of_range in all physics workers at once. Read from AssettoCorsaEVO.exe of 1 Jan 2027: two tables of fixed size, made in the function at RVA 0x15842A0. The converter writes a whole copy of the ground and walls into every layout: 3 x 4,244 was too many. Copies that are alike in all layouts go into the track's own scene file, where Monza and others have theirs."""
import collections, os, sys
from pathlib import Path
sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); from kspkg import message
ROOM, SAFE = 12000, 10500


def load(p): m = message('SceneData')(); m.ParseFromString(p.read_bytes()); return m
def save(p, m): t = p.with_name(p.name + '.new'); t.write_bytes(m.SerializeToString()); os.replace(t, p)          # a new file: the old one may be linked from another build
def solid(a): return a.actor.HasField('static_mesh') and bool(a.actor.static_mesh.surface_id)
def key(a): q = type(a)(); q.CopyFrom(a); q.ClearField('guid'); return q.SerializeToString()
def count(d): return {p.name: n for p in sorted(d.rglob('*.scene')) if (n := sum(map(solid, load(p).scene_actors)))}


def share(d):
    L = {p: load(p) for p in sorted((d / 'containers').glob('layout_*.scene'))}; assert L, 'no layouts'; C = [collections.Counter(key(a) for a in m.scene_actors if solid(a)) for m in L.values()]; both = C[0]
    for c in C[1:]: both = both & c
    if len(L) > 1 and both:
        f = d / f'{d.name}.scene'; base = load(f); ids = {a.guid for a in base.scene_actors}; first = True
        for p, m in L.items():
            left = collections.Counter(both); rest = []
            for a in m.scene_actors:
                k = key(a) if solid(a) else None
                if k and left[k] > 0:
                    left[k] -= 1
                    if first: assert a.guid not in ids, 'an id is used twice'; ids.add(a.guid); base.scene_actors.add().CopyFrom(a)
                else: q = type(a)(); q.CopyFrom(a); rest.append(q)
            del m.scene_actors[:]; m.scene_actors.extend(rest); first = False
        save(f, base); [save(p, m) for p, m in L.items()]
    n = count(d); s = sum(n.values()); print(f'collision shapes: {s} of {ROOM} the game has room for; {n}'); assert s <= SAFE, f'too many collision shapes: {s}, the game crashes above {ROOM}'


if __name__ == '__main__': share(Path(sys.argv[1]))
