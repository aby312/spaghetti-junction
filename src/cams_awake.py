"""Trackside cameras (F3) set up as in the game's own tracks: python src/cams_awake.py <track folder> [--to FOLDER]   Safe to run twice.
With --to only the changed files are written, to FOLDER/<track>. Taken from my Hampton Downs track, where all three presses of F3 work (31 Dec 2026).
- active_distance_override far beyond the track, or the cameras sleep.
- Each camera starts 1 m before the last one ends. The converter puts both at the same point, and then the picture stays with one camera from the second press on.
- Three sets in files of their own, all named in ui/track_decl.json: after a change the track has to be installed again, copying the camera files in is not enough.
- Set 2 stands 1.5 m higher, not 4: four cameras are in a tunnel or close under a bridge."""
import json, os, pathlib, sys
import numpy as np
sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); from kspkg import message                                 # read only
FAR = 100000.                                                                              # as at Sebring, Paul Ricard and Watkins Glen
ZOOM = 'content\\tracks\\common_assets\\camera_curves\\cameracurve_fov_tv1_10-40.curve'       # 45 degrees close by, 10 from 120 m on
WIDE, NEAR = (ZOOM.replace('cameracurve_fov_tv1_10-40', k) for k in ('cameracurve_fov_TV2_1.5-700m_25-40m', 'cameracurve_fov_tv1_12-50'))
SETS = (('TV_set2', 'tv2', 1.5, WIDE), ('TV_setVR', 'vr', 0., NEAR)); EARLY = 1.                      # tag, file and name, height m, zoom; m


def load(p): m = message('SceneData')(); m.ParseFromString(p.read_bytes()); return m


def middle(d, only='*'):
    """The middle line of each layout, as points in driving order."""
    out = []
    for p in sorted((d / 'containers').glob(f'layout_{only}.scene')):
        for a in load(p).scene_actors:
            if 'center_spline' in a.tags and a.actor.HasField('spline'): out.append(np.array([[n.transform.position.x, n.transform.position.y, n.transform.position.z] for n in a.actor.spline.data.nodes]))
    return out


def early(cams, lines):
    """Each start gate that lies on another camera's end gate goes EARLY m back against the driving direction, so that the two overlap."""
    at = lambda g: np.array([g.pos.x, g.pos.y, g.pos.z]); ends = np.array([at(a.actor.camera.tvProperties.endSegment) for a in cams]); n = 0
    for a in cams:
        g = a.actor.camera.tvProperties.startSegment; p = at(g)
        if np.linalg.norm(ends - p, axis=1).min() > .01: continue
        L = min(lines, key=lambda q: np.linalg.norm(q - p, axis=1).min()); i = int(np.linalg.norm(L - p, axis=1).argmin()); d = L[min(i + 1, len(L) - 1)] - L[max(i - 1, 0)]; g.pos.x, g.pos.y, g.pos.z = map(float, p - d / np.linalg.norm(d) * EARLY); n += 1
    return n


def varint(n):
    b = b''
    while n > 127: b += bytes([n & 127 | 128]); n >>= 7
    return b + bytes([n])


def listed(row, old, new):
    """A row of the game's container list with the files `new` right after `old`."""
    f = lambda p: b'Z' + varint(len(p)) + p.encode(); assert row[:1] == b'B'; k = 1
    while row[k] > 127: k += 1
    body = row[k + 1:]; assert varint(len(body)) == row[1:k + 1] and body.count(f(old)) == 1; body = body.replace(f(old), f(old) + b''.join(f(p) for p in new if f(p) not in body)); return b'B' + varint(len(body)) + body


def sets(d, to=None):
    to = to or d; main = load(d / f'{d.name}.scene'); decl = json.loads((d / 'ui/track_decl.json').read_text(encoding='utf8')); names = [s[0] for s in SETS]; n = 0; (to / 'containers').mkdir(parents=True, exist_ok=True); (to / 'ui').mkdir(exist_ok=True)
    copy = lambda a: type(a).FromString(a.SerializeToString())
    def tags(m, new): t = [x for x in m.tags if x != 'TV_set1' and x not in names] + [new]; del m.tags[:]; m.tags.extend(t)
    for p in sorted((d / 'containers').glob('tv1_*.scene')):
        m = load(p); one = [copy(a) for a in m.scene_actors if 'TV_set1' in a.tags and a.actor.HasField('camera')]; keep = [copy(a) for a in m.scene_actors if not set(names) & set(a.tags) and not a.actor.HasField('camera')]; assert one, f'no cameras in {p.name}'
        door = [a for a in main.scene_actors if a.actor.HasField('container') and a.actor.container.scene_path.endswith('\\' + p.name)]; assert len(door) == 1, f'{p.name} is not loaded by {d.name}.scene'; door = door[0]; path = door.actor.container.scene_path; more = []
        for a in one: a.active_distance_override = FAR; a.actor.camera.tvProperties.fov_curve = ZOOM
        lines = middle(d, p.stem[4:].removeprefix('cameras_')); assert lines, f'no middle line for {p.name}'; moved = early(one, lines)
        del m.scene_actors[:]; m.scene_actors.extend(keep + one); tags(m, 'TV_set1'); (to / 'containers' / p.name).write_bytes(m.SerializeToString()); door.active_distance_override = FAR; tags(door, 'TV_set1')
        gone = [path.replace('\\tv1_', f'\\{s[1]}_') for s in SETS]; rest = [copy(a) for a in main.scene_actors if not (a.actor.HasField('container') and a.actor.container.scene_path in gone)]; ids = {a.guid for a in rest + one + keep}
        for k, (tag, short, up, zoom) in enumerate(SETS):
            q = message('SceneData')(); q.tags.extend(['Camera', 'CameraTV', tag]); new = lambda g: g ^ (0x5a5a << 16 * (k + 1))
            for a in one:
                b = copy(a); tags(b, tag); b.name = f'{short}{a.name[3:]}'; b.guid = new(a.guid); b.transform.position.y += up; b.actor.camera.tvProperties.fov_curve = zoom; q.scene_actors.append(b); assert b.guid not in ids; ids.add(b.guid)
            name = p.name.replace('tv1_', f'{short}_'); (to / 'containers' / name).write_bytes(q.SerializeToString()); e = copy(next(a for a in rest if a.guid == door.guid)); tags(e, tag); e.name = door.name.replace('tv1_', f'{short}_'); e.guid = new(door.guid); e.actor.container.scene_path = gone[k]; assert e.guid not in ids; ids.add(e.guid); more.append(e); n += len(one)
        del main.scene_actors[:]; main.scene_actors.extend(rest + more); rows = [bytes.fromhex(r) for r in decl['container_rows']]; hit = [i for i, r in enumerate(rows) if path.encode() in r]; assert hit, f'{p.name} is in no row'
        for i in hit: decl['container_rows'][i] = listed(rows[i], path, gone).hex()
        for l in decl['layouts']:
            tv = l['containers'].get('tv', [])
            if p.stem in tv: tv.extend(x for x in (p.stem.replace('tv1_', f'{s[1]}_') for s in SETS) if x not in tv)
        print(f'{d.name}/{p.name}: {len(one)} cameras in each of three files, {moved} start gates {EARLY:.0f} m earlier, {len(hit)} row(s) of the container list')
    main.tags.extend(s for s in names if s not in main.tags); (to / f'{d.name}.scene').write_bytes(main.SerializeToString()); (to / 'ui/track_decl.json').write_text(json.dumps(decl, indent=2, ensure_ascii=False), encoding='utf8', newline='\n'); return n


if __name__ == '__main__':
    arg = sys.argv[1:]; to = pathlib.Path(arg.pop(arg.index('--to') + 1)) if '--to' in arg else None; arg = [x for x in arg if x != '--to']
    for d in map(pathlib.Path, arg): assert sets(d, to and to / d.name), 'no camera file'
