"""Last step for EVO, on the converted folder: python src/evo_look.py [fresh] -> built/spaghetti_nz. "fresh" (convert.sh gives it) keeps a copy of what the converter made; every run starts from that copy, so figures can be changed and tried in seconds.
What the converter does not do well (film of 30 Dec 2026): it lifts every material to the game's middle brightness (white houses), gives the seal a shine that turns beige towards the sun, leaves walls out of the sun navy, plants far-off pictures of trees beside the road, and drops lamps.
Method and most figures from the Hampton Downs project (src/shade.py, evo_look.py, light.py). The game's own pictures are named, never copied."""
import io, os, pathlib, re, shutil, struct, subprocess, sys
import numpy as np
from PIL import Image
HERE = pathlib.Path(__file__).parents[1]; sys.path.insert(0, 'C:/Projects/scenic-drive-nz/src'); from kspkg import decode, encode, message
import check_ac
ID = 'spaghetti_nz'; B_ = os.environ.get('BUILT', 'C:/Data/spaghetti-nz-2/built'); R, KEEP = pathlib.Path(B_) / ID, pathlib.Path(B_ + '_look_before'); K = HERE / f'out2/ac/{ID}/{ID}.kn5'; CONV = 'D:/Data/scenic-drive-nz/acecm/root/data/bundle/tools/aceconv.exe'
F = lambda v: {'asFloat': float(v)}; V4 = lambda c: {'asVector4': dict(zip('xyzw', (*map(float, c), 1.)))}; LUM = np.array([.2126, .7152, .0722]); T_ = 'content\\tracks\\common_assets\\textures\\'; VEG = 'content\\tracks\\common_assets\\meshes\\vegetation\\'
# picture, its mean light (red, green, blue), tiles per metre, relief, roughness (times the map), reflectance
GRASS = (T_ + 'grass\\grass_2\\grass_2', '_general_albedo', (.1914, .1833, .1410), .125, 2., 1.1, .18)
TAR = (T_ + 'asphalt\\asphalt_fine_2\\asphalt_fine_2', '_albedo', (.1734, .1734, .1734), .55, 1.3, 1.4, .30)
CONCRETE = (T_ + 'concrete\\concrete_dirty_1\\concrete_dirty_1', '_albedo', (.3878, .3729, .3449), .35, 1.6, 1.2, .35)
SHARE = dict(road=.075, deck=.082, yard=None, grass=.072)                                  # share of light sent back: worn asphalt, mown grass; None: as in our picture
TINT = dict(road=(1.03, 1., .96), deck=(1.03, 1., .96), yard=(1., 1., .94), grass=(1.02, 1.04, .80))
WARM, COOL = np.array((1.42, 1.18, .90)), np.array((1.03, 1., .93))                       # walls that face away from the sun; all others
WALLS = ('concrete', 'concrete_dark', 'ribbed', 'cream', 'panel', 'folded')                                    # get the relief of concrete over their own picture
SHEEN = ((('front_4',), .35, .5), (('front_',), .8, .3), (('steel',), .55, .45), (('board', 'arrow'), .5, .4), (('roof',), .95, .2))
HAZE, SUN_BACK = 1500., 30.                                                                # metres; the game's clock here is Bathurst's, two hours behind: 30 degrees west puts the sun right
LAMP = dict(color=(1., .82, .58), intensity=45., radius=15.); GLOW = 25.                   # a guess from the game's own lamp posts (15 to 150 at 25 to 50 m); not yet seen in the game


def snapshot():
    if KEEP.exists(): shutil.rmtree(KEEP)
    KEEP.mkdir(parents=True); [shutil.copytree(R / d, KEEP / d) for d in ('materials', 'pigment')]; shutil.copy2(R / f'{ID}.scene', KEEP); shutil.copy2(R / 'ui/track_decl.json', KEEP)


def rows():
    t = subprocess.run([CONV, 'albedo', str(R)], capture_output=True, text=True, env=os.environ | {'ACECONV_ALBEDO_ROWS': '1'}).stdout; return {q[0].strip(): float(q[3]) for q in (l.split('\t') for l in t.splitlines()) if len(q) == 4}


def wanted():
    _, tx, ms, *_ = check_ac.read(K); out = {}
    for m in ms:
        b = tx.get(m['tex'][0][2]) if m['tex'] else None
        if b is not None: i = np.asarray(Image.open(io.BytesIO(b)).convert('RGB').resize((32, 32), Image.BOX), 'f4') / 255; out[m['name']] = float((i ** 2.2 @ LUM).mean())
    return out


def layer(v, r, L, normal=True, ao=True):
    path, alb, mean, tile, relief, rough, refl = L; gain = .5 / np.array(mean); top = gain.max(); c = gain / top
    for k in ('Red', 'Green', 'Blue'):
        v[k + '_Basecolor'] = V4(c); v[k + '_TriplanarScale'] = {'asVector3': dict(x=tile, y=tile, z=tile)}
        for m, q in (('BaseColor', alb), ('Normal', '_normal'), ('Roughness', '_roughness'), ('AmbientOcclusion', '_ao')): v[f'{k}_Has{m}Map'] = F(1); r[f'{k}_{m}Map'] = {'texture': path + q + '.texture'}
        v[k + '_NormalScale'], v[k + '_Roughness'], v[k + '_Reflectance'], v[k + '_AmbientOcclusion'] = F(relief), F(rough), F(refl), F(1)
        if not ao: v[f'{k}_HasAmbientOcclusionMap'] = F(0)
    v['Detail_Normal'] = v['Detail_Roughness'] = F(1); v['Detail_AmbientOcclusion'] = F(1 if ao else 0); v['Modulation_RedRoughness'] = F(1); return top


def materials():
    for f in (KEEP / 'materials').glob('*'): shutil.copy2(f, R / 'materials' / f.name)
    now, want = rows(), wanted(); M = {f.stem: decode('MaterialData', f.read_bytes()) for f in sorted((KEEP / 'materials').glob('*.material'))}; kind = lambda k: re.sub('_2s$', '', k).split('_')[-1] if k.startswith(('g_', 'd_', 'tunnel_road')) else None; pattern = next(k for k in M if kind(k) == 'road'); fac = {}
    for g in ('road', 'yard', 'grass'):                      # one factor for all tiles of a kind, or the joins show
        q = [k for k in M if kind(k) == g and k in now and now[k] > 0]; q = [k for k in q if not k.startswith('d_')] or q; have = float(np.median([now[k] for k in q])); goal = SHARE[g] or float(np.median([want.get(k, .1) for k in q])); fac[g] = goal / have; print(f'  {g}: {len(q)} tiles, light {have:.3f} -> {goal:.3f}')
    n = dict(ground=0, wall=0, plain=0)
    for k, d in M.items():
        v, r, g = d['variables'], d['resources'], kind(k); own = re.sub('_2s$', '', k); south = own.endswith('_south'); own = re.sub('_south$', '', own)
        if g:
            L = GRASS if g == 'grass' else TAR; top = layer(v, r, L); v['Detail_BaseColorMultiplier'] = F(v['Detail_BaseColorMultiplier']['asFloat'] * top); b = v.get('Base_Basecolor', {}).get('asVector4', dict(x=1., y=1., z=1.)); t = np.array(TINT['deck' if k.startswith('d_') else g]); t = t / (t @ LUM); v['Base_Basecolor'] = V4(np.array([b.get(c, 0.) for c in 'xyz']) * fac[g] * t)
            if g == 'grass': v['Red_LightWrap'] = v['Base_LightWrap'] = F(.05)
            else:
                for c in ('Base_Roughness', 'Roughness'): v[c] = F(.97)
                for c in ('Base_Reflectance', 'Red_Reflectance', 'Green_Reflectance', 'Blue_Reflectance'): v[c] = F(.25)
                v['Base_MicroShadows'] = F(.225)
            n['ground'] += 1
        elif own in WALLS and d['materialType'] == 'DefaultMaterial':
            pic = r['txDiffuse']['texture']; q = want.get(k) or want.get(own) or .2; g_ = min(q / now[k], 1.) if now.get(k) else 1.; d = decode('MaterialData', (KEEP / f'materials/{pattern}.material').read_bytes()); v, r = d['variables'], d['resources']; top = layer(v, r, CONCRETE, ao=False); r['Base_BaseColorMap'] = r['txDiffuse'] = {'texture': pic}; t = WARM if south and own != 'cream' else COOL; v['Base_Basecolor'] = V4(np.minimum(g_ * t, 1.6)); v['Detail_BaseColorMultiplier'] = F(2. * top); v['Base_Roughness'], v['Base_Reflectance'] = F(.9), F(.3); n['wall'] += 1
        elif d['materialType'] == 'DefaultMaterial':
            hit = next((s for s in SHEEN if own.startswith(s[0])), (0, .9, .25)); v['Roughness'], v['Reflectance'] = F(hit[1]), F(hit[2]); q = want.get(k) or want.get(own); g_ = min(q / now[k], 1.) if q and now.get(k) else 1.; t = WARM if south else COOL; v['Basecolor'] = V4(np.minimum(g_ * t, 1.4)); v['Modulation_BaseColor'] = F(1); n['plain'] += 1
            if own.startswith('lightstrip'): v['EmissiveColor'] = V4(LAMP['color']); v['EmissiveIntensity'] = F(GLOW); v['HasEmissiveMap'] = v['Modulation_Emissive'] = F(1); r['EmissiveMap'] = dict(r['txDiffuse'])
        (R / 'materials' / f'{k}.material').write_bytes(encode('MaterialData', d))
    assert n['wall'] >= 8 and n['ground'] > 2000, n            # a slip once left the walls out without a word
    print('  materials set:', n); return fac['grass']


def pigment(f):
    """The game's grass blades take their colour from this map, so it goes as dark as the ground."""
    split = lambda c: np.stack([c >> 11, c >> 5 & 63, c & 31], -1).astype('f4') / (31, 63, 31); join = lambda v: (lambda q: q[..., 0] << 11 | q[..., 1] << 5 | q[..., 2])(np.rint(v.clip(0, 1) * (31, 63, 31)).astype('u2')); t = np.array(TINT['grass']); k = (np.minimum(f, 1.) * t / (t @ LUM)) ** (1 / 2.2)
    b = np.frombuffer((KEEP / 'pigment/pigment_map.texturemips').read_bytes(), [('a', '<u2'), ('b', '<u2'), ('i', '<u4')]).copy(); four = b['a'] > b['b']; a, c = join(split(b['a']) * k), join(split(b['b']) * k); flip = four & (a < c); b['i'][four & (a == c)] = 0; b['i'][flip] ^= 0x55555555; b['a'], b['b'] = np.where(flip, c, a), np.where(flip, a, c); (R / 'pigment/pigment_map.texturemips').write_bytes(b.tobytes())


def scene():
    m = message('SceneData')(); raw = (KEEP / f'{ID}.scene').read_bytes(); m.ParseFromString(raw); g = m.graphics_settings; g.custom_haze_distance, g.haze_start_distance = True, HAZE
    # trees: no far pictures and no birches; what stands there becomes a whole tree of the same height
    H = {'plane_london_cf\\cf1.mesh': 11.05, 'cf2\\cf2.mesh': 11.96, 'stonepine\\textures\\cf1\\cf1.mesh': 9.94, 'birch_custom_2\\lod0.mesh': 8.83}; NEW = [('big\\trees\\plane_london_custom_1\\lod0.mesh', 14.43), ('big\\trees\\plane_london_custom_3\\lod0.mesh', 14.69), ('big\\trees\\beech_8\\e\\beech8e_lod0.mesh', 17.86), ('big\\trees\\beech_7\\lod0.mesh', 11.70), ('big\\trees\\alder_custom_2\\alder_custom_2_lod0.mesh', 22.55)]; r = np.random.default_rng(4); n = 0; add = []
    for a in m.scene_actors:
        if not a.actor.HasField('instanced_static_mesh'): continue
        s = a.actor.instanced_static_mesh; h = next((v for k, v in H.items() if s.mesh_path.lower().endswith(k)), None)
        if h is None: continue
        q = s.instance_set; P, E, S = (np.array(x, 'f8').reshape(-1, 3) for x in (q.positions, q.rotations, q.scales)); w = r.integers(0, len(NEW), len(P)); n += len(P)
        for j, (mesh, h2) in enumerate(NEW):
            k = w == j
            if k.any(): add.append((a, j, mesh, P[k], E[k], np.repeat((S[k][:, 1:2] * h / h2), 3, 1) * r.uniform(.93, 1.07, (int(k.sum()), 3))))
        q.positions[:] = []; q.rotations[:] = []; q.scales[:] = []
    ids = {a.guid for a in m.scene_actors}; new = []
    for i, (a, j, mesh, P, E, S) in enumerate(add): b = type(a)(); b.CopyFrom(a); b.name = f'{a.name}_{j}'; b.guid = 7300000000000000000 + i; assert b.guid not in ids; w = b.actor.instanced_static_mesh; w.mesh_path = VEG + mesh; w.instance_set.positions[:], w.instance_set.rotations[:], w.instance_set.scales[:] = (x.ravel().tolist() for x in (P, E, S)); new.append(b)
    empty = [j for j, a in enumerate(m.scene_actors) if a.actor.HasField('instanced_static_mesh') and not a.actor.instanced_static_mesh.instance_set.positions]; [m.scene_actors.__delitem__(j) for j in reversed(empty)]; m.scene_actors.extend(new); print(f'  {n} far pictures and birches are whole trees now, in {len(new)} groups')
    L = np.load('C:/Data/spaghetti-nz-2/lamps.npy'); L = np.c_[L[:, 0], L[:, 2], -L[:, 1]]; c = np.floor(L[:, [0, 2]] / 150).astype(int)       # in groups of 150 m
    for i, k in enumerate(np.unique(c, axis=0)):
        P = L[(c == k).all(1)]; a = m.scene_actors.add(); a.name = f'tunnel_lamps_{i}'; a.enabled = True; a.tags.append('InstancedLight'); a.guid = 7400000000000000000 + i; t = a.transform; t.position.x = t.rotation.x = 0.; t.scale.x = t.scale.y = t.scale.z = 1.; b = a.bounds; b.bounds_min.x, b.bounds_min.y, b.bounds_max.x, b.bounds_max.y = P[:, 0].min() - 16, P[:, 2].min() - 16, P[:, 0].max() + 16, P[:, 2].max() + 16; b.active_distance = 420.
        q = a.actor.instanced_light; q.max_distance, q.fade_distance = 380., 60.; l = q.light; l.color.x, l.color.y, l.color.z = LAMP['color']; l.intensity, l.radius, l.specular_scale, l.falloff_exponent = LAMP['intensity'], LAMP['radius'], .4, 1.; q.instance_set.positions[:] = P.ravel().tolist(); q.instance_set.rotations[:] = [0.] * P.size; q.instance_set.scales[:] = [1.] * P.size
    print(f'  {len(L)} tunnel lamps')
    i = [a.actor.track_info.sceneInfo.coordinates for a in m.scene_actors if a.actor.HasField('track_info')][0]; lon = i.longitude; b = m.SerializeToString(); t = (KEEP / 'track_decl.json').read_text(encoding='utf8'); k = 0
    for f in ('<f', '<d'):
        o, w = struct.pack(f, lon), struct.pack(f, lon - SUN_BACK); k += b.count(o); b = b.replace(o, w); t = t.replace(o.hex(), w.hex())
    (R / f'{ID}.scene').write_bytes(b); (R / 'ui/track_decl.json').write_text(t.replace(repr(round(lon, 6)), repr(round(lon - SUN_BACK, 6))), encoding='utf8'); print(f'  haze from {HAZE:.0f} m; sun: longitude {lon:.3f} -> {lon - SUN_BACK:.3f}, in {k} places')


if __name__ == '__main__':
    if 'fresh' in sys.argv or not KEEP.exists(): snapshot()
    pigment(materials()); scene(); print('look set')
