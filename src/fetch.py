"""Survey data for the junction, resumable: python src/fetch.py. Free, CC BY 4.0 (LINZ, Auckland Council, Regional Software Holdings Limited).
Laser points and 1 m heights whole; aerial photos at 15 cm (their first overview), which keeps the lot under 2 GB."""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MULTIPLEX='YES', GDAL_HTTP_MAX_RETRY='5', GDAL_HTTP_RETRY_DELAY='2', GDAL_NUM_THREADS='1')
import rasterio
from pyproj import Transformer
from paths import DATA
ROWS = ['AS', 'AT', 'AU', 'AV', 'AW', 'AX', 'AY', 'AZ', 'BA', 'BB']; MARGIN = 150
SRC = {'laz': ('https://opentopography.s3.sdsc.edu/pc-bulk/NZ24_Auckland/CL2_{}_2024_1000_{}.laz', 480, 720),
       'dem': ('https://nz-elevation.s3-ap-southeast-2.amazonaws.com/auckland/auckland-part-1_2024/dem_1m/2193/{}_10000_{}.tiff', 4800, 7200),
       'photo': ('https://nz-imagery.s3-ap-southeast-2.amazonaws.com/auckland/auckland_2024_0.075m/rgb/2193/{}_1000_{}.tiff', 480, 720)}


def tile(x, y, w, h):
    r, c = int((6234000 - y) // 36000), int((x - 1492000) // 24000)
    return f'{ROWS[r]}{21 + c}', f'{int((6234000 - r * 36000 - y) // h) + 1:02d}{int((x - 1492000 - c * 24000) // w) + 1:02d}'


def whole(url, p):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=60) as r, open(p, 'wb') as f:
        while b := r.read(1 << 20): f.write(b)
        assert f.tell() == int(r.headers['Content-Length']), 'short read'


def half(url, p):
    with rasterio.open('/vsicurl/' + url, OVERVIEW_LEVEL=0) as s:
        a = s.read([1, 2, 3]); m = dict(driver='GTiff', width=s.width, height=s.height, count=3, dtype='uint8', crs=s.crs, transform=s.transform, compress='JPEG', photometric='YCBCR', jpeg_quality=92, tiled=True)
        with rasterio.open(p, 'w', **m) as d: d.write(a)


def get(job):
    kind, url = job; p = DATA / kind / url.split('/')[-1]; p.parent.mkdir(exist_ok=True)
    if p.exists(): return p.stat().st_size
    t = p.with_suffix('.part')
    for n in range(5):
        try: (half if kind == 'photo' else whole)(url, t); t.replace(p); print(p.name, p.stat().st_size >> 20, 'MB', flush=True); return p.stat().st_size
        except Exception as e: print(p.name, repr(e)[:200], flush=True); time.sleep(2 ** n)
    print('FAILED', p.name, flush=True); return 0


if __name__ == '__main__':
    T = Transformer.from_crs(4326, 2193, always_xy=True); W = json.load(open(DATA / 'osm/roads.json', encoding='utf8'))['elements']
    P = [T.transform(q['lon'], q['lat']) for w in W if w['tags'].get('highway') in ('motorway', 'motorway_link') for q in w['geometry']]
    J = [(k, u.format(*t)) for k, (u, w, h) in SRC.items() for t in sorted({tile(x + i, y + j, w, h) for x, y in P for i in (-MARGIN, 0, MARGIN) for j in (-MARGIN, 0, MARGIN)})]
    with ThreadPoolExecutor(6) as ex: s = list(ex.map(get, J))
    print(len(J), 'files', round(sum(s) / 1e9, 2), 'GB', s.count(0), 'failed')
