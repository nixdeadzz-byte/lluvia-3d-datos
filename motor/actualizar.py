"""Actualiza los datos de "Lluvias 3D Peru": satelite GOES-19 (NOAA) y pronostico ECMWF Open Data.
Uso: python3 actualizar.py CARPETA   (CARPETA contiene peru.json y calib.json)
Escribe en CARPETA: nubes.json, pronostico.json, viento.json, estado.json. Se puede repetir: retoma lo ya descargado."""
import sys, os, io, re, json, gzip, base64, time, random, pickle, urllib.request, urllib.parse, urllib.error
import concurrent.futures as cf
from threading import Lock
import numpy as np, pandas as pd, h5py, pyproj, cv2, eccodes as ec
from scipy.ndimage import uniform_filter, gaussian_filter, map_coordinates

D = os.path.abspath(sys.argv[1]); TMP = os.path.join(D, 'tmp'); os.makedirs(TMP, exist_ok=True)
GOES = 'https://noaa-goes19.s3.amazonaws.com/'; ECM = 'https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/'
NOW = pd.Timestamp.now('UTC').tz_localize(None); HOY = (NOW - pd.Timedelta(hours=5)).floor('D') + pd.Timedelta(hours=5); hl = Lock()
ESP = 'https://storage.googleapis.com/ecmwf-open-data/'
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def get(u, rng=None, t=120, n=40):
    for q in range(n):
        # si el servidor de ECMWF se satura, se alterna con su copia oficial en Google Cloud
        esp = q > 2 and q % 2 == 1 and u.startswith(ECM) and '?' not in u
        try: return urllib.request.urlopen(urllib.request.Request(ESP + u[len(ECM):] if esp else u, headers={'Range': rng} if rng else {}), timeout=t).read()
        except (urllib.error.HTTPError, OSError) as e:
            if esp: continue
            if getattr(e, 'code', 503) in (403, 404): raise
            time.sleep(min(6, 1 + .4 * q) + random.random())
    raise RuntimeError('sin respuesta: ' + u)
def ls(b, p, delim=False):
    out, pre, sa = [], [], ''
    while True:
        x = get(f'{b}?list-type=2&prefix={p}&max-keys=1000&start-after={urllib.parse.quote(sa)}' + ('&delimiter=/' if delim else '')).decode()
        k = re.findall(r'<Key>(.*?)</Key>', x); out += k; pre += re.findall(r'<Prefix>(.*?)</Prefix>', x)
        if len(k) < 1000: return out, pre
        sa = k[-1]
z64 = lambda a: base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 9)).decode()
unz = lambda s, t='u1': np.frombuffer(gzip.decompress(base64.b64decode(s)), t)
def dump(n, rows):
    f = os.path.join(D, n); open(f + '.tmp', 'w').write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) for r in rows) + '\n]\n'); os.replace(f + '.tmp', f)

P = json.load(open(os.path.join(D, 'peru.json')))[0]; ny, nx, S0, NM = P['ny'], P['nx'], P['step'], P['names']
DI = unz(P['dep']).reshape(ny, nx).astype(int); PE = DI > 0; TER = unz(P['ter'], '<u2').reshape(ny, nx).astype(float); MASK = unz(P['mask']).reshape(ny, nx) > 4
GX, GY = np.meshgrid(P['lon0'] + (np.arange(nx) + .5) * S0, P['lat0'] - (np.arange(ny) + .5) * S0); AC = (S0 * 111.32) ** 2 * np.cos(np.deg2rad(GY))
def rbyte(r): return (np.where(r < .1, 0, 1 + np.round(254 * np.log(np.clip(r, .1, 100) / .1) / np.log(1000))) * MASK).astype('u1')
def frame(t, r, h, d, f):
    j = np.where(PE, r, 0).argmax()
    return dict(t=t.isoformat() + 'Z', r=z64(rbyte(r)), h=z64((np.clip(np.round(h / .1), 0, 200) * MASK).astype('u1')), d=z64((np.round(d * 31) * 8 * MASK).astype('u1')), f=z64(f),
                a=int((AC * (r >= 1))[PE].sum()), m=round(float(r[PE].max()), 1), p=[round(float(GX.ravel()[j]), 2), round(float(GY.ravel()[j]), 2)])

# ajuste del pronostico al patron del satelite (cuantiles por zona: costa, sierra, selva) y mezcla de las primeras horas
ZO = np.full((ny, nx), 2)
for _j in range(ny):
    _w = np.flatnonzero(TER[_j] > 1500)
    if len(_w): ZO[_j, :_w[0]] = 0
ZO[TER > 1500] = 1; OBS = {}
def ajusta(r):
    o = np.zeros_like(r, float)
    for z, q in enumerate(K['aj']): g = ZO == z; o[g] = np.interp(r[g], q['m'], q['s']) * q['k']
    return np.clip(o, .3 * r, 2.2 * r)  # sin borrar la lluvia debil ni inventar extremos
# ---------------- satelite ----------------
K = json.load(open(os.path.join(D, 'calib.json'))); LUT = unz(K['lut'], '<f4').reshape(K['shape']); ED = [np.array(e, float) for e in K['edges']]
H = 35786023.; px, py = pyproj.Proj(proj='geos', h=H, lon_0=-75., sweep='x', a=6378137., b=6356752.31414)(GX, GY); px, py = px / H, py / H
def at(v, n, d): return float(np.ravel(v.attrs.get(n, d))[0])
def read(b, var):
    with hl, h5py.File(io.BytesIO(b), 'r') as f:
        sc = lambda n: f[n][()].astype('f8') * at(f[n], 'scale_factor', 1) + at(f[n], 'add_offset', 0)
        assert abs(at(f['goes_imager_projection'], 'longitude_of_projection_origin', 0) + 75) < 1e-6
        x, y = sc('x'), sc('y'); i = np.rint((px - x[0]) / (x[1] - x[0])).astype(int); j = np.rint((py - y[0]) / (y[1] - y[0])).astype(int); v = f[var]
        raw = v[j.min():j.max() + 1, i.min():i.max() + 1]; fill = np.ravel(v.attrs['_FillValue'])[0]
        if '_Unsigned' in v.attrs and raw.dtype.kind == 'i': raw = raw.view(raw.dtype.str.replace('i', 'u')); fill = np.array(fill).astype(raw.dtype)
        r = raw[j - j.min(), i - i.min()]; o = (r * at(v, 'scale_factor', 1) + at(v, 'add_offset', 0)).astype('f4'); o[r == fill] = np.nan; return o
def scene(t):
    fn = os.path.join(TMP, t.strftime('g%Y%m%d%H%M.npz'))
    if os.path.exists(fn): return t, dict(np.load(fn))
    o = {}
    for n, prod, ch, var in [('b08', 'ABI-L2-CMIPF', 'C08', 'CMI'), ('b13', 'ABI-L2-CMIPF', 'C13', 'CMI'), ('b15', 'ABI-L2-CMIPF', 'C15', 'CMI'), ('ht', 'ABI-L2-ACHA2KMF', '', 'HT')]:
        k = [a for a in ls(GOES, f'{prod}/{t.year}/{t.dayofyear:03d}/{t.hour:02d}/OR_{prod}-M6{ch}_G19')[0] if re.search(r'_s\d{9}(\d\d)', a).group(1)[0] == str(t.minute // 10)]
        if not k: return t, None
        o[n] = read(get(GOES + k[0]), var)
    np.savez(fn, **o); return t, o
def rain(o):
    T = o['b13']; sm = cv2.resize(uniform_filter(T[::2, ::2], 9), (nx, ny), interpolation=cv2.INTER_LINEAR); S = T - o['b15']
    ix = tuple(np.clip(np.digitize(np.nan_to_num(v, nan=1e3), e) - 1, 0, len(e) - 2) for v, e in zip((T, o['b08'] - T, S, T - sm), ED))
    return gaussian_filter(LUT[ix].astype(float), .7), S
def flashes(k):
    try:
        with hl, h5py.File(io.BytesIO(get(GOES + k, n=6)), 'r') as f:
            la, lo = f['flash_lat'][()], f['flash_lon'][()]; q = f['flash_time_offset_of_first_event']; r = q[()]
            r = r * 1. if r.dtype.kind == 'f' else r.view('u2') * at(q, 'scale_factor', 1) + at(q, 'add_offset', 0)
        b = pd.to_datetime(re.search(r'_s(\d{13})', k).group(1), format='%Y%j%H%M%S'); i = np.floor((lo - P['lon0']) / S0).astype(int); j = np.floor((P['lat0'] - la) / S0).astype(int)
        return [(b + pd.Timedelta(seconds=float(r[a])), float(lo[a]), float(la[a])) for a in range(len(la)) if 0 <= i[a] < nx and 0 <= j[a] < ny and PE[j[a], i[a]]]
    except Exception as e: log('rayos', k[-40:], repr(e)[:80]); return []
def satellite():
    end = NOW.floor('10min'); ini = min(HOY, end - pd.Timedelta(minutes=390)); hh = (end - ini).total_seconds() / 3600; paso = pd.Timedelta(minutes=10 if hh <= 9 else 20 if hh <= 18 else 30); PF = {}  # desde la medianoche de Lima
    with cf.ThreadPoolExecutor(4) as ex:
        for t, o in ex.map(scene, pd.date_range(end - paso * int(np.ceil((end - ini) / paso)), end, freq=paso)):
            if o is not None: PF[t] = o
    ts = sorted(PF); assert len(ts) >= 25, f'solo {len(ts)} imagenes de satelite'
    keys = []
    for h in pd.date_range(ts[0].floor('h'), ts[-1] + pd.Timedelta(minutes=10), freq='h'): keys += ls(GOES, f'GLM-L2-LCFA/{h.year}/{h.dayofyear:03d}/{h.hour:02d}/')[0]
    with cf.ThreadPoolExecutor(12) as ex: FL = [a for r in ex.map(flashes, keys) for a in r]
    g8 = [np.clip((300 - np.nan_to_num(PF[t]['b13'], nan=300)) / 110 * 255, 0, 255).astype('u1') for t in ts]
    FW = [cv2.GaussianBlur(cv2.calcOpticalFlowFarneback(a, b, None, .5, 4, 25, 3, 7, 1.5, 0), (0, 0), 6) for a, b in zip(g8, g8[1:])]; FW.append(FW[-1]); rows = []
    for t, t2, F in zip(ts, ts[1:] + [ts[-1] + paso], FW):
        r, S = rain(PF[t]); h = np.nan_to_num(PF[t]['ht']) / 1e3; h = np.where(h * 1e3 > TER + 300, h, 0); d = np.where(h > 0, np.clip(1.15 - np.maximum(np.nan_to_num(S), 0) / 5, .15, 1), 0)
        if t >= ts[-1] - pd.Timedelta(minutes=45): OBS.setdefault('L', []).append((r, h, d)); OBS['t'] = t
        q = frame(t, np.where(r < .1, 0, r), h, d, np.clip(np.round(cv2.resize(F, (33, 47), interpolation=cv2.INTER_AREA) * 8), -127, 127).astype('i1'))
        q['l'] = [[round((a - t) / (t2 - t), 3), round(x, 2), round(y, 2)] for a, x, y in FL if t <= a < t2]; rows.append(q)
    dump('nubes.json', rows); log('satelite', len(rows), 'imagenes', rows[0]['t'], rows[-1]['t'], 'destellos', sum(len(q['l']) for q in rows), 'max', max(q['m'] for q in rows)); return ts

# ---------------- pronostico ----------------
LA, LO = np.arange(1, -19.55, -.1).round(2), np.arange(-82.4, -67.55, .1).round(2); CC = [(1 - GY) / .1, (GX + 82.4) / .1]; VAR = ('tp', 'lcc', 'mcc', 'hcc', 'ttr')
def up(a): return map_coordinates(a, CC, order=1, mode='nearest')
def dec(b):
    h = ec.codes_new_from_message(b); ni, nj, la0, lo0, dx = [ec.codes_get(h, k) for k in ('Ni', 'Nj', 'latitudeOfFirstGridPointInDegrees', 'longitudeOfFirstGridPointInDegrees', 'iDirectionIncrementInDegrees')]
    v = ec.codes_get_values(h).reshape(nj, ni); ec.codes_release(h); return v[np.ix_(np.rint((la0 - LA) / dx).astype(int), np.rint(((LO - lo0) % 360) / dx).astype(int) % ni)].astype(float)
def forecast():
    for k in range(5):
        b = NOW.floor('12h') - pd.Timedelta(hours=12 * k); first = 6 if b.hour == 0 else 18; last = first + 168; pre = f'{b:%Y%m%d}/{b:%H}z/ifs/0p1/oper/'
        if any(a.endswith(f'-{last}h-oper-fc-sfc.index') for a in ls(ECM, pre)[0]): break
    else: raise RuntimeError('sin corrida ECMWF completa')
    log('corrida ECMWF', b); url = f'{ECM}{pre}{b:%Y%m%d%H}0000-'; steps = list(range(first - 6, 145, 3)) + list(range(150, last + 1, 6)); fn = os.path.join(TMP, f'ec{b:%Y%m%d%H}.pkl'); F = pickle.load(open(fn, 'rb')) if os.path.exists(fn) else {}
    def step(s):
        need = [p for p in VAR if (s, p) not in F]
        if s == 0:
            for p in VAR: F[(0, p)] = np.zeros((len(LA), len(LO)))
            need = [p for p in need if p not in ('tp', 'ttr')]
        if need:
            for l in [json.loads(q) for q in get(f'{url}{s}h-oper-fc-sfc.index').decode().splitlines()]:
                if l['param'] in need: F[(s, l['param'])] = dec(get(f'{url}{s}h-oper-fc-sfc.grib2', f"bytes={l['_offset']}-{l['_offset'] + l['_length'] - 1}"))
    ws = list(range(0, first - 6, 3)) + steps
    def wind(s):
        for part, pars, lev in (('sfc', ('10u', '10v'), None), ('pl', ('u', 'v'), '250')):
            if all((s, p) in F for p in pars): continue
            for l in [json.loads(q) for q in get(f'{url}{s}h-oper-fc-{part}.index').decode().splitlines()]:
                if l['param'] in pars and (lev is None or str(l.get('levelist')) == lev): F[(s, l['param'])] = dec(get(f'{url}{s}h-oper-fc-{part}.grib2', f"bytes={l['_offset']}-{l['_offset'] + l['_length'] - 1}"))
    try:
        with cf.ThreadPoolExecutor(3) as ex: list(ex.map(step, steps)); list(ex.map(wind, ws))
    finally: pickle.dump(dict(F), open(fn, 'wb'))
    q8 = lambda a, k, m: np.clip(np.round(a[::m, ::m] * k), -127, 127).astype('i1'); W = []
    for s in ws:
        t = b + pd.Timedelta(hours=s)
        if t < min(NOW - pd.Timedelta(hours=11), HOY - pd.Timedelta(hours=3)): continue
        W.append(dict(t=t.isoformat() + 'Z', s=z64(np.stack([q8(F[(s, '10u')], 4, 2), q8(F[(s, '10v')], 4, 2)], -1)), a=z64(np.stack([q8(F[(s, 'u')], 1, 4), q8(F[(s, 'v')], 1, 4)], -1))))
    dump('viento.json', W); log('viento', len(W), W[0]['t'], W[-1]['t'], 'max m/s', round(max(float(np.hypot(F[(s, '10u')], F[(s, '10v')]).max()) for s in ws), 1), round(max(float(np.hypot(F[(s, 'u')], F[(s, 'v')]).max()) for s in ws), 1))
    g = lambda s, p: F[(s, p)]; rows = []; gk = TER / 1000; ob = [np.mean([o[k] for o in OBS['L']], 0) for k in range(3)] if OBS else None
    for a, s in zip(steps, steps[1:]):
        hr = s - a; t = b + pd.Timedelta(hours=(s + a) / 2)
        if b + pd.Timedelta(hours=s) <= NOW - pd.Timedelta(hours=1): continue
        r = np.clip(up(g(s, 'tp') - g(a, 'tp')), 0, None) * 1000 / hr; lc, mc, hc = [(up(g(s, p) + g(a, p)) / 2).clip(0, 1) for p in ('lcc', 'mcc', 'hcc')]; olr = -up(g(s, 'ttr') - g(a, 'ttr')) / (3600 * hr)
        top = np.where(hc > .35, np.interp(olr, [90, 130, 180, 240, 290], [16.5, 14.5, 12, 9.5, 8]), np.where(mc > .35, np.maximum(6, gk + 1.5), np.where(lc > .35, gk + 1.6, 0))); top = np.where((r > .5) & (top < gk + 3), np.maximum(top, gk + 3.5), top)
        d = np.clip(np.maximum.reduce([hc * np.interp(olr, [130, 250], [1, .35]), mc * .9, lc * .9]), 0, 1); d = np.where(top > 0, np.maximum(d, .15), 0)
        r = ajusta(r); top = gaussian_filter(top, 1.2); w = float(np.interp((t - OBS['t']).total_seconds() / 3600, [1.5, 4.5, 7.5], [.9, .5, 0])) if ob else 0
        if w > 0: r = w * gaussian_filter(ob[0], 1.5 + 1.5 * (w < .8)) + (1 - w) * r; top = w * ob[1] + (1 - w) * top; d = w * ob[2] + (1 - w) * d
        q = frame(t, r, top, d, np.zeros((47, 33, 2), 'i1')); q['hr'] = hr; rows.append(q)
    E = list(range(first, last + 1, 24)); DAY = [1000 * (g(y, 'tp') - g(x, 'tp')) for x, y in zip(E, E[1:])]; pt = lambda A, lo, la: float(map_coordinates(A, [[(1 - la) / .1], [(lo + 82.4) / .1]], order=1)[0]); T = []
    for n, dp, lo, la in K['cities']:
        v = [max(0, pt(A, lo, la)) for A in DAY]; assert max(v) < 1500, 'valor imposible'; T.append([n, dp, [round(x, 1) for x in v], round(sum(v), 1)])
    T.sort(key=lambda q: -q[3]); dump('pronostico.json', rows); log('pronostico', len(rows), 'cuadros', rows[0]['t'], rows[-1]['t'], 'primeras', [(q[0], q[3]) for q in T[:3]])
    return b, b + pd.Timedelta(hours=first), T

if __name__ == '__main__':
    ts = satellite(); b, d0, T = forecast()
    dump('estado.json', [dict(hecho=NOW.strftime('%Y-%m-%dT%H:%MZ'), corrida=b.strftime('%Y-%m-%dT%H:%MZ'), dia0=(d0 - pd.Timedelta(hours=1)).strftime('%Y-%m-%dT%H:%MZ'), ciudades=T)])
    for n in ('nubes.json', 'pronostico.json', 'viento.json', 'estado.json'): q = json.load(open(os.path.join(D, n))); log(n, len(q), round(os.path.getsize(os.path.join(D, n)) / 1e6, 2), 'MB')
    print('LISTO')
