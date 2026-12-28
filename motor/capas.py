"""Capas de GOES-19 para "Lluvias 3D Peru". Uso: python3 capas.py CARPETA   (despues de actualizar.py, misma carpeta)
Escribe capas.json (indice y vientos) y capa_XX.json (una por capa). Se puede repetir: retoma lo ya hecho."""
import sys, os, io, re, json, zlib, time, concurrent.futures as cf
import numpy as np, pandas as pd, h5py, pyproj, cv2
sys.path.insert(0, os.path.abspath(sys.argv[1])); import actualizar as A
D, TMP, G, NOW, log = A.D, A.TMP, A.GOES, A.NOW, A.log; ny, nx = A.ny, A.nx
def at(v, n, d): return float(np.ravel(v.attrs.get(n, d))[0])
def dec(f, name, sel=None):
    """Lee una variable de cualquier resolucion en la malla del Peru (vecino mas cercano)."""
    sc = lambda n: f[n][()].astype('f8') * at(f[n], 'scale_factor', 1) + at(f[n], 'add_offset', 0)
    x, y = sc('x'), sc('y'); i = np.rint((A.px - x[0]) / (x[1] - x[0])).astype(int); j = np.rint((A.py - y[0]) / (y[1] - y[0])).astype(int); v = f[name]
    raw = v[j.min():j.max() + 1, i.min():i.max() + 1]; fill = np.ravel(v.attrs['_FillValue'])[0] if '_FillValue' in v.attrs else None
    if '_Unsigned' in v.attrs and raw.dtype.kind == 'i': raw = raw.view(raw.dtype.str.replace('i', 'u')) if raw.dtype.itemsize > 1 else raw.view('u1'); fill = None if fill is None else np.array(fill).astype(raw.dtype)
    r = raw[j - j.min(), i - i.min()]; o = r.astype('f4') * at(v, 'scale_factor', 1) + at(v, 'add_offset', 0)
    if fill is not None: o[r == fill] = np.nan
    return o
def key(p, t, ch=''):
    k = [a for a in A.ls(G, f'{p}/{t.year}/{t.dayofyear:03d}/{t.hour:02d}/OR_{p}-M6{ch}_G19')[0]]; k = [a for a in k if re.search(r'_s\d{9}(\d\d)', a)[1][0] == str(t.minute // 10)] or k[:1]; return k[0] if k else None
def field(p, t, names, ch=''):
    fn = os.path.join(TMP, f'{p}{ch}{t:%Y%m%d%H%M}.npz')
    if os.path.exists(fn): return dict(np.load(fn))
    k = key(p, t, ch)
    if not k: return None
    b = A.get(G + k)
    with A.hl, h5py.File(io.BytesIO(b), 'r') as f: o = {n: dec(f, n) for n in names}
    np.savez_compressed(fn, **o); return o
ex = cf.ThreadPoolExecutor(5)
def series(p, T, names, ch=''): return [(t, o) for t, o in zip(T, ex.map(lambda t: field(p, t, names, ch), T)) if o]
def recent(S, f):
    """Compuesto: en cada punto, el valor valido mas reciente."""
    out = np.full((ny, nx), np.nan, 'f4')
    for t, o in sorted(S, key=lambda q: q[0]): v = f(o); m = np.isfinite(v); out[m] = v[m]
    return out
C = []
def put(cod, grupo, nombre, unidad, lo, hi, desc, frames, pal, cat=None, nota='', dec_=0):
    F = []
    for t, v in frames:
        q = np.where(np.isfinite(v), 1 + np.round(np.clip((v - lo) / (hi - lo), 0, 1) * 254), 0).astype('u1'); F.append(dict(t=t if isinstance(t, str) else t.isoformat() + 'Z', v=A.z64(q)))
    v = np.concatenate([f[1][np.isfinite(f[1])].ravel() for f in frames]) if frames else np.array([]); cob = round(float(np.mean([np.isfinite(f[1])[A.PE].mean() for f in frames])) * 100) if frames else 0
    if len(v) < 60: log('SIN DATOS SUFICIENTES', cod, len(v)); return
    A.dump(f'capa_{cod}.json', F); C.append(dict(id=cod, g=grupo, n=nombre, u=unidad, lo=lo, hi=hi, d=desc, pal=pal, cat=cat, nota=nota, dec=dec_, cob=cob, t=[f['t'] for f in F])); log(cod, nombre, len(F), 'cuadros, min/med/max', *np.round(np.percentile(v, [0, 50, 100]), 1), 'cobertura %', cob)
hh = NOW.floor('h') - pd.Timedelta(hours=1 if NOW.minute < 25 else 0); ini = min(A.HOY, hh - pd.Timedelta(hours=6)); H7 = list(pd.date_range(hh, ini, freq='-1h' if hh - ini <= pd.Timedelta(hours=10) else '-2h'))[::-1]; H24 = list(pd.date_range(hh - pd.Timedelta(hours=24), hh, freq='h')); H13 = list(pd.date_range(H7[0] - pd.Timedelta(hours=6), hh, freq='h'))
noon = NOW.floor('D') + pd.Timedelta(hours=18); noon = noon if noon < NOW - pd.Timedelta(minutes=30) else noon - pd.Timedelta(days=1); K = -273.15
def main():
    S = series('ABI-L2-CMIPF', H7, ['CMI'], 'C13'); put('ir', 'Nubes', 'Imagen infrarroja', '°C', -80, 40, 'Temperatura que ve el satélite, de día y de noche. Lo más frío es nube alta.', [(t, o['CMI'] + K) for t, o in S], 'ir')
    S = series('ABI-L2-ACHTF', H7, ['TEMP']); put('ct', 'Nubes', 'Temperatura del tope', '°C', -85, 20, 'Cuanto más fría la cima, más alta y potente la nube.', [(t, o['TEMP'] + K) for t, o in S], 'frio')
    S = series('ABI-L2-ACHA2KMF', H7, ['HT']); put('ch', 'Nubes', 'Altura del tope', 'km', 0, 19, 'Altura de la cima de la nube sobre el nivel del mar.', [(t, o['HT'] / 1000) for t, o in S], 'alt', dec_=1)
    S = series('ABI-L2-ACTPF', H7, ['Phase']); put('fa', 'Nubes', 'Agua o hielo', '', 0, 5, 'De qué está hecha la cima de la nube.', [(t, np.where((o['Phase'] >= 1) & (o['Phase'] <= 4), o['Phase'], np.nan)) for t, o in S], 'cat', [None, ['Agua', '#3f8cff'], ['Agua bajo cero', '#35d0c0'], ['Mezcla', '#ffd23e'], ['Hielo', '#ff5fa8']])
    S = series('ABI-L2-CMIPF', H7, ['CMI'], 'C08'); put('wv', 'Atmósfera', 'Humedad en altura', '°C', -70, -15, 'Vapor de agua entre unos 5 y 10 km. Azul es húmedo; marrón, seco.', [(t, o['CMI'] + K) for t, o in S], 'vapor')
    ok = lambda o, n: np.where(o['DQF_Overall'] == 0, o[n], np.nan); clr = 'Solo se mide donde no hay nubes; se usa el dato más reciente de 6 horas.'
    hor = lambda S, f: [(t, recent([q for q in S if t - pd.Timedelta(hours=6) <= q[0] <= t], f)) for t in H7]  # a cada hora, lo mas reciente de las 6 anteriores
    S = series('ABI-L2-TPWF', H13, ['TPW', 'DQF_Overall']); put('tw', 'Atmósfera', 'Agua en la atmósfera', 'mm', 0, 70, 'Lluvia que caería si se condensara todo el vapor sobre ese punto.', hor(S, lambda o: ok(o, 'TPW')), 'agua', nota=clr)
    S = series('ABI-L2-DSIF', H13, ['KI', 'LI', 'DQF_Overall'])
    put('li', 'Atmósfera', 'Índice de elevación', '°C', -6, 12, 'Bajo cero, el aire tiende a subir y formar tormentas.', hor(S, lambda o: ok(o, 'LI') + (K if np.nanmedian(o['LI']) > 150 else 0)), 'inest', nota=clr)
    put('ki', 'Atmósfera', 'Índice K', '', 0, 45, 'Posibilidad de tormentas. Más de 30 es alta.', hor(S, lambda o: ok(o, 'KI') + (K if np.nanmedian(o['KI']) > 150 else 0)), 'calor', nota=clr)
    obs = json.load(open(os.path.join(D, 'nubes.json'))); un = lambda q: (lambda b: np.where(b > 0, .1 * 1000 ** ((b.astype(float) - 1) / 254), 0))(A.unz(q['r']).reshape(ny, nx))
    # lluvia: suma desde la medianoche de Lima hasta cada momento
    obs = [q for q in obs if pd.Timestamp(q['t'].replace('Z', '')) >= A.HOY] or obs; tt = [pd.Timestamp(q['t'].replace('Z', '')) for q in obs]; ph = float(np.median([(b - a).total_seconds() / 3600 for a, b in zip(tt, tt[1:])])) if len(tt) > 1 else 1 / 6
    ac = np.zeros((ny, nx)); fa = []
    for n, q in enumerate(obs):
        ac = ac + un(q) * ph
        if n % 3 == 2 or n == len(obs) - 1: fa.append((q['t'], np.where(ac >= .5, ac, np.nan)))
    put('ra', 'Lluvia', 'Lluvia acumulada', 'mm', 0, 60, 'Suma de la lluvia estimada desde la medianoche hasta la hora elegida.', fa, 'lluvia', nota='Estimada con infrarrojo.')
    def vientos(t):
        fn = os.path.join(TMP, f'dmw{t:%Y%m%d%H}.json')
        if os.path.exists(fn): return t, json.load(open(fn))
        V = []
        for k in [a for p in ('ABI-L2-DMWF', 'ABI-L2-DMWVF') for a in A.ls(G, f'{p}/{t.year}/{t.dayofyear:03d}/{t.hour:02d}/')[0]]:
            b = A.get(G + k)
            with A.hl, h5py.File(io.BytesIO(b), 'r') as f:
                g = lambda n: np.where((q := f[n][()]) == np.ravel(f[n].attrs.get('_FillValue', -999))[0], np.nan, (q.view('u2') if q.dtype == 'i2' and '_Unsigned' in f[n].attrs else q).astype('f8') * at(f[n], 'scale_factor', 1) + at(f[n], 'add_offset', 0))
                la, lo, sp, di, pr, dq = [g(n) for n in ('lat', 'lon', 'wind_speed', 'wind_direction', 'pressure', 'DQF')]
            m = (lo > -81.5) & (lo < -68.5) & (la > -18.5) & (la < .1) & (dq == 0) & (sp < 100); V += [[round(float(a), 2), round(float(b), 2), round(float(s) * 3.6), round(float(d)), round(float(44.3 * (1 - (p / 1013.25) ** .190263)), 1)] for a, b, s, d, p in zip(lo[m], la[m], sp[m], di[m], pr[m])]
        json.dump(V, open(fn, 'w')); return t, V
    VH = [(t, V) for t, V in ex.map(vientos, H7) if V]; tv, VI = VH[-1] if VH else (None, []); log('vientos medidos', [(t.hour, len(V)) for t, V in VH])
    A.dump('capas.json', [dict(capas=C, vientosT=tv.isoformat() + 'Z' if tv is not None else None, vientosH=[dict(t=t.isoformat() + 'Z', n=len(V), v=V[::max(1, int(np.ceil(len(V) / 1100)))]) for t, V in VH])]); log(len(C), 'capas', round(sum(os.path.getsize(os.path.join(D, q)) for q in os.listdir(D) if q.startswith('capa')) / 1e6, 2), 'MB'); print('LISTO')

if __name__ == '__main__': main()
