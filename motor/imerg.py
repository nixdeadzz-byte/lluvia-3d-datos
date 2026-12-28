"""Lluvia estimada por satelite, NASA GPM IMERG Early V07 (media hora, 0.1 grados). Usuario de Earthdata en EARTHDATA_USER y EARTHDATA_PASS.
tramo(t0, t1) da los milimetros caidos entre dos horas UTC en la malla 721 x 1440 (NaN donde no hay dato), o None si falta alguna media hora."""
import os, re, io, functools
import numpy as np, pandas as pd, cv2, h5py, requests
BASE = 'https://gpm1.gesdisc.eosdis.nasa.gov/data/GPM_L3/GPM_3IMERGHHE.07/'; URS = 'urs.earthdata.nasa.gov'
class Ses(requests.Session):
    # la clave solo viaja al servidor de acceso de la NASA
    def rebuild_auth(self, req, resp):
        req.headers.pop('Authorization', None)
        if requests.utils.urlparse(req.url).hostname == URS and req.url.startswith('https://'): req.prepare_auth((os.environ['EARTHDATA_USER'], os.environ['EARTHDATA_PASS']))
ses = Ses(); ses.trust_env = True
hay = lambda: bool(os.environ.get('EARTHDATA_USER') and os.environ.get('EARTHDATA_PASS'))
def pide(u):
    e = ''
    for _ in range(3):
        try:
            r = ses.get(u, timeout=90)
            if r.status_code == 200: return r
            e = r.status_code
            if e in (401, 403, 404): break
        except requests.RequestException as x: e = type(x).__name__
    raise IOError(f'IMERG {e}')
@functools.lru_cache(None)
def dia(d):
    try: h = pide(f'{BASE}{d:%Y}/{d.dayofyear:03d}/').text
    except IOError as e:
        if '404' in str(e): return {}
        raise
    return {m[2]: m[1] for m in re.finditer(r'"(3B-HHR-E\.MS\.MRG\.3IMERG\.\d{8}-S(\d{4})\d\d-E\d{6}\.\d{4}\.V\w+\.HDF5)"', h)}
def malla(b):
    with h5py.File(io.BytesIO(b), 'r') as f:
        g = f['Grid']; v = g['precipitation'][0].T.astype('f4'); la = g['lat'][:]; assert v.shape == (1800, 3600) and abs(g['lon'][0] + 179.95) < .01
    v = v[::-1] if la[0] < la[-1] else v; ok = v >= 0; v = np.where(ok, v, 0)
    # promedio de 0.3 grados alrededor de cada punto de la malla de 0.25, con vuelta en la linea de fecha
    w = lambda a: cv2.blur(np.pad(np.pad(a, ((0, 0), (2, 2)), 'wrap'), ((2, 2), (0, 0)), 'edge'), (3, 3)); y, x = np.mgrid[0:721, 0:1440].astype('f4'); mx, my = x * 2.5 - .5 + 2, y * 2.5 - .5 + 2
    s, n = [cv2.remap(w(a.astype('f4')), mx, my, cv2.INTER_LINEAR) for a in (v, ok)]; return np.where(n > .5, s / np.maximum(n, .01), np.nan).astype('f4')
@functools.lru_cache(8)
def media(t):
    n = dia(t.normalize()).get(f'{t:%H%M}'); return None if n is None else malla(pide(f'{BASE}{t:%Y}/{t.dayofyear:03d}/{n}').content)
def tramo(t0, t1):
    if not hay(): return None
    s = 0
    for t in pd.date_range(t0, t1, freq='30min', inclusive='left'):
        q = media(t)
        if q is None: return None
        s = s + q * .5
    return s
