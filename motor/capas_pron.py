"""Version prevista (ECMWF) de las capas del satelite para "Lluvias 3D Peru". Uso: python3 capas_pron.py CARPETA   (despues de actualizar.py, misma carpeta)
Escribe capas_p.json (indice) y prev_XX.json (una por capa, a 0.1 grados). Se puede repetir: retoma lo ya descargado."""
import sys, os, re, json, pickle, concurrent.futures as cf
import numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath(sys.argv[1])); import actualizar as A
D, TMP, log, up = A.D, A.TMP, A.log, A.up; TER = A.TER
E = json.load(open(os.path.join(D, 'estado.json')))[0]; ts = lambda s: pd.Timestamp(s.replace('Z', '')); NOW, b, HOY = ts(E['hecho']), ts(E['corrida']), ts(E['dia0'])
first = 6 if b.hour == 0 else 18; last = first + 168; iso = lambda t: t.isoformat() + 'Z'; url = f'{A.ECM}{b:%Y%m%d}/{b:%H}z/ifs/0p1/oper/{b:%Y%m%d%H}0000-'
F = pickle.load(open(os.path.join(TMP, f'ec{b:%Y%m%d%H}.pkl'), 'rb')); ST = sorted({k[0] for k in F if k[1] == 'ttr'})
X = [s for s in ST if s >= first and (s <= first + 48 or (s - first) % 6 == 0)]
SFC = ('tcwv', 'mucape'); PL = [('t', '850'), ('t', '700'), ('t', '500'), ('r', '850'), ('r', '700'), ('r', '300'), ('r', '400')]
fn = os.path.join(TMP, f'ecp{b:%Y%m%d%H}.pkl'); Q = pickle.load(open(fn, 'rb')) if os.path.exists(fn) else {}
def fetch(s):
    for part, want in (('sfc', [(p, None) for p in SFC]), ('pl', PL)):
        need = [w for w in want if (s, *w) not in Q]
        if not need: continue
        for l in [json.loads(q) for q in A.get(f'{url}{s}h-oper-fc-{part}.index').decode().splitlines()]:
            w = (l['param'], l.get('levelist') if part == 'pl' else None); w = (w[0], None if w[1] is None else str(w[1]))
            if w in need: Q[(s, *w)] = A.dec(A.get(f'{url}{s}h-oper-fc-{part}.grib2', f"bytes={l['_offset']}-{l['_offset'] + l['_length'] - 1}")).astype('f4')
C = []
def put(cod, nombre, unidad, lo, hi, desc, frames, pal, cat=None, nota='', dec_=0, dia=0):
    R = []; V = []
    for t, v in frames:
        v = v[::2, ::2]; V.append(v[np.isfinite(v)]); R.append(dict(t=iso(t), v=A.z64(np.where(np.isfinite(v), 1 + np.round(np.clip((v - lo) / (hi - lo), 0, 1) * 254), 0).astype('u1'))))
    V = np.concatenate(V); assert len(V) > 500, cod; A.dump(f'prev_{cod}.json', R); C.append(dict(id=cod, n=nombre, u=unidad, lo=lo, hi=hi, d=desc, pal=pal, cat=cat, nota=nota, dec=dec_, dia=dia))
    log(cod, nombre, len(R), 'cuadros, min/med/max', *np.round(np.percentile(V, [0, 50, 100]), 1), round(os.path.getsize(os.path.join(D, f'prev_{cod}.json')) / 1e6, 2), 'MB')
def main():
    try:
        with cf.ThreadPoolExecutor(4) as ex: list(ex.map(fetch, X))
    finally: pickle.dump(dict(Q), open(fn, 'wb'))
    T = lambda s: b + pd.Timedelta(hours=s); q = lambda s, p, l=None: up(Q[(s, p, l)].astype(float)); XX = [s for s in X if T(s) >= NOW - pd.Timedelta(hours=3)] ; mod = 'Previsto por ECMWF.'
    # nubes: de la radiacion que sale al espacio, media de 3 o 6 horas
    ir, ct, ch, fa, ac, ra = [], [], [], [], [], []
    # la lluvia de las ultimas 24 horas suma lo que midio el satelite y sigue con lo previsto
    ob = json.load(open(os.path.join(D, 'nubes.json'))); to = [ts(o['t']) for o in ob]; un = lambda o: (lambda v: np.where(v > 0, .1 * 1000 ** ((v.astype(float) - 1) / 254), 0))(A.unz(o['r']).reshape(A.ny, A.nx)); ini = [n for n, t in enumerate(to) if t >= HOY]
    for n in ini: ac.append((to[n], un(ob[n]) * ((to[n] - to[n - 1]) if n else (to[1] - to[0])).total_seconds() / 3600))
    uo = to[-1]
    for a, s in zip(ST, ST[1:]):
        if T(s) <= NOW - pd.Timedelta(hours=1): continue
        hr = s - a; t = b + pd.Timedelta(hours=(s + a) / 2); olr = np.clip(-up(F[(s, 'ttr')] - F[(a, 'ttr')]) / (3600 * hr), 60, 340); tf = (olr / 5.67e-8) ** .25; tb = (-1.228 + np.sqrt(1.228 ** 2 - 4 * 1.106e-3 * tf)) / (-2 * 1.106e-3) - 273.15
        cc = [(up(F[(s, p)] + F[(a, p)]) / 2).clip(0, 1) for p in ('lcc', 'mcc', 'hcc')]; nub = np.maximum.reduce(cc) > .5; gk = TER / 1000
        top = np.where(cc[2] > .5, np.interp(olr, [90, 130, 180, 240, 290], [15.1, 13.1, 10.6, 8.1, 6.6]), np.where(cc[1] > .5, np.maximum(6, gk + 1.5), gk + 1.6)); tp = (tb + 27 - 6.3 * np.where(cc[2] > .5, top + 1.4, top)) / 2; k = np.where(nub, tp, np.nan)  # ajustes revisados con GOES-19 el 28-12-2026
        ir.append((t, tb)); ct.append((t, k)); ch.append((t, np.where(nub, top, np.nan))); fa.append((t, np.where(nub, np.where(cc[2] > .5, 4, np.select([tp > 0, tp > -15, tp > -38], [1, 2, 3], 4)), np.nan)))
        w = np.clip((T(s) - max(T(a), uo)) / (T(s) - T(a)), 0, 1)
        if w > 0: ac.append((T(s), np.clip(up(F[(s, 'tp')] - F[(a, 'tp')]), 0, None) * 1000 * w)); r = sum(v for z, v in ac if z > T(s) - pd.Timedelta(hours=24)); ra.append((T(s), np.where(r >= .5, r, np.nan)))
    put('ir', 'Imagen infrarroja', '°C', -80, 40, 'Cómo se vería el infrarrojo, según el calor que el modelo prevé que salga al espacio. Lo más frío es nube alta.', ir, 'ir', nota='Media de 3 o 6 horas, por eso se ve más suave.')
    put('ct', 'Temperatura del tope', '°C', -85, 20, 'Cuanto más fría la cima, más alta y potente la nube.', ct, 'frio', nota='Aproximada: se deduce del calor que saldría al espacio y de la altura de la nube. Suaviza las tormentas pequeñas.')
    put('ch', 'Altura del tope', 'km', 0, 19, 'Altura de la cima de la nube sobre el nivel del mar.', ch, 'alt', dec_=1, nota='Deducida del calor que saldría al espacio; es aproximada.')
    put('fa', 'Agua o hielo', '', 0, 5, 'De qué estaría hecha la cima de la nube.', fa, 'cat', [None, ['Agua', '#3f8cff'], ['Agua bajo cero', '#35d0c0'], ['Mezcla', '#ffd23e'], ['Hielo', '#ff5fa8']], nota='Aproximado: toda nube alta se toma como hielo, y las demás según su temperatura.')
    put('ra', 'Lluvia acumulada', 'mm', 0, 60, 'Suma de la lluvia de las 24 horas anteriores a la hora elegida.', ra, 'lluvia', nota='Hoy suma lo medido desde la medianoche más lo previsto.')
    put('wv', 'Humedad en altura', '%', 0, 100, 'Humedad relativa entre unos 7 y 9 km. Morado y azul es húmedo; marrón, seco.', [(T(s), (q(s, 'r', '300') + q(s, 'r', '400')) / 2) for s in XX], 'vaporp', nota='El satélite la mide de otra forma, en °C; por eso cambia la escala.')
    put('tw', 'Agua en la atmósfera', 'mm', 0, 70, 'Lluvia que caería si se condensara todo el vapor sobre ese punto.', [(T(s), q(s, 'tcwv')) for s in XX], 'agua')
    put('li', 'Energía para tormentas (CAPE)', 'J/kg', 0, 3000, 'Reemplaza al índice de elevación, que el modelo no publica. Más de 1000 permite tormentas; más de 2000, fuertes.', [(T(s), q(s, 'mucape')) for s in XX], 'calor')
    td = lambda t, r: (lambda g: 243.5 * g / (17.67 - g))(np.log(np.clip(r, 1, 100) / 100) + 17.67 * t / (t + 243.5))
    def ki(s): t8, t7, t5 = [q(s, 't', l) - 273.15 for l in ('850', '700', '500')]; return np.where(TER < 1500, t8 - t5 + td(t8, q(s, 'r', '850')) - (t7 - td(t7, q(s, 'r', '700'))), np.nan)
    put('ki', 'Índice K', '', 0, 45, 'Posibilidad de tormentas. Más de 30 es alta.', [(T(s), ki(s)) for s in XX], 'calor', nota='No se calcula sobre los 1500 m de altitud, porque usa aire de niveles más bajos.')
    A.dump('capas_p.json', [dict(corrida=E['corrida'], capas=C)]); log(len(C), 'capas previstas', round(sum(os.path.getsize(os.path.join(D, f'prev_{c["id"]}.json')) for c in C) / 1e6, 2), 'MB'); print('LISTO')
if __name__ == '__main__': main()
