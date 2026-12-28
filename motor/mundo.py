"""Pronostico mundial de ECMWF para "Lluvias 3D". Uso: python3 mundo.py CARPETA   (despues de actualizar.py; necesita mundo_base.json)
Escribe mundo.json (indice, paises y ciudades) y m_XX.json (cuadros en WebP sin perdida). Se puede repetir: retoma lo ya descargado."""
import sys, os, json, base64, pickle, concurrent.futures as cf
import numpy as np, pandas as pd, cv2, eccodes as ec
sys.path.insert(0, os.path.abspath(sys.argv[1])); import actualizar as A, imerg
D, TMP, log = A.D, A.TMP, A.log; B = json.load(open(os.path.join(D, 'mundo_base.json')))[0]
RAS = A.unz(B['ras']).reshape(721, 1440).astype(int); TER = A.unz(B['ter'], '<u2').reshape(361, 720).astype('f4'); NP = len(B['paises'])
ts = lambda s: pd.Timestamp(s.replace('Z', '')); E = json.load(open(os.path.join(D, 'estado.json')))[0]; b, HOY = ts(E['corrida']), ts(E['dia0']); url = f'{A.ECM}{b:%Y%m%d}/{b:%H}z/ifs/0p25/oper/{b:%Y%m%d%H}0000-'
h0 = int((HOY - b).total_seconds() // 3600); s0 = h0 // 3 * 3; d0 = h0 + 1; ST = sorted({s for s in range(s0, d0 + 169, 3) if s <= d0 + 48 or s % 6 == 0}); T = lambda s: b + pd.Timedelta(hours=s); iso = lambda t: t.isoformat() + 'Z'
SFC = ('tp', 'tcc', 'mcc', 'hcc', 'ttr', '10u', '10v', '2t', 'tcwv', 'mucape'); PL = [('u', '250'), ('v', '250'), ('r', '300'), ('r', '400'), ('t', '850'), ('t', '700'), ('t', '500'), ('r', '850'), ('r', '700')]; W = [(p, None) for p in SFC] + PL
os.makedirs(os.path.join(TMP, 'm'), exist_ok=True)
def dec(m):
    h = ec.codes_new_from_message(m); ni, nj, la0, lo0 = [ec.codes_get(h, k) for k in ('Ni', 'Nj', 'latitudeOfFirstGridPointInDegrees', 'longitudeOfFirstGridPointInDegrees')]; v = ec.codes_get_values(h).reshape(nj, ni); ec.codes_release(h)
    assert (ni, nj, la0) == (1440, 721, 90); return np.roll(v, -int(round(((-180 - lo0) % 360) * 4)), 1).astype('f4')
def fetch(s):
    fn = os.path.join(TMP, 'm', f'{b:%Y%m%d%H}_{s}.npz')
    if os.path.exists(fn): return
    idx = [json.loads(q) for q in A.get(f'{url}{s}h-oper-fc.index').decode().splitlines()]; o = {}
    for l in idx:
        k = (l['param'], str(l['levelist']) if l.get('levtype') == 'pl' else None)
        if k in W: v = dec(A.get(f'{url}{s}h-oper-fc.grib2', f"bytes={l['_offset']}-{l['_offset'] + l['_length'] - 1}")); o[k[0] + (k[1] or '')] = v if k[0] == 'tp' or k[0] == '2t' or k[0] in ('10u', '10v') else v[::2, ::2]
    if s == 0: o.setdefault('tp', np.zeros((721, 1440), 'f4')); o.setdefault('ttr', np.zeros((361, 720), 'f4'))
    miss = [p + (l or '') for p, l in W if p + (l or '') not in o]; assert not miss, (s, miss); np.savez(fn[:-4] + '_t.npz', **o); os.replace(fn[:-4] + '_t.npz', fn)
R = {}
def F(s):
    if s not in R:
        if len(R) > 11: R.pop(min(R))
        R[s] = dict(np.load(os.path.join(TMP, 'm', f'{b:%Y%m%d%H}_{s}.npz')))
    return R[s]
wp = lambda a: base64.b64encode(cv2.imencode('.webp', a, [cv2.IMWRITE_WEBP_QUALITY, 101])[1].tobytes()).decode()
def q8(v, lo, hi, st=1): return np.where(np.isfinite(v), 1 + np.round(np.clip((v - lo) / (hi - lo), 0, 1) * 254 / st) * st, 0).clip(0, 255).astype('u1')
def partir():
    # el pronostico del Peru en dos partes: hoy (abre rapido) y el resto de la semana
    P = json.load(open(os.path.join(D, 'pronostico.json'))); n = min(len(P) - 1, sum(ts(q['t']) < HOY + pd.Timedelta(hours=24) for q in P) + 1); A.dump('pron_0.json', P[:n]); A.dump('pron_1.json', P[n:]); log('pronostico del Peru en partes', n, len(P) - n)
SAT = {}
def satelite():
    # lluvia de satelite (IMERG) para los tramos de hoy que ya pasaron; si algo falla, queda la del modelo
    if not imerg.hay(): log('IMERG sin usuario: el mundo usa solo el modelo'); return
    ya = pd.Timestamp.now('UTC').tz_localize(None)
    for a, s in zip(ST, ST[1:]):
        if T(s) > ya: break
        try: m = imerg.tramo(T(a), T(s))
        except Exception as e: log('IMERG no disponible:', e); break
        if m is None: break
        SAT[s] = m
    log('IMERG', len(SAT), 'tramos con satelite')
def main():
    partir(); satelite()
    with cf.ThreadPoolExecutor(5) as ex: list(ex.map(fetch, ST))
    log('mundo', len(ST), 'pasos', ST[0], ST[-1]); O = {k: [] for k in 'll nu vs va te ir ct ch fa ra wv tw li ki'.split()}; add = lambda k, t, a: O[k].append(dict(t=iso(t), v=wp(a)))
    lat = np.cos(np.radians(90 - np.arange(721) * .25))[:, None] * np.ones((1, 1440)); area = np.bincount(RAS.ravel(), lat.ravel(), NP + 1); PA = []; ac = []; ci = B['ciu']; cj = np.array([round((90 - c[2]) * 4) for c in ci]); cx = np.array([round((c[1] + 180) * 4) % 1440 for c in ci]); rc = {}; tc = {}; wc = {}
    for n, s in enumerate(ST):
        f = F(s); t = T(s); t2 = f['2t'] - 273.15; add('te', t, q8(t2[::2, ::2], -60, 55, 2)); tc[s] = t2[cj, cx]; wc[s] = np.hypot(f['10u'], f['10v'])[cj, cx] * 3.6
        uv = lambda u, v, k, m: np.dstack([np.zeros((181, 360), 'u1')] + [np.clip(np.round(cv2.blur(x, (3, 3))[::m, ::m] * k) + 128, 1, 255).astype('u1') for x in (v, u)])
        add('vs', t, uv(f['10u'], f['10v'], 3, 4)); add('va', t, uv(f['u250'], f['v250'], 1.2, 2))
        t5 = f['t500'] - 273.15; t8, t7 = f['t850'] - 273.15, f['t700'] - 273.15; add('wv', t, q8((f['r300'] + f['r400']) / 2, 0, 100, 5)); add('tw', t, q8(f['tcwv'], 0, 70, 2)); add('li', t, q8(f['mucape'], 0, 3000, 3))
        td = lambda x, r: (lambda g: 243.5 * g / (17.67 - g))(np.log(np.clip(r, 1, 100) / 100) + 17.67 * x / (x + 243.5)); add('ki', t, q8(np.where(TER < 1500, t8 - t5 + td(t8, f['r850']) - (t7 - td(t7, f['r700'])), np.nan), 0, 45, 5))
        if not n: continue
        a = ST[n - 1]; g = F(a); hr = s - a; tm = b + pd.Timedelta(hours=(s + a) / 2); mm = np.clip(f['tp'] - g['tp'], 0, None) * 1000; mm = np.where(np.isfinite(SAT[s]), SAT[s], mm) if s in SAT else mm; r = mm / hr; rc[s] = mm[cj, cx]; add('ll', tm, np.where(r < .1, 0, 1 + np.round(254 * np.log(np.clip(r, .1, 100) / .1) / np.log(1000) / 4) * 4).clip(0, 255).astype('u1'))
        mx = np.zeros(NP + 1); np.maximum.at(mx, RAS.ravel(), r.ravel()); sh = np.bincount(RAS.ravel(), (lat * (r >= 1)).ravel(), NP + 1) / np.maximum(area, 1e-9) * 100
        olr = np.clip(-(f['ttr'] - g['ttr']) / (3600 * hr), 60, 340); tf = (olr / 5.67e-8) ** .25; tb = (-1.228 + np.sqrt(1.228 ** 2 - 4 * 1.106e-3 * tf)) / (-2 * 1.106e-3) - 273.15
        hc, mc, cc = [np.clip((f[p] + g[p]) / 2, 0, 1) for p in ('hcc', 'mcc', 'tcc')]; nub = cc > .5; s2 = t2[::2, ::2]; tp = np.where(hc > .5, (tb + np.maximum(t5 - 42, -60)) / 2, np.where(mc > .5, np.minimum(tb, t5 + 15), tb)); top = np.where(hc > .5, np.clip(5.7 + (t5 - tp) / 6.5, 6, 16), np.clip((s2 - tp) / 6.5, np.where(mc > .5, 2.5, .6), np.where(mc > .5, 8, 3))) + np.where(hc > .5, 0, TER / 1000)
        rr = r[::2, ::2]; de = np.clip(np.maximum.reduce([cc - .55 * np.clip(hc - mc, 0, 1) * np.clip((olr - 150) / 100, 0, 1), np.where(rr > .5, .85, 0)]), 0, 1)
        add('nu', tm, np.dstack([np.zeros((361, 720), 'u1'), np.round(np.clip(cv2.blur(top.astype('f4'), (5, 5)), 0, 16)).astype('u1') * 15, np.round(de * 15).astype('u1') * 17]))
        add('ir', tm, q8(tb, -80, 40, 5)); add('ct', tm, q8(np.where(nub, tp, np.nan), -85, 20, 5)); add('ch', tm, q8(np.where(nub, top, np.nan), 0, 19, 6)); add('fa', tm, q8(np.where(nub, np.where(hc > .5, 4, np.select([tp > 0, tp > -15, tp > -38], [1, 2, 3], 4)), np.nan), 0, 5))
        ac.append((s, mm[::2, ::2])); acu = sum(v for z, v in ac if z > s - 24); add('ra', t, q8(np.where(acu >= .5, acu, np.nan), 0, 100, 3))
        jm = np.unravel_index(r.argmax(), r.shape); PA.append(dict(s=int(s in SAT), q=[round(jm[1] * .25 - 180, 2), round(90 - jm[0] * .25, 2)], t=iso(tm), m=[round(float(v), 1) for v in mx[1:]], p=[int(round(v)) for v in sh[1:]], a=round(float((lat * (r >= 1)).sum() / lat.sum() * 100), 1), x=round(float(r.max()), 1), w=round(float(np.hypot(f['10u'], f['10v']).max() * 3.6)), h=round(float(t2.max())), c=round(float(t2.min()))))
    CI = []; dia = {k: [] for k in 'rxnv'}
    for i in range(7):
        L = [s for s in ST if d0 + 24 * i < s <= d0 + 24 * (i + 1)]; M = [s for s in ST if d0 + 24 * i <= s <= d0 + 24 * (i + 1)]; g = [F(s) for s in M]; h = lambda a: a[::2, ::2]; tq = lambda a: np.round(np.clip(h(a), -75, 60) + 80).astype('u1')
        x = h(np.max([q['2t'] for q in g], 0) - 273.15); mm = np.clip(h(g[-1]['tp'] - g[0]['tp']), 0, None) * 1000 + sum((h(np.where(np.isfinite(SAT[s]), SAT[s] - np.clip(F(s)['tp'] - F(ST[ST.index(s) - 1])['tp'], 0, None) * 1000, 0)) for s in L if s in SAT), 0); dia['r'].append(wp(np.where(mm < .1, 0, 1 + np.round(254 * np.log(np.clip(mm, .1, 1000) / .1) / np.log(1e4) / 3) * 3).clip(0, 255).astype('u1'))); dia['x'].append(wp(np.round(np.clip(x, -75, 60) + 80).astype('u1'))); dia['n'].append(wp(tq(np.min([q['2t'] for q in g], 0) - 273.15))); dia['v'].append(wp(np.round(np.clip(h(np.max([np.hypot(q['10u'], q['10v']) for q in g], 0)) * 3.6, 0, 250)).astype('u1'))); del g
        CI.append([sum(rc[s] for s in L), np.max([tc[s] for s in M], 0), np.min([tc[s] for s in M], 0), np.max([wc[s] for s in M], 0)])
    CI = np.array(CI); assert np.isfinite(CI).all() and CI[:, 0].max() < 1500 and -90 < CI[:, 2].min() and CI[:, 1].max() < 60
    # las capas principales van en dos partes: primero el dia de hoy, para abrir rapido
    for k in list(O):
        n = sum(ts(q['t']) <= HOY + pd.Timedelta(hours=24) for q in O[k]) + 1; O[k + '1'] = O[k][n:]; O[k] = O[k][:n]
    for k, v in O.items(): A.dump(f'm_{k}.json', v); log('mundo', k, len(v), 'cuadros', round(os.path.getsize(os.path.join(D, f'm_{k}.json')) / 1e6, 2), 'MB')
    A.dump('m_dia.json', [dia]); A.dump('mundo.json', [dict(hecho=E['hecho'], corrida=E['corrida'], dia0=E['dia0'], pa=PA, ci=[[[round(float(x), 1) if x < 9.95 else int(round(x)) for x in CI[:, 0, c]], [int(round(x)) for x in CI[:, 1, c]], [int(round(x)) for x in CI[:, 2, c]], [int(round(x)) for x in CI[:, 3, c]]] for c in range(len(ci))])]); print('LISTO')
if __name__ == '__main__': main()
