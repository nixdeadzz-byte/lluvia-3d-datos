"""Actualiza TODO "Lluvias 3D Peru": satelite y pronostico a la vez, con la corrida ECMWF mas reciente.
Uso: python3 todo.py CARPETA   (con actualizar.py, capas.py, capas_pron.py, mundo.py, calib.json, peru.json y mundo_base.json)
Baja muchos campos a la vez y guarda cada uno al momento: si se corta, repetir el mismo comando sigue donde quedo.
ECMWF publica cuatro corridas al dia (00, 06, 12 y 18 UTC). Cada hora usa la corrida mas nueva que la cubre: las de 06 y 18 llegan a 144 h
y el final de la semana sale de la anterior; las horas ya pasadas de hoy, de las corridas de hoy. La lluvia se suma por tramos, cada uno de una sola corrida."""
import sys, os, json, time, random, pickle, subprocess, threading, urllib.request as R, urllib.error, concurrent.futures as cf
import numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath(sys.argv[1])); import actualizar as A
if not os.path.exists(os.path.join(A.D, 'estado.json')): A.dump('estado.json', [dict(corrida=f'{A.HOY:%Y-%m-%d}T00:00Z', dia0=f'{A.HOY:%Y-%m-%dT%H:%M}Z')])   # provisional: mundo.py lo lee al cargarse
import mundo as M
D, TMP, log, HOY = A.D, A.TMP, A.log, A.HOY; C = os.path.join(TMP, 'c'); os.makedirs(C, exist_ok=True); os.makedirs(os.path.join(TMP, 'm'), exist_ok=True)
H = lambda n: pd.Timedelta(hours=n); lk = threading.Lock(); st = dict(ok=0, r503=0)
def get(u, rng=None):
    for q in range(500):
        try: return R.urlopen(R.Request(u, headers={'Range': rng} if rng else {}), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): raise
            st['r503'] += 1
        except OSError: pass
        time.sleep(.3 + random.random() * 1.2)
    raise RuntimeError('sin respuesta: ' + u)
A.get.__defaults__ = (None, 120, 200)
U = lambda c, r: f'{A.ECM}{c:%Y%m%d}/{c:%H}z/ifs/{r}/oper/{c:%Y%m%d%H}0000-'
MAX = lambda c, base: 144 if c.hour in (6, 18) else (6 if base.hour == 0 else 18) + 168 - int((c - base) / H(1))
def lista(c, base):
    a, m = [A.ls(A.ECM, U(c, r)[len(A.ECM):].rsplit('/', 1)[0] + '/')[0] for r in ('0p1', '0p25')]
    return all(any(k.endswith(f'-{MAX(c, base)}h-oper-fc{x}.index') for k in q) for q, x in ((a, '-sfc'), (a, '-pl'), (m, '')))
def elegir():
    """Corrida base (la que cubre hoy desde la medianoche de Lima) y todas las posteriores ya completas."""
    d = HOY.floor('D'); sale = lambda c: c + H(9.6 if c.hour in (0, 12) else 8.5)
    for q in range(40):   # si una corrida esta por salir, la espera
        base = d if lista(d, d) else d - H(12); ciclos = [base + H(6 * i) for i in range(1, 5) if base + H(6 * i) <= A.NOW]; ok = [base] + [c for c in ciclos if lista(c, base)]
        falta = [c for c in ciclos if c not in ok and c > ok[-1] and sale(c) - H(.1) <= A.NOW <= sale(c) + H(1)]
        if not falta: break
        log('esperando la corrida', falta[0]); time.sleep(60)
    if base != d and not lista(base, base): raise RuntimeError('sin corrida ECMWF completa')
    return ok, base
VAR = list(A.VAR); W10 = ['10u', '10v']; W250 = [('u', '250'), ('v', '250')]; PSF = ['tcwv', 'mucape']; PPL = [('t', '850'), ('t', '700'), ('t', '500'), ('r', '850'), ('r', '700'), ('r', '300'), ('r', '400')]
def bajar(RUN, base):
    first = 6 if base.hour == 0 else 18; last = first + 168; O = [(int((c - base) / H(1)), c) for c in RUN]
    pe = list(range(first - 6, 145, 3)) + list(range(150, last + 1, 6)); ws = list(range(0, first - 6, 3)) + pe; X = [s for s in pe if s >= first and (s <= first + 48 or (s - first) % 6 == 0)]
    h0 = int((HOY - base) / H(1)); d0 = h0 + 1; mu = sorted({s for s in range(h0 // 3 * 3, d0 + 169, 3) if s <= d0 + 48 or s % 6 == 0})
    de = lambda a, t: max(q for q in O if q[0] <= a and t - q[0] <= MAX(q[1], base))   # corrida que cubre el tramo de a hasta t
    src = lambda t: O[0] if t == 0 else max(q for q in O if q[0] < t and t - q[0] <= MAX(q[1], base)); AC = ('tp', 'ttr')
    fp = lambda k, c, s, p, l=None: os.path.join(C, f'{k}{c:%Y%m%d%H}_{s}_{p}{l or ""}.npy'); N = {}
    def pide(k, q, t, z):
        if t > q[0] or (t == q[0] == 0 and z[0] not in AC): N.setdefault((k, q[1], t - q[0]), set()).add(z)
    for t in ws:
        for z in [(p, None) for p in ([v for v in VAR if v not in AC] if t in pe and t else []) + W10 + (PSF if t in X else [])] + W250 + (PPL if t in X else []): pide('pe', src(t), t, z)
    for t in mu:
        for z in M.W:
            if z[0] not in AC: pide('mu', src(t), t, z)
    TR = dict(pe=list(zip(pe, pe[1:])), mu=list(zip(mu, mu[1:])))
    for k, L in TR.items():
        for a, t in L:
            for v in AC: q = de(a, t); pide(k, q, a, (v, None)); pide(k, q, t, (v, None))
    def plan(q):
        (k, c, s), Z = q; J = []; Z = [z for z in Z if not os.path.exists(fp(k, c, s, *z))]
        W = {'': Z} if k == 'mu' else {'sfc': [z for z in Z if z[1] is None], 'pl': [z for z in Z if z[1]]}; u = f'{U(c, "0p25")}{s}h-oper-fc' if k == 'mu' else f'{U(c, "0p1")}{s}h-oper-fc-'
        for part, w in W.items():
            if not w: continue
            I = {}
            for l in map(json.loads, get(u + part + '.index').decode().splitlines()): I[(l['param'], str(l['levelist']) if l.get('levtype') == 'pl' else None)] = l
            for z in w: J.append((k, fp(k, c, s, *z), u + part + '.grib2', I[z], z[0]))
        return J
    def uno(j):
        k, fn, u, l, p = j; b = get(u, f"bytes={l['_offset']}-{l['_offset'] + l['_length'] - 1}")
        with lk: v = A.dec(b) if k == 'pe' else M.dec(b)
        if k == 'mu' and p not in ('tp', '2t', '10u', '10v'): v = v[::2, ::2]
        np.save(fn + '.t.npy', v); os.replace(fn + '.t.npy', fn); st['ok'] += 1
    with cf.ThreadPoolExecutor(32) as ex:
        J = [j for q in ex.map(plan, list(N.items())) for j in q]; log('campos por bajar', len(J), round(sum(j[3]['_length'] for j in J) / 1e9, 2), 'GB'); fs = [ex.submit(uno, j) for j in J]
        while cf.wait(fs, timeout=30, return_when=cf.FIRST_EXCEPTION)[1]:
            if any(f.done() and f.exception() for f in fs): ex.shutdown(cancel_futures=True); break
            log('bajando', st)
        for f in fs: f.result()
    ld = lambda k, q, t, p, l=None: np.load(fp(k, q[1], t - q[0], p, l)); cero = np.zeros((len(A.LA), len(A.LO))); F = {}; Q = {}
    def suma(k, v, forma):
        T = TR[k]; ac = {T[0][0]: np.zeros(forma)}
        for a, t in T: q = de(a, t); ac[t] = ac[a] + ld(k, q, t, v) - (ld(k, q, a, v) if a > q[0] else 0)
        return ac
    for t in ws:
        q = src(t)
        for p in W10: F[(t, p)] = ld('pe', q, t, p).astype(float)
        for p, l in W250: F[(t, p)] = ld('pe', q, t, p, l).astype(float)
        if t in pe:
            for p in VAR:
                if p not in AC: F[(t, p)] = ld('pe', q, t, p).astype(float) if t else cero
        if t in X:
            for p, l in [(p, None) for p in PSF] + PPL: Q[(t, p, l)] = ld('pe', q, t, p, l).astype('f4')
    for v in AC:
        for t, a in suma('pe', v, cero.shape).items(): F[(t, v)] = a
    for n, o in (('ec', F), ('ecp', Q)): pickle.dump(o, open(os.path.join(TMP, f'{n}{base:%Y%m%d%H}.pkl'), 'wb'))
    S = {v: suma('mu', v, (721, 1440) if v == 'tp' else (361, 720)) for v in AC}
    for t in mu: np.savez(os.path.join(TMP, 'm', f'{base:%Y%m%d%H}_{t}.npz'), **{p + (l or ''): S[p][t].astype('f4') if p in AC else ld('mu', src(t), t, p, l) for p, l in M.W})
def main():
    RUN, base = elegir(); c = RUN[-1]; log('corridas ECMWF', *[f'{q:%d/%m %Hz}' for q in RUN]); bajar(RUN, base); log('campos listos', st)
    o = A.ls; A.ls = lambda b, p, *k: ([], []) if b == A.ECM and pd.Timestamp(f'{p[:8]} {p[9:11]}:00') > base else o(b, p, *k)
    ts = A.satellite(); b, d0, T = A.forecast(); assert b == base; f = lambda t: t.strftime('%Y-%m-%dT%H:%MZ'); assert d0 - H(1) == HOY
    A.dump('estado.json', [dict(hecho=f(A.NOW), corrida=f(b), dia0=f(HOY), ciudades=T)]); mal = []
    for n, k in (('capas', 3), ('capas_pron', 3), ('mundo', 3)):
        for i in range(k):
            r = subprocess.run([sys.executable, os.path.join(D, n + '.py'), D], capture_output=True, text=True); print(r.stdout[-6000:], flush=True)
            if r.returncode == 0 and 'LISTO' in r.stdout: break
            print(r.stderr[-1500:], flush=True)
        else: mal.append(n)
    for n in ('estado.json', 'capas_p.json', 'mundo.json'):   # la hora que se muestra es la de la corrida nueva
        g = os.path.join(D, n)
        if os.path.exists(g): q = json.load(open(g)); q[0]['corrida'] = f(c); A.dump(n, q)
    J = lambda n: json.load(open(os.path.join(D, n))); print('RESUMEN: satelite', len(ts), 'imagenes,', J('nubes.json')[0]['t'], 'a', J('nubes.json')[-1]['t'], '| corrida', f(c), 'de hace', round((A.NOW - c) / H(1), 1), 'h | hoy =', f(HOY), '| cuadros', len(J('pronostico.json')), '| viento', len(J('viento.json')))
    print('Mas lluvia:', [(q[0], q[3], q[2]) for q in T[:3]]); print('FALLARON:', mal) if mal else None; print('TODO LISTO' if not mal else 'TODO INCOMPLETO')
if __name__ == '__main__': main()
