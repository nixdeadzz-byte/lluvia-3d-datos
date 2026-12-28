"""Prepara la carpeta que se sirve: indice.json y v/VERSION/. Uso: python3 publicar.py CARPETA_DE_DATOS SALIDA"""
import sys, os, glob, json, shutil
D, O = sys.argv[1:3]; m = json.load(open(f'{D}/mundo.json'))[0]; v = m['hecho'].replace('-', '').replace(':', '').replace('Z', '')[:13]; P = f'{O}/v/{v}'; os.makedirs(P, exist_ok=True)
F = [os.path.basename(f) for p in ('m_*', 'mundo', 'pron_?', 'nubes', 'viento', 'estado', 'capas', 'capas_p', 'capa_*', 'prev_*') for f in glob.glob(f'{D}/{p}.json')]
assert sum(f.startswith('m_') for f in F) == 29 and {'mundo.json', 'pron_0.json', 'pron_1.json', 'nubes.json', 'viento.json', 'estado.json', 'capas.json', 'capas_p.json'} <= set(F) and sum(f.startswith('capa_') for f in F) == 9 and sum(f.startswith('prev_') for f in F) == 9, sorted(F)
for f in F: shutil.copy(f'{D}/{f}', P)
ant = sorted(os.listdir(f'{O}/v'))
for q in ant[:-2]: shutil.rmtree(f'{O}/v/{q}')
json.dump({'v': v}, open(f'{O}/indice.json', 'w')); open(f'{O}/.nojekyll', 'w').close(); print('LISTO', v, len(F), 'archivos')
