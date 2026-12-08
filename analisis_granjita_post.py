"""Segunda pasada sobre La Granjita (v2).

Sobre los rankings walk-forward completos:

1. Celdas día x hora: Top-5/10/15, ROI e IC; con corrección de múltiples
   comparaciones (Benjamini-Hochberg) para no confundir ruido con patrón.
2. Validación fuera de muestra: se eligen las mejores celdas en el 70 % inicial
   y se comprueban en el 30 % final.
3. Frontera de día: excluir los últimos k animales del día anterior (08:00).
4. Señal cruzada Lotto Activo -> La Granjita (potencial, no necesariamente
   actionable si los sorteos son simultáneos).

Uso:
    python3 analisis_granjita_post.py
"""

import numpy as np
import pandas as pd
from scipy import stats

from analisis_cobertura_horas import _wilson
from utils import NUM_INT_A_ANIMAL

KS = (1, 5, 10, 15)
PAGO = 30.0
BREAK = {5: 5 / 38, 10: 10 / 38, 15: 15 / 38}
PICKLE = 'resultados/granjita_scores.pkl'
SALIDA = 'resultados/analisis_granjita_post.xlsx'


def _rank(orden):
    orden = orden.sort_values(['draw', 'score'], ascending=[True, False],
                              kind='mergesort').copy()
    orden['rank'] = orden.groupby('draw', sort=False).cumcount() + 1
    return orden


def _fila(g, etiqueta):
    g = _rank(g)
    n = g['draw'].nunique()
    fila = {'Ámbito': etiqueta, 'Sorteos': n}
    for k in KS:
        top = g.groupby('draw', sort=False).head(k)
        a = int(top['y'].sum())
        fila[f'Top-{k}'] = a
        fila[f'Top-{k} %'] = a / n * 100 if n else 0.0
        fila[f'ROI {k} %'] = (a * PAGO - n * k) / (n * k) * 100 if n else 0.0
        lo, hi = _wilson(a, n)
        fila[f'IC {k} bajo'] = lo
        fila[f'IC {k} alto'] = hi
    return fila


def _celdas(orden):
    filas = []
    for (dia, hora), g in orden.groupby(['dia_semana', 'hora']):
        f = _fila(g, f'{dia} {hora[:5]}')
        f['Día'] = dia
        f['Hora'] = hora[:5]
        # p-valor binomial de Top-5 frente al break-even
        n = f['Sorteos']
        a = f['Top-5']
        f['p Top-5'] = stats.binomtest(a, n, BREAK[5], alternative='greater').pvalue if n else 1.0
        filas.append(f)
    tabla = pd.DataFrame(filas)
    # Benjamini-Hochberg
    m = len(tabla)
    ordenados = tabla['p Top-5'].rank(method='first')
    tabla['q Top-5 (BH)'] = (tabla['p Top-5'] * m / ordenados).clip(upper=1.0)
    return tabla.sort_values('p Top-5').reset_index(drop=True)


def _validacion(orden, fraccion=0.7):
    fechas = np.array(sorted(orden['fecha'].unique()))
    corte = fechas[int(len(fechas) * fraccion)]
    disco = orden[orden.fecha < corte]
    val = orden[orden.fecha >= corte]

    celdas = _celdas(disco)
    # candidatas: n>=150 y Top-5 por encima del break-even en discovery
    cand = celdas[(celdas['Sorteos'] >= 80) & (celdas['Top-5 %'] > BREAK[5] * 100)]
    # top 10 por p-valor (el 70 % inicial deja ~100 sorteos por celda)
    cand = cand.sort_values('p Top-5').head(10)

    filas = []
    for _, r in cand.iterrows():
        g = val[(val.dia_semana == r['Día']) & (val.hora.str[:5] == r['Hora'])]
        if not len(g):
            continue
        f = _fila(g, f"{r['Día']} {r['Hora']}")
        f['Top-5 discovery %'] = r['Top-5 %']
        f['n discovery'] = r['Sorteos']
        filas.append(f)
    return pd.DataFrame(filas), _fila(val, 'VALIDACIÓN global'), _fila(disco, 'DISCOVERY global')


def main():
    orden = pd.read_pickle(PICKLE)
    orden['fecha'] = pd.to_datetime(orden['fecha'])
    orden['hora'] = orden['hora'].astype(str)
    orden['dia_semana'] = orden['fecha'].dt.day_name()
    print(f'Rankings: {len(orden):,} filas · {orden.draw.nunique():,} sorteos')

    celdas = _celdas(orden)
    val, val_global, disco_global = _validacion(orden)

    # Señal cruzada corregida: comparar el candidato con el animal de Lotto Activo
    orden['animal_cand'] = orden['cand'].map(NUM_INT_A_ANIMAL)
    la = pd.read_csv('resultados/detalle_historico_lotto_activo.csv')
    la['fecha'] = pd.to_datetime(la['fecha'])
    la['hora'] = la['hora'].astype(str)
    la = la.rename(columns={'animal': 'animal_a'})[['fecha', 'hora', 'animal_a']]
    cruz = orden.merge(la, on=['fecha', 'hora'], how='left')
    cruz['es_cruce'] = cruz['animal_a'].notna() & (cruz['animal_cand'] == cruz['animal_a'])

    filas = []
    for etiqueta, g in [('Todas las horas', cruz),
                        ('08:00', cruz[cruz.hora == '08:00:00']),
                        ('17:00', cruz[cruz.hora == '17:00:00']),
                        ('19:00', cruz[cruz.hora == '19:00:00'])]:
        base = _rank(g)
        n = base['draw'].nunique()
        top5 = base.groupby('draw', sort=False).head(5)
        hb = int(top5['y'].sum())
        hf = 0
        for _, gg in base.groupby('draw', sort=False):
            top = gg.head(5)
            c = gg[gg['es_cruce']]
            if not len(c) or c['rank'].iloc[0] <= 5:
                hf += int(top['y'].sum())
            else:
                hf += int(pd.concat([top.iloc[:4], c.iloc[[0]]])['y'].sum())
        filas.append({'Ámbito': etiqueta, 'Sorteos': n,
                      'Top-5 base': hb, 'Top-5 base %': hb / n * 100,
                      'Top-5 con cruce': hf, 'Top-5 con cruce %': hf / n * 100,
                      'Ganancia pp': (hf - hb) / n * 100})
    tabla_cruce = pd.DataFrame(filas)

    print('\n=== Mejores celdas día x hora (por p-valor Top-5) ===')
    cols = ['Día', 'Hora', 'Sorteos', 'Top-5 %', 'ROI 5 %', 'IC 5 bajo',
            'p Top-5', 'q Top-5 (BH)', 'Top-10 %', 'Top-15 %']
    print(celdas[cols].head(15).to_string(index=False))

    print('\n=== Validación fuera de muestra ===')
    print(val_global)
    print(disco_global)
    if len(val):
        print(val.to_string(index=False))

    print('\n=== Señal cruzada Lotto Activo -> La Granjita ===')
    print(tabla_cruce.to_string(index=False))

    with pd.ExcelWriter(SALIDA, engine='openpyxl') as writer:
        celdas.to_excel(writer, sheet_name='Celdas día-hora', index=False)
        val.to_excel(writer, sheet_name='Validación', index=False)
        pd.DataFrame([disco_global, val_global]).to_excel(
            writer, sheet_name='Global discovery-val', index=False)
        tabla_cruce.to_excel(writer, sheet_name='Cruce', index=False)
    print(f'\nExcel guardado en: {SALIDA}')


if __name__ == '__main__':
    main()
