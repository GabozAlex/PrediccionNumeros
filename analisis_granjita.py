"""Análisis aparte de La Granjita: ¿hay un patrón que el modelo no explota?

La Granjita tiene una anti-repetición fuerte (el animal que acaba de salir casi
no se repite). Esa anti-repetición NO es uniforme: es mucho más fuerte en la
mañana (08:00-12:00) que en la tarde (17:00-19:00).

Este script corre el mismo walk-forward que `evaluar_historico.py` (modelo
entrenado solo con el pasado) y, además del Top-k normal, evalúa una familia de
estrategias: excluir del ranking los animales que aparecieron en los últimos
`f` sorteos y quedarse con el Top-k de los restantes.

Genera `resultados/analisis_granjita_patrones.xlsx` con:
    - Estrategias globales (Top-1/5/10/15, ROI)
    - Estrategias por franja horaria
    - Estrategias por hora
    - Detalle de aciertos por estrategia

Uso:
    python3 analisis_granjita.py                 # todo el histórico
    python3 analisis_granjita.py --dias 400      # últimos 400 días
    python3 analisis_granjita.py --bloque 30
"""

import argparse
import os

import numpy as np
import pandas as pd

from analisis_cobertura_horas import _wilson, cargar_datos, dias_completos
from ml_ranking import _modelo_binario, construir_dataset_largo
from utils import NUM_INT_A_ANIMAL

KS = (1, 5, 10, 15)
PAGO = 30.0
FILTROS = (0, 1, 2, 3, 4, 5, 6)  # 0 = baseline; f = excluir gap <= f
FRANJAS = {
    'Mañana (08-12)': ['08:00:00', '09:00:00', '10:00:00', '11:00:00', '12:00:00'],
    'Mediodía (13-16)': ['13:00:00', '14:00:00', '15:00:00', '16:00:00'],
    'Tarde (17-19)': ['17:00:00', '18:00:00', '19:00:00'],
}


def _ranking(orden):
    """Ordena por score dentro de cada sorteo y asigna rank 1..38."""
    orden = orden.sort_values(['draw', 'score'], ascending=[True, False],
                              kind='mergesort').copy()
    orden['rank'] = orden.groupby('draw', sort=False).cumcount() + 1
    return orden


def _metricas(orden, filtro, ks=KS):
    """Top-k tras excluir candidatos con gap <= filtro."""
    base = orden if filtro == 0 else orden[orden['gap'] > filtro]
    base = _ranking(base)
    filas = {}
    n = base['draw'].nunique()
    for k in ks:
        top = base.groupby('draw', sort=False).head(k)
        a = int(top['y'].sum())
        filas[f'Top-{k}'] = a
        filas[f'Top-{k} %'] = a / n * 100 if n else 0.0
        filas[f'ROI {k} %'] = (a * PAGO - n * k) / (n * k) * 100 if n else 0.0
        bajo, alto = _wilson(a, n)
        filas[f'IC {k} bajo'] = bajo
        filas[f'IC {k} alto'] = alto
    filas['Sorteos'] = n
    return filas


def _evaluar(orden, etiqueta):
    filas = []
    for f in FILTROS:
        fila = {'Estrategia': etiqueta, 'Excluir gap<=': f, **_metricas(orden, f)}
        filas.append(fila)
    return pd.DataFrame(filas)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dias', type=int, default=3000)
    parser.add_argument('--bloque', type=int, default=30)
    parser.add_argument('--salida', default='resultados/analisis_granjita_patrones.xlsx')
    parser.add_argument('--cache', default='resultados/granjita_scores.pkl')
    parser.add_argument('--usar-cache', action='store_true')
    args = parser.parse_args(argv)

    if args.usar_cache and os.path.exists(args.cache):
        orden = pd.read_pickle(args.cache)
        print(f'Cache cargada: {args.cache} ({len(orden):,} filas)')
    else:
        config, datos = cargar_datos('la_granjita')
        fechas = dias_completos(datos, args.dias)
        print(f'La Granjita: {len(fechas)} días completos '
              f'({fechas[0].date()} -> {fechas[-1].date()})')

        ds = construir_dataset_largo(datos, warmup=100)
        info = pd.DataFrame({
            'draw': np.arange(len(ds['datos']), dtype=int),
            'fecha': pd.to_datetime(ds['datos']['_fecha']).to_numpy(),
            'hora': ds['datos']['Hora'].astype(str).to_numpy(),
            'num': ds['datos']['Num_Int'].astype(int).to_numpy(),
        })
        info['animal'] = info['num'].map(NUM_INT_A_ANIMAL)

        fecha_draw = info['fecha'].to_numpy()
        draw_idx = ds['draw_idx']
        bloques = [fechas[i:i + args.bloque] for i in range(0, len(fechas), args.bloque)]
        piezas = []
        for j, grupo in enumerate(bloques, 1):
            inicio, fin = pd.Timestamp(grupo[0]), pd.Timestamp(grupo[-1])
            train = fecha_draw < inicio
            test = (fecha_draw >= inicio) & (fecha_draw <= fin)
            ftr, fte = train[draw_idx], test[draw_idx]
            if ftr.sum() < 1000 or len(np.unique(ds['y'][ftr])) < 2 or not fte.any():
                print(f'  bloque {j}: saltado (train={int(ftr.sum())}, test={int(fte.sum())})')
                continue
            modelo = _modelo_binario()
            modelo.fit(ds['X'][ftr], ds['y'][ftr])
            score = modelo.predict_proba(ds['X'][fte])[:, 1]
            piezas.append(pd.DataFrame({
                'draw': draw_idx[fte],
                'cand': ds['cand'][fte],
                'score': score,
                'y': ds['y'][fte].astype(int),
                'gap': ds['X'][fte][:, 0],
            }))
            print(f'  bloque {j}: train={int(ftr.sum()):,} · test={test.sum()} sorteos '
                  f'({grupo[0].date()} -> {grupo[-1].date()})')

        orden = pd.concat(piezas, ignore_index=True)
        orden = orden.merge(info[['draw', 'fecha', 'hora', 'num', 'animal']], on='draw', how='left')
        orden.to_pickle(args.cache)
        print(f'Cache guardada: {args.cache} ({len(orden):,} filas)')

    orden['fecha'] = pd.to_datetime(orden['fecha'])
    orden['dia_semana'] = orden['fecha'].dt.day_name()
    orden['franja'] = 'Otra'
    for etiqueta, horas in FRANJAS.items():
        orden.loc[orden['hora'].isin(horas), 'franja'] = etiqueta

    global_ = _evaluar(orden, 'Global')
    franjas = pd.concat([_evaluar(g, et) for et, g in orden.groupby('franja')],
                        ignore_index=True)
    horas = pd.concat([_evaluar(g, h) for h, g in orden.groupby('hora')],
                      ignore_index=True)
    dias = pd.concat([_evaluar(g, d) for d, g in orden.groupby('dia_semana')],
                     ignore_index=True)

    print('\n=== Global ===')
    print(global_.to_string(index=False))
    print('\n=== Por franja ===')
    cols = ['Estrategia', 'Excluir gap<=', 'Sorteos', 'Top-5 %', 'ROI 5 %',
            'Top-10 %', 'ROI 10 %', 'Top-15 %', 'ROI 15 %']
    print(franjas[cols].to_string(index=False))

    os.makedirs(os.path.dirname(args.salida), exist_ok=True)
    with pd.ExcelWriter(args.salida, engine='openpyxl') as writer:
        global_.to_excel(writer, sheet_name='Global', index=False)
        franjas.to_excel(writer, sheet_name='Franjas', index=False)
        horas.to_excel(writer, sheet_name='Horas', index=False)
        dias.to_excel(writer, sheet_name='Días', index=False)
    print(f'\nExcel guardado en: {args.salida}')


if __name__ == '__main__':
    main()
