"""Evaluación histórica completa (walk-forward) para las loterías jugables.

Usa TODO el histórico disponible de La Granjita y Lotto Activo, no solo los
últimos 120 días. Cada bloque de `--bloque` días se predice con un modelo
entrenado SOLO con sorteos anteriores (sin fuga).

Calcula aciertos Top-1/5/10/15/20/25 y ROI a pago 30x, y desglosa por:
    - día de la semana
    - hora
    - día de la semana x hora
    - estabilidad por tercios del periodo (para detectar azar)

Genera `resultados/evaluacion_historica_granjita_lottoactivo.xlsx`.

Uso:
    python3 evaluar_historico.py                 # todo el histórico
    python3 evaluar_historico.py --dias 365
    python3 evaluar_historico.py --bloque 30
"""

import argparse
import os

import numpy as np
import pandas as pd

from analisis_cobertura_horas import (
    DIAS_SEMANA,
    PAGO,
    _wilson,
    analizar_loteria,
)

KS = (1, 5, 10, 15, 20, 25)
LOTERIAS = [
    ('la_granjita', 'La Granjita'),
    ('lotto_activo', 'Lotto Activo'),
]


def _metricas(g):
    n = len(g)
    fila = {'Sorteos': n}
    for k in KS:
        a = int((g['rank'] <= k).sum())
        fila[f'Top-{k}'] = a
        fila[f'Top-{k} %'] = round(a / n * 100, 1) if n else 0.0
    for k in KS:
        a = int((g['rank'] <= k).sum())
        fila[f'ROI {k} %'] = round((a * PAGO - n * k) / (n * k) * 100, 1) if n else 0.0
    for k in (10, 15):
        a = int((g['rank'] <= k).sum())
        bajo, alto = _wilson(a, n)
        fila[f'IC {k} bajo'] = round(bajo, 1)
        fila[f'IC {k} alto'] = round(alto, 1)
    return fila


def _tabla(res, columna):
    filas = [(columna, v, _metricas(g)) for v, g in res.groupby(columna)]
    salida = []
    for col, valor, fila in filas:
        salida.append({col: valor, **fila})
    tabla = pd.DataFrame(salida)
    if columna == 'dia_semana':
        orden = {d: i for i, d in enumerate(DIAS_SEMANA)}
        tabla = tabla.sort_values(columna, key=lambda s: s.map(orden))
    else:
        tabla = tabla.sort_values(columna)
    return tabla.reset_index(drop=True)


def _tercios(res):
    """Etiqueta temporal 1/2/3 repartiendo los sorteos en tres partes iguales."""
    fechas = sorted(res['fecha'].unique())
    cortes = np.array_split(np.array(fechas), 3)
    etiqueta = {}
    for i, grupo in enumerate(cortes, 1):
        for f in grupo:
            etiqueta[pd.Timestamp(f)] = i
    return res['fecha'].map(etiqueta)


def _tabla_celdas(res, min_n=40):
    """Día x hora con ROI por tercio para comprobar estabilidad."""
    res = res.copy()
    res['tercio'] = _tercios(res)
    filas = []
    for (dia, hora), g in res.groupby(['dia_semana', 'hora']):
        n = len(g)
        if n < min_n:
            continue
        fila = {'Día': dia, 'Hora': str(hora)[:5], **_metricas(g)}
        for k in (10, 15):
            for t in (1, 2, 3):
                sub = g[g['tercio'] == t]
                a = int((sub['rank'] <= k).sum())
                fila[f'ROI{k} T{t}'] = (
                    round((a * PAGO - len(sub) * k) / (len(sub) * k) * 100, 1)
                    if len(sub) else np.nan
                )
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    orden = {d: i for i, d in enumerate(DIAS_SEMANA)}
    if len(tabla):
        tabla = tabla.sort_values(
            ['Día', 'Hora'], key=lambda s: s.map(orden) if s.name == 'Día' else s
        )
    return tabla.reset_index(drop=True)


def _resumen_consola(nombre, res):
    por_dia = _tabla(res, 'dia_semana')
    por_hora = _tabla(res, 'hora')
    total = _metricas(res)
    print(f'\n{"="*78}\n{nombre}: {total["Sorteos"]:,} sorteos · '
          f'{res["fecha"].min().date()} -> {res["fecha"].max().date()}')
    print(f'  Top-1 {total["Top-1 %"]:5.2f}% (ROI {total["ROI 1 %"]:+6.1f}%)   '
          f'Top-5 {total["Top-5 %"]:5.2f}% (ROI {total["ROI 5 %"]:+6.1f}%)   '
          f'Top-10 {total["Top-10 %"]:5.2f}% (ROI {total["ROI 10 %"]:+6.1f}%)')
    print(f'  Top-15 {total["Top-15 %"]:5.2f}% (ROI {total["ROI 15 %"]:+6.1f}%)  '
          f'Top-20 {total["Top-20 %"]:5.2f}% (ROI {total["ROI 20 %"]:+6.1f}%)  '
          f'Top-25 {total["Top-25 %"]:5.2f}% (ROI {total["ROI 25 %"]:+6.1f}%)')
    print('\n  Por día de la semana:')
    for _, r in por_dia.iterrows():
        print(f'    {r["dia_semana"]:10s} n={int(r["Sorteos"]):5d}  '
              f'Top-10 {r["Top-10 %"]:5.1f}% ({r["ROI 10 %"]:+6.1f}%)  '
              f'Top-15 {r["Top-15 %"]:5.1f}% ({r["ROI 15 %"]:+6.1f}%)')
    print('\n  Por hora:')
    for _, r in por_hora.iterrows():
        print(f'    {r["hora"]} n={int(r["Sorteos"]):5d}  '
              f'Top-10 {r["Top-10 %"]:5.1f}% ({r["ROI 10 %"]:+6.1f}%)  '
              f'Top-15 {r["Top-15 %"]:5.1f}% ({r["ROI 15 %"]:+6.1f}%)')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dias', type=int, default=3000,
                        help='días completos a evaluar (default: todo)')
    parser.add_argument('--bloque', type=int, default=30,
                        help='días por bloque de walk-forward (default 30)')
    parser.add_argument('--min-n', type=int, default=40,
                        help='mínimo de sorteos por celda día x hora')
    parser.add_argument(
        '--salida',
        default='resultados/evaluacion_historica_granjita_lottoactivo.xlsx',
    )
    args = parser.parse_args(argv)

    hojas = {}
    for slug, nombre in LOTERIAS:
        r = analizar_loteria(slug, nombre, args.dias, args.bloque)
        res = r['res']
        res['anio'] = pd.to_datetime(res['fecha']).dt.year
        _resumen_consola(nombre, res)
        detalle = res[
            ['fecha', 'hora', 'dia_semana', 'animal', 'num', 'rank', 'bloque']
        ].copy()
        detalle.to_csv(f'resultados/detalle_historico_{slug}.csv', index=False)
        hojas[nombre] = {
            'global': pd.DataFrame([_metricas(res)]),
            'dias': _tabla(res, 'dia_semana'),
            'horas': _tabla(res, 'hora'),
            'anios': _tabla(res, 'anio'),
            'celdas': _tabla_celdas(res, args.min_n),
        }

    os.makedirs(os.path.dirname(args.salida), exist_ok=True)
    with pd.ExcelWriter(args.salida, engine='openpyxl') as writer:
        for nombre, datos in hojas.items():
            hoja = nombre[:31]
            datos['global'].to_excel(writer, sheet_name=f'{hoja} global', index=False)
            datos['dias'].to_excel(writer, sheet_name=f'{hoja} días', index=False)
            datos['horas'].to_excel(writer, sheet_name=f'{hoja} horas', index=False)
            datos['anios'].to_excel(writer, sheet_name=f'{hoja} años', index=False)
            datos['celdas'].to_excel(writer, sheet_name=f'{hoja} día-hora', index=False)

    print(f'\nExcel guardado en: {args.salida}')


if __name__ == '__main__':
    main()
