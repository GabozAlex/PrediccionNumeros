"""Evalúa con todo el histórico las loterías que no están en el plan principal.

Misma metodología que `evaluar_historico.py`: walk-forward por bloques de días,
sin fuga, pago 30x. Sirve para decidir si conviene añadir Lotto Activo RD,
Lotto Activo Internacional o Selva Plus al plan de Top-5.

Uso:
    python3 evaluar_otras_loterias.py
    python3 evaluar_otras_loterias.py --loterias lotto_activo_rd,lotto_rd_int
"""

import argparse

import pandas as pd

from analisis_cobertura_horas import DIAS_SEMANA, PAGO, _wilson, analizar_loteria

LOTERIAS = [
    ('lotto_activo_rd', 'Lotto Activo RD'),
    ('lotto_rd_int', 'Lotto Activo Internacional'),
    ('selva_plus', 'Selva Plus (38 animales, histórico)'),
]
KS = (1, 5)
UMBRAL_TOP1 = 100.0 / PAGO      # 3,33 %
UMBRAL_TOP5 = 5 * 100.0 / PAGO  # 16,67 %


def _metricas(g):
    n = len(g)
    fila = {'Sorteos': n}
    for k in KS:
        a = int((g['rank'] <= k).sum())
        bajo, alto = _wilson(a, n)
        fila[f'Top-{k}'] = a
        fila[f'Top-{k} %'] = round(a / n * 100, 1) if n else 0.0
        fila[f'ROI Top-{k} %'] = round((a * PAGO - n * k) / (n * k) * 100, 1) if n else 0.0
        fila[f'Top-{k} IC95 bajo'] = round(bajo, 1)
        fila[f'Top-{k} IC95 alto'] = round(alto, 1)
    return fila


def _resumen(nombre, res):
    print(f'\n{"=" * 72}\n{nombre}\n{"=" * 72}')
    print('GLOBAL:', _metricas(res))

    por_dia = pd.DataFrame([{**{'Día': d}, **_metricas(g)}
                            for d, g in res.groupby('dia_semana')])
    orden = {d: i for i, d in enumerate(DIAS_SEMANA)}
    por_dia = por_dia.sort_values('Día', key=lambda s: s.map(orden))
    print('\nPor día:')
    print(por_dia[['Día', 'Sorteos', 'Top-1 %', 'Top-5 %', 'ROI Top-5 %',
                   'Top-5 IC95 bajo', 'Top-5 IC95 alto']].to_string(index=False))

    por_hora = pd.DataFrame([{**{'Hora': h}, **_metricas(g)}
                             for h, g in res.groupby('hora')])
    print('\nPor hora:')
    print(por_hora[['Hora', 'Sorteos', 'Top-1 %', 'Top-5 %', 'ROI Top-5 %',
                    'Top-5 IC95 bajo', 'Top-5 IC95 alto']].to_string(index=False))

    celdas = []
    for (d, h), g in res.groupby(['dia_semana', 'hora']):
        if len(g) < 40:
            continue
        celdas.append({**{'Día': d, 'Hora': h}, **_metricas(g)})
    celdas = pd.DataFrame(celdas)
    if not celdas.empty:
        buenas = celdas[celdas['Top-5 %'] > UMBRAL_TOP5].sort_values(
            ['Top-5 %', 'Sorteos'], ascending=False
        )
        print(f'\nCeldas día x hora con n>=40 y Top-5 > {UMBRAL_TOP5:.2f} % '
              f'({len(buenas)} de {len(celdas)}):')
        if buenas.empty:
            print('  ninguna')
        else:
            print(buenas[['Día', 'Hora', 'Sorteos', 'Top-1 %', 'Top-5 %',
                          'ROI Top-5 %', 'Top-5 IC95 bajo',
                          'Top-5 IC95 alto']].head(15).to_string(index=False))

    res = res.copy()
    res['anio'] = pd.to_datetime(res['fecha']).dt.year
    por_anio = pd.DataFrame([{**{'Año': a}, **_metricas(g)}
                             for a, g in res.groupby('anio')])
    print('\nPor año (estabilidad):')
    print(por_anio[['Año', 'Sorteos', 'Top-5 %', 'ROI Top-5 %',
                    'Top-5 IC95 bajo']].to_string(index=False))
    return por_dia, por_hora, celdas, por_anio


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--loterias', default=','.join(s for s, _ in LOTERIAS))
    parser.add_argument('--dias', type=int, default=3000)
    parser.add_argument('--bloque', type=int, default=30)
    parser.add_argument('--salida', default='resultados/evaluacion_historica_otras.xlsx')
    args = parser.parse_args(argv)

    slugs = set(args.loterias.split(','))
    hojas = {}
    for slug, nombre in LOTERIAS:
        if slug not in slugs:
            continue
        r = analizar_loteria(slug, nombre, args.dias, args.bloque)
        por_dia, por_hora, celdas, por_anio = _resumen(nombre, r['res'])
        hojas[f'{nombre} - global'] = pd.DataFrame([_metricas(r['res'])])
        hojas[f'{nombre} - días'] = por_dia
        hojas[f'{nombre} - horas'] = por_hora
        hojas[f'{nombre} - día x hora'] = celdas
        hojas[f'{nombre} - años'] = por_anio

    if hojas:
        with pd.ExcelWriter(args.salida) as writer:
            for hoja, df in hojas.items():
                df.to_excel(writer, sheet_name=hoja[:31], index=False)
        print(f'\nExcel guardado en: {args.salida}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
