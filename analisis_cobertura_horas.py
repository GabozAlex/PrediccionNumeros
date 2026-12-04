"""Cobertura Top-k por hora y economía a pago fijo, en varias loterías.

Ventana prospectiva móvil: se toman los últimos N días completos, se parten en
bloques de B días y cada bloque se predice con un modelo entrenado SOLO con los
sorteos anteriores al bloque (walk-forward). No hay fuga de datos.

Para cada sorteo se calcula si el resultado real cayó dentro del Top-5/10/15/25
y se simula la economía apostando 1 unidad a cada animal de la cobertura:
    - si acierta: +PAGO - k
    - si falla:   -k
El pago por defecto es 30× (bruto, incluye la apuesta).

Genera `resultados/analisis_horas_top10_top15.xlsx` con:
    - Resumen por lotería
    - Una hoja por lotería (por hora y por día de la semana)
    - Detalle sorteo a sorteo
    - Metodología

Uso:
    python3 analisis_cobertura_horas.py
    python3 analisis_cobertura_horas.py --dias 120 --bloque 15
"""

import argparse
import os

import numpy as np
import pandas as pd

from ml_eval import cargar_loteria
from ml_ranking import _modelo_binario, construir_dataset_largo
from utils import NUM_INT_A_ANIMAL, load_and_prepare_data

KS = (5, 10, 15, 25)
PAGO = 30.0
DIAS_SEMANA = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']
LOTERIAS = [
    ('la_granjita', 'La Granjita'),
    ('lotto_activo', 'Lotto Activo'),
    ('lotto_activo_rd', 'Lotto Activo RD'),
    ('lotto_rd_int', 'Lotto Activo Rd Int'),
    ('selva_plus', 'Selva Plus'),
]


def cargar_datos(slug):
    config, analizador = cargar_loteria(slug)
    datos = load_and_prepare_data(config['excel_file'], analizador)
    datos = datos.dropna(subset=['Num_Int']).copy()
    if 'Timestamp' not in datos.columns:
        datos['Timestamp'] = pd.to_datetime(
            datos['Fecha'].astype(str) + ' ' + datos['Hora'].astype(str)
        )
    datos['Timestamp'] = pd.to_datetime(datos['Timestamp'])
    datos = datos.sort_values('Timestamp').reset_index(drop=True)
    datos['_fecha'] = datos['Timestamp'].dt.normalize()
    return config, datos


def dias_completos(datos, dias):
    """Últimos `dias` días con un número de sorteos cercano al habitual."""
    conteo = datos.groupby('_fecha').size()
    moda = int(conteo.tail(60).mode().iloc[0])
    validos = conteo[conteo >= max(1, int(moda * 0.5))].index.sort_values()
    # El último día suele estar incompleto en el Excel: se descarta.
    if len(validos) and conteo.loc[validos[-1]] < moda:
        validos = validos[:-1]
    return list(validos[-dias:])


def _topk_hits(orden, k):
    """Devuelve un DataFrame draw -> bool (el real estaba en el Top-k)."""
    top = orden.groupby('draw', sort=False).head(k)
    aciertos = top.loc[top['y'] == 1].groupby('draw').size()
    salida = pd.DataFrame({'draw': orden['draw'].unique()})
    salida[f'hit{k}'] = salida['draw'].map(aciertos).fillna(0).astype(bool)
    return salida


def analizar_loteria(slug, nombre, dias=60, bloque=15):
    config, datos = cargar_datos(slug)
    fechas = dias_completos(datos, dias)
    if not fechas:
        raise SystemExit(f'{nombre}: no hay días completos suficientes')

    print(f'\n[{nombre}] {len(fechas)} días completos: '
          f'{fechas[0].date()} -> {fechas[-1].date()}')

    ds = construir_dataset_largo(datos, warmup=100)
    info = pd.DataFrame({
        'draw': np.arange(len(ds['datos']), dtype=int),
        'fecha': pd.to_datetime(ds['datos']['_fecha']).to_numpy(),
        'hora': ds['datos']['Hora'].astype(str).to_numpy(),
        'num': ds['datos']['Num_Int'].astype(int).to_numpy(),
    })
    info['animal'] = info['num'].map(NUM_INT_A_ANIMAL)
    info['dia_semana'] = pd.to_datetime(info['fecha']).dt.weekday.map(
        dict(enumerate(DIAS_SEMANA))
    )

    fecha_draw = info['fecha'].to_numpy()
    draw_idx = ds['draw_idx']
    bloques = [fechas[i:i + bloque] for i in range(0, len(fechas), bloque)]
    piezas = []
    detalles = []

    for j, grupo in enumerate(bloques, 1):
        inicio = pd.Timestamp(grupo[0])
        fin = pd.Timestamp(grupo[-1])
        train_draw = fecha_draw < inicio
        test_draw = (fecha_draw >= inicio) & (fecha_draw <= fin)
        ftr = train_draw[draw_idx]
        fte = test_draw[draw_idx]
        if ftr.sum() < 1000 or len(np.unique(ds['y'][ftr])) < 2 or not fte.any():
            print(f'  bloque {j}: saltado (train={int(ftr.sum())}, test={int(fte.sum())})')
            continue

        modelo = _modelo_binario()
        modelo.fit(ds['X'][ftr], ds['y'][ftr])
        score = modelo.predict_proba(ds['X'][fte])[:, 1]

        df = pd.DataFrame({
            'draw': draw_idx[fte],
            'score': score,
            'y': ds['y'][fte].astype(int),
        })
        orden = df.sort_values(['draw', 'score'], ascending=[True, False],
                               kind='mergesort').copy()
        orden['rank'] = orden.groupby('draw', sort=False).cumcount() + 1

        res = info[info['draw'].isin(df['draw'].unique())].copy()
        for k in KS:
            res = res.merge(_topk_hits(orden, k), on='draw', how='left')
        rank_real = orden.loc[orden['y'] == 1, ['draw', 'rank']]
        res = res.merge(rank_real, on='draw', how='left')
        res['bloque'] = j
        piezas.append(res)

        det = orden[orden['y'] == 1].copy()
        det = det.merge(info, on='draw', how='left')
        detalles.append(det)
        print(f'  bloque {j}: train={int(ftr.sum()):,} filas · '
              f'test={len(res)} sorteos ({grupo[0].date()} -> {grupo[-1].date()})')

    if not piezas:
        raise SystemExit(f'{nombre}: ningún bloque evaluable')

    res = pd.concat(piezas, ignore_index=True).sort_values(['fecha', 'hora'])
    detalle = pd.concat(detalles, ignore_index=True)

    # --- Tabla por hora ---
    por_hora = _tabla_agrupada(res, 'hora')
    por_dia = _tabla_agrupada(res, 'dia_semana')

    return {
        'config': config,
        'nombre': nombre,
        'slug': slug,
        'res': res,
        'resumen': _resumen(nombre, res, fechas),
        'por_hora': por_hora,
        'por_dia': por_dia,
        'detalle': detalle,
    }


def _wilson(aciertos, n, z=1.96):
    """IC 95 % de Wilson para una proporción, en porcentaje."""
    if n <= 0:
        return 0.0, 0.0
    p = aciertos / n
    den = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / den
    margen = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centro - margen) * 100, min(1.0, centro + margen) * 100


def _tabla_agrupada(res, columna):
    filas = []
    for valor, g in res.groupby(columna):
        n = len(g)
        fila = {columna: valor, 'Sorteos': n}
        for k in KS:
            aciertos = int(g[f'hit{k}'].sum())
            fila[f'Top-{k}'] = aciertos
            fila[f'Top-{k} %'] = round(aciertos / n * 100, 1) if n else 0.0
        for k in (10, 15):
            aciertos = int(g[f'hit{k}'].sum())
            neto = aciertos * PAGO - n * k
            fila[f'ROI Top-{k} %'] = round(neto / (n * k) * 100, 1) if n else 0.0
            bajo, alto = _wilson(aciertos, n)
            fila[f'Top-{k} IC95% bajo'] = round(bajo, 1)
            fila[f'Top-{k} IC95% alto'] = round(alto, 1)
            fila[f'ROI Top-{k} IC95% bajo'] = round((PAGO / k) * bajo - 100, 1)
            fila[f'ROI Top-{k} IC95% alto'] = round((PAGO / k) * alto - 100, 1)
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    orden = {d: i for i, d in enumerate(DIAS_SEMANA)}
    if columna == 'dia_semana':
        tabla = tabla.sort_values(columna, key=lambda s: s.map(orden))
    else:
        tabla = tabla.sort_values(columna)
    return tabla.reset_index(drop=True)


def _mejores_horas(tabla, k, n_min):
    candidatos = tabla[tabla['Sorteos'] >= n_min].copy()
    if candidatos.empty:
        candidatos = tabla.copy()
    top = candidatos.sort_values([f'Top-{k} %', 'Sorteos'], ascending=False).head(3)
    return ', '.join(
        f"{r['hora']} ({r[f'Top-{k} %']:.1f}%)" for _, r in top.iterrows()
    )


def _resumen(nombre, res, fechas):
    n = len(res)
    mediana_hora = res.groupby('hora').size().median()
    n_min = max(5, int(np.ceil(mediana_hora * 0.5)))
    tabla_hora = _tabla_agrupada(res, 'hora')
    fila = {
        'Lotería': nombre,
        'Desde': pd.Timestamp(fechas[0]).date(),
        'Hasta': pd.Timestamp(fechas[-1]).date(),
        'Días': len(fechas),
        'Sorteos': n,
    }
    for k in KS:
        fila[f'Top-{k} %'] = round(res[f'hit{k}'].mean() * 100, 2)
    for k in (10, 15):
        aciertos = int(res[f'hit{k}'].sum())
        neto = aciertos * PAGO - n * k
        fila[f'ROI Top-{k} %'] = round(neto / (n * k) * 100, 2)
        bajo, alto = _wilson(aciertos, n)
        fila[f'Top-{k} IC95% bajo'] = round(bajo, 2)
        fila[f'Top-{k} IC95% alto'] = round(alto, 2)
        fila[f'ROI Top-{k} IC95% bajo'] = round((PAGO / k) * bajo - 100, 2)
        fila[f'ROI Top-{k} IC95% alto'] = round((PAGO / k) * alto - 100, 2)
        fila[f'Mejores horas Top-{k}'] = _mejores_horas(tabla_hora, k, n_min)
    fila['Nota'] = (f'{n_min}+ sorteos por hora para entrar en "mejores horas"')
    return pd.DataFrame([fila])


def _recomendadas(resultados):
    """Horas con ROI positivo en Top-10 y Top-15 (exploratorio)."""
    filas = []
    for r in resultados:
        tabla = r['por_hora']
        for _, fila in tabla.iterrows():
            roi10 = fila['ROI Top-10 %']
            roi15 = fila['ROI Top-15 %']
            ambos = roi10 > 0 and roi15 > 0
            filas.append({
                'Lotería': r['nombre'],
                'Hora': fila['hora'],
                'Sorteos': int(fila['Sorteos']),
                'Top-10 %': fila['Top-10 %'],
                'ROI Top-10 %': roi10,
                'Top-15 %': fila['Top-15 %'],
                'ROI Top-15 %': roi15,
                'ROI medio %': round((roi10 + roi15) / 2, 1),
                'Ambos positivos': 'Sí' if ambos else 'No',
            })
    tabla = pd.DataFrame(filas)
    # Primero las horas con ambos ROI positivos; dentro, por ROI medio.
    tabla['_orden'] = (~tabla['Ambos positivos'].eq('Sí')).astype(int)
    tabla = tabla.sort_values(
        ['_orden', 'ROI medio %'], ascending=[True, False]
    ).drop(columns='_orden')
    return tabla.reset_index(drop=True)


def _hoja_excel(writer, df, hoja, anchos=None):
    df.to_excel(writer, sheet_name=hoja, index=False)
    ws = writer.sheets[hoja]
    ws.freeze_panes = 'A2'
    for i, col in enumerate(df.columns, 1):
        letra = ws.cell(row=1, column=i).column_letter
        ancho = len(str(col)) + 2
        if anchos and col in anchos:
            ancho = anchos[col]
        ws.column_dimensions[letra].width = ancho


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dias', type=int, default=120,
                        help='días completos a evaluar (default 120)')
    parser.add_argument('--bloque', type=int, default=15,
                        help='días por bloque de walk-forward (default 15)')
    parser.add_argument('--salida', default='resultados/analisis_horas_top10_top15.xlsx')
    args = parser.parse_args(argv)

    resultados = []
    for slug, nombre in LOTERIAS:
        resultados.append(analizar_loteria(slug, nombre, args.dias, args.bloque))

    resumen = pd.concat([r['resumen'] for r in resultados], ignore_index=True)
    detalle = pd.concat(
        [r['detalle'].assign(Lotería=r['nombre']) for r in resultados],
        ignore_index=True,
    )
    detalle = detalle.rename(columns={
        'fecha': 'Fecha', 'hora': 'Hora', 'animal': 'Animal', 'num': 'Número',
        'rank': 'Rank real', 'dia_semana': 'Día',
    })
    detalle['Fecha'] = pd.to_datetime(detalle['Fecha']).dt.date
    detalle = detalle[['Lotería', 'Fecha', 'Hora', 'Día', 'Animal', 'Número', 'Rank real']]
    detalle = detalle.sort_values(['Lotería', 'Fecha', 'Hora'])

    metodologia = pd.DataFrame({
        'Tema': [
            'Ventana', 'Entrenamiento', 'Cobertura', 'Pago', 'ROI',
            'IC y "mejores horas"', 'Cautela',
        ],
        'Detalle': [
            f'Últimos {args.dias} días completos, en bloques de {args.bloque} días.',
            'Cada bloque se predice con un modelo entrenado solo con sorteos anteriores al bloque (walk-forward).',
            'Top-5/10/15/25 animales con mayor score del modelo de ranking (LightGBM binary).',
            f'{PAGO:.0f}× bruto: si acierta se cobran {PAGO:.0f} unidades por 1 apostada (incluye la apuesta).',
            'Apostando 1 unidad a cada animal de la cobertura: acierto = +PAGO−k; fallo = −k.',
            'IC 95 % de Wilson sobre la tasa de acierto. Con unos '
            f'{args.dias} sorteos por hora el margen ronda ±'
            f'{196 * np.sqrt(0.25 / max(args.dias, 1)):.1f} puntos, '
            'así que las "mejores horas" siguen siendo exploratorias.',
            'La lotería es aleatoria. Se comparan muchas horas a la vez: algún resultado positivo puede ser azar (comparaciones múltiples). No es una garantía. Selva Plus cambió a 100 animales en 2026-09: esta hoja usa el histórico de 38 animales (hasta 2026-08-30).',
        ],
    })

    os.makedirs(os.path.dirname(args.salida), exist_ok=True)
    with pd.ExcelWriter(args.salida, engine='openpyxl') as writer:
        _hoja_excel(writer, resumen, 'Resumen')
        _hoja_excel(writer, _recomendadas(resultados), 'Recomendadas')
        for r in resultados:
            hoja = r['nombre'][:31]
            _hoja_excel(writer, r['por_hora'], hoja,
                        anchos={f'Top-{k} %': 10 for k in KS})
            _hoja_excel(writer, r['por_dia'], f'{hoja} - días'[:31])
        _hoja_excel(writer, detalle, 'Detalle')
        _hoja_excel(writer, metodologia, 'Metodología')

    print(f'\nExcel guardado en: {args.salida}')
    print('\n=== RESUMEN ===')
    print(resumen.to_string(index=False))


if __name__ == '__main__':
    main()
