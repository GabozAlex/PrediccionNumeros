"""Verifica las predicciones del ranking para un día concreto.

Entrena un modelo de ranking con TODO el histórico anterior al día objetivo y
evalúa, sorteo a sorteo, si el animal real cayó dentro del Top-5/10/15/25.
No hay fuga de datos: las features de cada sorteo solo usan sorteos anteriores.

Uso:
    python3 verificar_dia.py                 # hoy
    python3 verificar_dia.py --fecha 2026-12-04
    python3 verificar_dia.py --fecha 2026-12-04 --loterias la_granjita,lotto_activo
"""

import argparse
import datetime
import os

import numpy as np
import pandas as pd

from ml_eval import cargar_loteria
from ml_ranking import _modelo_binario, construir_dataset_largo
from utils import NUM_INT_A_ANIMAL, load_and_prepare_data

KS = (1, 5, 10, 15, 25)
PAGO = 30.0
LOTERIAS = [
    ('la_granjita', 'La Granjita'),
    ('lotto_activo', 'Lotto Activo'),
    ('lotto_activo_rd', 'Lotto Activo RD'),
    ('lotto_rd_int', 'Lotto Activo Rd Int'),
]


def evaluar(slug, nombre, fecha):
    config, analizador = cargar_loteria(slug)
    datos = load_and_prepare_data(config['excel_file'], analizador)
    datos['Timestamp'] = pd.to_datetime(datos['Timestamp'])
    datos = datos.sort_values('Timestamp').reset_index(drop=True)
    datos['_fecha'] = datos['Timestamp'].dt.normalize()

    ds = construir_dataset_largo(datos, warmup=100)
    info = pd.DataFrame({
        'draw': np.arange(len(ds['datos']), dtype=int),
        'fecha': pd.to_datetime(ds['datos']['_fecha']).to_numpy(),
        'hora': ds['datos']['Hora'].astype(str).to_numpy(),
        'num': ds['datos']['Num_Int'].astype(int).to_numpy(),
    })

    target = pd.Timestamp(fecha).normalize()
    fecha_draw = info['fecha'].to_numpy()
    train_draw = fecha_draw < target
    test_draw = fecha_draw == target

    ftr = train_draw[ds['draw_idx']]
    fte = test_draw[ds['draw_idx']]
    if ftr.sum() < 1000 or not fte.any():
        print(f'[{nombre}] sin datos suficientes: train={int(ftr.sum())}, test={int(fte.sum())}')
        return None

    modelo = _modelo_binario()
    modelo.fit(ds['X'][ftr], ds['y'][ftr])
    scores = modelo.predict_proba(ds['X'][fte])[:, 1]

    df = pd.DataFrame({
        'draw': ds['draw_idx'][fte],
        'cand': ds['cand'][fte].astype(int),
        'score': scores,
        'y': ds['y'][fte].astype(int),
    })
    df = df.sort_values(['draw', 'score'], ascending=[True, False],
                        kind='mergesort').copy()
    df['rank'] = df.groupby('draw', sort=False).cumcount() + 1

    predicciones = df[df['rank'] <= 15].copy()
    predicciones['animal'] = predicciones['cand'].map(NUM_INT_A_ANIMAL)
    top15 = predicciones.sort_values(['draw', 'rank']).groupby('draw')['animal'].apply(
        lambda s: ', '.join(s)
    )

    res = df[df['y'] == 1][['draw', 'rank']].merge(info, on='draw', how='left')
    res['animal'] = res['num'].map(NUM_INT_A_ANIMAL)
    for k in KS:
        res[f'Top-{k}'] = np.where(res['rank'] <= k, 'Sí', 'No')
    res['Top-15 predichos'] = res['draw'].map(top15)
    res = res.sort_values('hora').reset_index(drop=True)

    resumen = {'Lotería': nombre, 'Fecha': target.date(), 'Sorteos': len(res)}
    for k in KS:
        aciertos = int((res['rank'] <= k).sum())
        resumen[f'Top-{k} aciertos'] = aciertos
        resumen[f'Top-{k} %'] = round(aciertos / len(res) * 100, 2)
    for k in (10, 15):
        aciertos = int((res['rank'] <= k).sum())
        neto = aciertos * PAGO - len(res) * k
        resumen[f'ROI Top-{k} %'] = round(neto / (len(res) * k) * 100, 2)
    return {'nombre': nombre, 'slug': slug, 'res': res, 'resumen': pd.DataFrame([resumen])}


def _hoja_excel(writer, df, hoja):
    df.to_excel(writer, sheet_name=hoja, index=False)
    ws = writer.sheets[hoja]
    ws.freeze_panes = 'A2'
    for i, col in enumerate(df.columns, 1):
        letra = ws.cell(row=1, column=i).column_letter
        ws.column_dimensions[letra].width = max(12, min(60, len(str(col)) + 2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fecha', default=datetime.date.today().isoformat(),
                        help='día a verificar (default: hoy)')
    parser.add_argument('--loterias', default=None,
                        help='lista separada por comas (default: todas las de 38 animales)')
    parser.add_argument('--salida', default=None,
                        help='Excel de salida (default: resultados/verificacion_<fecha>.xlsx)')
    args = parser.parse_args(argv)

    elegidas = LOTERIAS
    if args.loterias:
        pedidas = {s.strip() for s in args.loterias.split(',')}
        elegidas = [x for x in LOTERIAS if x[0] in pedidas]

    resultados = []
    for slug, nombre in elegidas:
        r = evaluar(slug, nombre, args.fecha)
        if r is not None:
            resultados.append(r)

    if not resultados:
        raise SystemExit('No se pudo evaluar ninguna lotería.')

    resumen = pd.concat([r['resumen'] for r in resultados], ignore_index=True)
    print('\n=== RESUMEN DEL DÍA ===')
    print(resumen.to_string(index=False))

    for r in resultados:
        print(f"\n=== {r['nombre']} ===")
        cols = ['Hora', 'Real', 'Rank', 'Top-10', 'Top-15', 'Top-15 predichos']
        print(r['res'].rename(columns={
            'hora': 'Hora', 'animal': 'Real', 'rank': 'Rank',
        })[cols].to_string(index=False))

    salida = args.salida or f'resultados/verificacion_{args.fecha}.xlsx'
    os.makedirs(os.path.dirname(salida), exist_ok=True)
    with pd.ExcelWriter(salida, engine='openpyxl') as writer:
        _hoja_excel(writer, resumen, 'Resumen')
        for r in resultados:
            _hoja_excel(writer, r['res'], r['nombre'][:31])
    print(f'\nExcel guardado en: {salida}')


if __name__ == '__main__':
    main()
