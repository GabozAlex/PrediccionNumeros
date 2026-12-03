"""
Validacion prospectiva de verdad: el modelo se entrena SOLO con sorteos hasta
`--corte` y se evalua sobre sorteos reales posteriores que nunca vio.

No es walk-forward con reentrenamiento: es el modelo congelado en una fecha, tal
como se usaria en produccion. Sirve para responder "¿el patron sigue existiendo
con datos nuevos?" sin esperar meses.

Uso:
    python3 ml_prospectivo.py --loteria la_granjita --corte 2026-06-12 --pago 30
    python3 ml_prospectivo.py --loteria la_granjita --corte 2026-06-12 --pago 32 --guardar

El `--pago` es el multiplicador bruto por animal acertado (incluye la apuesta).
Con pago 30x, cubrir k animales exige acertar mas de k/30 para no perder.
"""

import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.stats import binom

from ml_eval import bootstrap_media_ic, cargar_loteria, ranks_estadisticos
from ml_ranking import _modelo_binario, construir_dataset_largo
from utils import load_and_prepare_data

KS = (1, 2, 3, 5, 10, 15, 20, 25, 30)


def evaluar_ranking(verdad, n_clases, pago=30.0, ks=KS, bootstrap=2000):
    """Tasas de acierto y ROI por k, con IC 95 % del ROI por block bootstrap de dias."""
    filas = {}
    for k in ks:
        hit = (verdad['rank'] < k).to_numpy()
        p = float(hit.mean())
        roi = p * pago / k - 1
        fila = {
            'top': p,
            'markov': float((verdad['rank_markov'] < k).mean()),
            'freq': float((verdad['rank_freq'] < k).mean()),
            'azar': k / n_clases,
            'roi': roi,
            'aciertos': int(hit.sum()),
            'n': int(len(hit)),
        }
        if bootstrap:
            beneficio = hit.astype(float) * pago - k
            lo, hi = bootstrap_media_ic(
                verdad['fecha'].to_numpy(), beneficio, bootstrap
            )
            fila['roi_lo'], fila['roi_hi'] = lo / k, hi / k
            top_lo, top_hi = bootstrap_media_ic(
                verdad['fecha'].to_numpy(), hit.astype(float), bootstrap
            )
            fila['top_lo'], fila['top_hi'] = top_lo, top_hi
        else:
            fila['roi_lo'] = fila['roi_hi'] = float('nan')
            fila['top_lo'] = fila['top_hi'] = float('nan')
        filas[k] = fila
    return filas


def economia(verdad, pago=30.0, ks=(5, 10, 15, 20, 25)):
    """Apuesta 1 unidad por cada animal del Top-k: neto, ROI, racha y drawdown."""
    filas = []
    for k in ks:
        hit = (verdad['rank'] < k).to_numpy()
        neto = np.where(hit, pago - k, -k)
        acum = np.cumsum(neto)
        racha = max((len(list(g)) for v, g in itertools.groupby(hit) if not v), default=0)
        filas.append({
            'k': k,
            'aciertos': int(hit.sum()),
            'neto': float(neto.sum()),
            'roi': float(neto.sum() / (k * len(hit))),
            'racha_max': racha,
            'drawdown_max': float((np.maximum.accumulate(acum) - acum).max()),
        })
    return pd.DataFrame(filas)


def modo_ganancia_fija(verdad, pago=30.0, ks=(5, 10, 15, 20, 25)):
    """Reparte 1 unidad total entre k animales: cuanto gana si acierta y si falla."""
    n = len(verdad)
    filas = []
    for k in ks:
        p = float((verdad['rank'] < k).mean())
        gana = pago / k - 1
        ev = p * gana - (1 - p)
        # El total queda negativo si los aciertos < n*k/pago.
        p_total_negativo = float(binom.cdf(int(np.ceil(n * k / pago)) - 1, n, p))
        filas.append({
            'k': k, 'p': p, 'si_acierta': gana, 'ev': ev,
            'p_total_negativo': p_total_negativo,
        })
    return pd.DataFrame(filas)


def main(argv=None):
    p = argparse.ArgumentParser(description='Validacion prospectiva con modelo congelado')
    p.add_argument('--loteria', default='la_granjita')
    p.add_argument('--corte', required=True, help='ultima fecha de entrenamiento (YYYY-MM-DD)')
    p.add_argument('--pago', type=float, default=30.0, help='multiplicador bruto (30 = 30x)')
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--guardar', action='store_true', help='guardar tabla en resultados/')
    args = p.parse_args(argv)

    corte = pd.Timestamp(args.corte)
    config, analizador = cargar_loteria(args.loteria)
    print(f"Cargando {args.loteria}…")
    datos = load_and_prepare_data(config['excel_file'], analizador)
    datos = datos.sort_values('Timestamp').reset_index(drop=True)
    ds = construir_dataset_largo(datos, warmup=100)

    fechas = pd.to_datetime(ds['datos']['Fecha'])
    train = (fechas <= corte).to_numpy()
    test = ~train
    if not test.any():
        raise SystemExit(f"No hay sorteos posteriores a {corte}")
    print(f"Sorteos: train={train.sum():,} · test={test.sum():,} · "
          f"filas largas test={test[ds['draw_idx']].sum():,}")

    filas_train = train[ds['draw_idx']]
    filas_test = test[ds['draw_idx']]
    modelo = _modelo_binario()
    modelo.fit(ds['X'][filas_train], ds['y'][filas_train])
    scores = np.log(np.clip(modelo.predict_proba(ds['X'][filas_test])[:, 1], 1e-12, 1.0))

    tab = pd.DataFrame({
        'draw': ds['draw_idx'][filas_test],
        'score': scores,
        'y': ds['y'][filas_test],
    })
    tab['rank'] = tab.groupby('draw')['score'].rank(method='average', ascending=False)
    verdad = tab[tab['y'] == 1].copy()
    verdad['fecha'] = fechas.iloc[verdad['draw']].to_numpy()
    verdad['rank'] -= 1
    verdad = verdad.sort_values('fecha').reset_index(drop=True)

    rmk, rfr = ranks_estadisticos(ds['datos'], n_clases=ds['n_clases'])
    verdad['rank_markov'] = rmk[verdad['draw'].to_numpy()]
    verdad['rank_freq'] = rfr[verdad['draw'].to_numpy()]

    n = len(verdad)
    print(f"\nTest: {n:,} sorteos ({verdad['fecha'].min().date()} → {verdad['fecha'].max().date()})")
    print(f"Pago asumido: {args.pago:g}x · azar Top-25 = {25/ds['n_clases']*100:.2f}%")

    res = evaluar_ranking(verdad, ds['n_clases'], args.pago, bootstrap=args.bootstrap)
    print(f"\n{'k':>3} {'modelo':>9} {'IC95':>16} {'markov':>9} {'freq':>9} {'azar':>9} "
          f"{'p*':>7} {'ROI':>8} {'IC95 ROI':>18}")
    for k, m in res.items():
        print(f"{k:>3} {m['top']*100:>8.2f}% [{m['top_lo']*100:>6.1f}% {m['top_hi']*100:>6.1f}%] "
              f"{m['markov']*100:>8.2f}% {m['freq']*100:>8.2f}% "
              f"{m['azar']*100:>8.2f}% {k/args.pago*100:>6.2f}% {m['roi']*100:>7.1f}% "
              f"[{m['roi_lo']*100:>6.1f}% {m['roi_hi']*100:>6.1f}%]")

    print("\nTop-25 por mes (modelo vs Markov):")
    for per, g in verdad.groupby(verdad['fecha'].dt.to_period('M')):
        print(f"  {per}: n={len(g):>3}  top5={(g['rank'] < 5).mean()*100:5.1f}%  "
              f"top25={(g['rank'] < 25).mean()*100:5.1f}%  "
              f"markov25={(g['rank_markov'] < 25).mean()*100:5.1f}%")

    eco = economia(verdad, args.pago).copy()
    eco['roi'] = eco['roi'] * 100
    print(f"\nEconomia a {args.pago:g}x (1 unidad por animal):")
    print(eco.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    fija = modo_ganancia_fija(verdad, args.pago).copy()
    for c in ('p', 'si_acierta', 'ev', 'p_total_negativo'):
        fija[c] = fija[c] * 100
    print("\nGanancia fija (repartir 1 unidad total por sorteo, %):")
    print(fija.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    if args.guardar:
        ruta = f"resultados/prospectivo_{args.loteria}_{args.corte}.csv"
        pd.DataFrame([
            {'k': k, **{c: m[c] for c in ('top', 'top_lo', 'top_hi', 'markov', 'freq',
                                          'azar', 'roi', 'roi_lo', 'roi_hi')}}
            for k, m in res.items()
        ]).to_csv(ruta, index=False)
        print(f"\nGuardado en {ruta}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
