"""
Evaluación walk-forward de modelos ML contra baseline y métodos estadísticos.

Uso:
    python ml_eval.py --loteria la_granjita
    python ml_eval.py --loteria la_granjita --modelos random_forest,xgboost --splits 3
    python ml_eval.py --loteria la_granjita --excluir Hora_Num,Mes   # ablación
    python ml_eval.py --loteria la_granjita --bootstrap 0 --no-registro

El corte es SIEMPRE temporal: cada fold entrena solo con fechas anteriores al
bloque de test. Ninguna métrica es in-sample. Los IC se calculan por block
bootstrap de días y cada corrida se anota en resultados/experimentos.csv.
"""

import argparse
import csv
import hashlib
import importlib
import os
import subprocess
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime
import io

import numpy as np
import pandas as pd

from loteria_ml import (
    MODEL_REGISTRY,
    MLModelHandler,
    construir_modelo,
    modelos_disponibles,
)
from utils import load_and_prepare_data


LOTERIAS = {
    'la_granjita': 'la_granjita',
    'lotto_activo': 'lotto_activo',
    'lotto_activo_rd': 'lotto_activo_rd',
    'lotto_rd_int': 'lotto_rd_int',
    'lotto_activo_unificado': 'lotto_activo_unificado',
    'selva_plus': 'selva_plus',
}

KS = (5, 10, 15, 25, 38)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cargar_loteria(slug):
    mod = importlib.import_module(LOTERIAS[slug])
    return mod.CONFIG, mod.analizador


def folds_por_fecha(fechas, n_splits=3):
    """Folds de ventana expansiva, no solapados, por fecha."""
    serie = pd.to_datetime(pd.Series(np.asarray(fechas)))
    unicas = np.array(sorted(serie.unique()))
    if len(unicas) < n_splits + 2:
        raise ValueError(f"Muy pocas fechas ({len(unicas)}) para {n_splits} folds")

    bordes = [int(len(unicas) * (j + 1) / (n_splits + 1)) for j in range(n_splits)]
    folds = []
    for j, pos in enumerate(bordes):
        corte = unicas[pos]
        fin = unicas[bordes[j + 1]] if j + 1 < len(bordes) else None
        train = np.asarray(serie < corte)
        test = np.asarray(serie >= corte)
        if fin is not None:
            test = test & np.asarray(serie < fin)
        folds.append((train, test))
    return folds


def _rank_of(real, scores, n_clases=37):
    """Rank (0-based, empates al promedio) del valor real sobre las n_clases.

    Los valores no observados comparten score 0; se les asigna el rank promedio
    del grupo de empate para no regalar aciertos cuando el soporte es pequeño.
    """
    if not scores:
        return 10 ** 9
    valor = scores.get(real, 0.0)
    greater = sum(1 for v in scores.values() if v > valor)
    iguales_observados = sum(1 for k, v in scores.items() if v == valor and k != real)
    no_observados = (n_clases - len(scores)) if valor == 0.0 else 0
    return greater + (iguales_observados + no_observados) / 2.0


def ranks_estadisticos(datos, n_clases=None):
    """Rank del resultado real para Markov(1) y Frecuencia acumulada, causal."""
    nums = datos['Num_Int'].astype(int).to_numpy()
    fechas = pd.to_datetime(datos['Fecha']).to_numpy()
    if n_clases is None:
        n_clases = int(max(nums.max(), 37) + 1)

    trans = {}
    freq = {}
    ranks_markov = np.empty(len(nums), dtype=float)
    ranks_freq = np.empty(len(nums), dtype=float)

    for i, real in enumerate(nums):
        prev = nums[i - 1] if i > 0 else None
        misma_fecha = i > 0 and fechas[i] == fechas[i - 1]

        if prev is not None and misma_fecha and trans.get(prev):
            scores = trans[prev]
        else:
            scores = freq

        ranks_markov[i] = _rank_of(real, scores, n_clases)
        ranks_freq[i] = _rank_of(real, freq, n_clases)

        if prev is not None and misma_fecha:
            trans.setdefault(prev, {})
            trans[prev][real] = trans[prev].get(real, 0) + 1
        freq[real] = freq.get(real, 0) + 1

    return ranks_markov, ranks_freq


def topk_desde_ranks(ranks, ks=KS):
    ranks = np.asarray(ranks, dtype=float)
    n = len(ranks)
    return {f'top{k}': float((ranks < k).sum() / n) if n else 0.0 for k in ks}


def metricas_desde_proba(y_idx, proba, ks=KS):
    """Top-k + logloss a partir de una matriz (n, n_clases) ya alineada por índice de clase."""
    y_idx = np.asarray(y_idx, dtype=int)
    proba = np.asarray(proba, dtype=float)
    n = len(y_idx)
    if n == 0:
        return {'n': 0}
    p_true = proba[np.arange(n), y_idx]
    out = {
        'n': n,
        'logloss': float(-np.mean(np.log(np.clip(p_true, 1e-12, 1.0)))),
    }
    greater = (proba > p_true[:, None]).sum(axis=1)
    for k in ks:
        out[f'top{k}'] = float((greater < k).mean())
    return out


def ranks_desde_proba(proba, y_idx):
    """Rank (0 = mejor) de la clase real en cada fila. Mismo criterio que las métricas."""
    proba = np.asarray(proba, dtype=float)
    y_idx = np.asarray(y_idx, dtype=int)
    p_true = proba[np.arange(len(y_idx)), y_idx]
    return (proba > p_true[:, None]).sum(axis=1)


def bootstrap_media_ic(fechas, valores, n_boot=2000, seed=42):
    """IC 95 % de una media por block bootstrap de FECHAS.

    Se remuestrean días completos, no filas sueltas: los sorteos de un mismo día
    están correlacionados y un bootstrap por fila subestimaría el error.
    """
    valores = np.asarray(valores, dtype=float)
    if len(valores) == 0 or n_boot <= 0:
        return None, None

    dias = pd.to_datetime(pd.Series(np.asarray(fechas))).dt.normalize().to_numpy()
    unicos, inverso = np.unique(dias, return_inverse=True)
    n_dias = len(unicos)
    if n_dias < 5:
        return None, None

    sumas = np.bincount(inverso, weights=valores, minlength=n_dias)
    cuentas = np.bincount(inverso, minlength=n_dias).astype(float)
    rng = np.random.default_rng(seed)
    medias = np.empty(n_boot)
    for b in range(n_boot):
        sel = rng.integers(0, n_dias, n_dias)
        medias[b] = sumas[sel].sum() / cuentas[sel].sum()
    lo, hi = np.percentile(medias, [2.5, 97.5])
    return float(lo), float(hi)


def _commit_actual():
    try:
        salida = subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
        )
        return salida.decode().strip()
    except Exception:
        return ''


def registrar_experimento(resultados, args, features, n_clases):
    """Añade una fila por modelo a resultados/experimentos.csv (comparación entre versiones)."""
    ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resultados', 'experimentos.csv')
    os.makedirs(os.path.dirname(ruta), exist_ok=True)

    campos = [
        'fecha', 'commit', 'loteria', 'splits', 'n_features', 'features_hash',
        'modelo', 'top5', 'top10', 'top25', 'logloss', 'ic25_lo', 'ic25_hi', 'notas',
    ]
    nuevo = not os.path.exists(ruta)
    hash_features = hashlib.sha1(','.join(features).encode('utf-8')).hexdigest()[:12]
    ahora = datetime.now().isoformat(timespec='seconds')
    notas = f"excluidas:{args.excluir}" if args.excluir else ''

    with open(ruta, 'a', newline='', encoding='utf-8') as fh:
        escritor = csv.DictWriter(fh, fieldnames=campos)
        if nuevo:
            escritor.writeheader()
        for nombre, m in resultados.items():
            escritor.writerow({
                'fecha': ahora,
                'commit': _commit_actual(),
                'loteria': args.loteria,
                'splits': args.splits,
                'n_features': len(features),
                'features_hash': hash_features,
                'modelo': nombre,
                'top5': round(m.get('top5', float('nan')), 6),
                'top10': round(m.get('top10', float('nan')), 6),
                'top25': round(m.get('top25', float('nan')), 6),
                'logloss': round(m.get('logloss', float('nan')), 6),
                'ic25_lo': round(m['ic25'][0], 6) if m.get('ic25') and m['ic25'][0] is not None else '',
                'ic25_hi': round(m['ic25'][1], 6) if m.get('ic25') and m['ic25'][1] is not None else '',
                'notas': notas,
            })
    return ruta


def markov_proba_causal(datos, n_clases):
    """Matriz (n, n_clases) con P(siguiente | anterior), calculada solo con pasado.

    Si cambia el día (o no hay historial), cae a la frecuencia acumulada; si aún no
    hay nada, a uniforme.
    """
    nums = datos['Num_Int'].astype(int).to_numpy()
    fechas = pd.to_datetime(datos['Fecha']).to_numpy()
    mat = np.zeros((len(nums), n_clases), dtype=float)
    trans = {}
    global_counts = np.zeros(n_clases, dtype=float)

    for i, real in enumerate(nums):
        prev = nums[i - 1] if i > 0 else None
        misma_fecha = i > 0 and fechas[i] == fechas[i - 1]

        fila = None
        if prev is not None and misma_fecha and trans.get(prev):
            fila = np.zeros(n_clases, dtype=float)
            for clase, conteo in trans[prev].items():
                fila[clase] = conteo
        if fila is None or fila.sum() == 0:
            fila = global_counts.copy()
        if fila.sum() == 0:
            fila = np.ones(n_clases, dtype=float)
        mat[i] = fila / fila.sum()

        if prev is not None and misma_fecha:
            trans.setdefault(prev, {})
            trans[prev][real] = trans[prev].get(real, 0) + 1
        global_counts[real] += 1

    return mat


def _nuevo_acumulador():
    return {'n': 0, 'hits': {k: 0.0 for k in KS}, 'logloss': 0.0, 'n_logloss': 0}


def _acumular(acc, metricas):
    n = metricas.get('n', 0)
    if not n:
        return
    acc['n'] += n
    for k in KS:
        acc['hits'][k] += metricas.get(f'top{k}', 0.0) * n
    if 'logloss' in metricas:
        acc['logloss'] += metricas['logloss'] * n
        acc['n_logloss'] += n


def _finalizar(acc):
    n = acc['n'] or 1
    out = {f'top{k}': acc['hits'][k] / n for k in KS}
    out['n'] = acc['n']
    out['logloss'] = acc['logloss'] / acc['n_logloss'] if acc['n_logloss'] else float('nan')
    return out


# ---------------------------------------------------------------------------
# Evaluación de modelos
# ---------------------------------------------------------------------------

def evaluar_modelo(slug, handler, X, Y, folds, classes, verbose=True, proba_full=None):
    """Evalúa un modelo por folds. Si `proba_full` se pasa, se rellena con las probabilidades."""
    acc = _nuevo_acumulador()
    for j, (train_mask, test_mask) in enumerate(folds, 1):
        X_train, Y_train = X.loc[train_mask], Y[train_mask]
        X_test, Y_test = X.loc[test_mask], Y[test_mask]
        if len(X_train) == 0 or len(X_test) == 0:
            continue
        modelo = construir_modelo(slug)
        pipe = handler.crear_pipeline_ml(modelo)
        pipe.fit(X_train, Y_train)
        proba = pipe.predict_proba(X_test)
        if proba_full is not None:
            idx_test = np.where(test_mask)[0]
            columnas = np.asarray(pipe.classes_).astype(int)
            proba_full[np.ix_(idx_test, columnas)] = proba
        m = handler._metricas_topk(np.asarray(Y_test), proba, np.asarray(pipe.classes_))
        _acumular(acc, m)
        if verbose:
            print(f"    fold {j}: train={len(X_train):>5} test={len(X_test):>5} "
                  f"top25={m.get('top25', 0):.2%} logloss={m.get('logloss', float('nan')):.4f}")
    return _finalizar(acc)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluación walk-forward de modelos ML")
    parser.add_argument('--loteria', default='la_granjita', choices=sorted(LOTERIAS))
    parser.add_argument('--modelos', default='random_forest,extra_trees,xgboost,lightgbm,hist_gradient_boosting',
                        help="lista separada por comas o 'todos'")
    parser.add_argument('--splits', type=int, default=3)
    parser.add_argument('--limite', type=int, default=0, help="usar solo las últimas N filas (rápido)")
    parser.add_argument('--excluir', default='',
                        help="features a quitar del modelo, separadas por comas (para ablaciones)")
    parser.add_argument('--bootstrap', type=int, default=2000,
                        help="remuestreos por fecha para el IC 95%% (0 = sin IC)")
    parser.add_argument('--no-registro', action='store_true',
                        help="no escribir la corrida en resultados/experimentos.csv")
    parser.add_argument('--guardar', action='store_true', help="entrenar y guardar el modelo final")
    args = parser.parse_args(argv)

    disponibles = modelos_disponibles()
    if args.modelos == 'todos':
        slugs = list(MODEL_REGISTRY)
    else:
        slugs = [s.strip() for s in args.modelos.split(',') if s.strip()]

    desconocidos = [s for s in slugs if s not in MODEL_REGISTRY]
    if desconocidos:
        print(f"Modelos desconocidos: {desconocidos}")
        print(f"Registrados: {list(MODEL_REGISTRY)}")
        return 1
    no_disponibles = [s for s in slugs if s not in disponibles]
    if no_disponibles:
        print(f"Omitidos (dependencia no instalada): {no_disponibles}")
        slugs = [s for s in slugs if s in disponibles]
    if not slugs:
        print("No hay modelos que evaluar.")
        return 1

    print("=" * 78)
    print(f"  EVALUACIÓN WALK-FORWARD · {args.loteria} · splits={args.splits}")
    print("=" * 78)

    config, analizador = cargar_loteria(args.loteria)
    with redirect_stdout(io.StringIO()):
        datos = load_and_prepare_data(config['excel_file'], analizador)
    if args.limite:
        datos = datos.tail(args.limite).reset_index(drop=True)

    handler = MLModelHandler(config, analizador.logger)
    excluidas = [c.strip() for c in args.excluir.split(',') if c.strip()]
    if excluidas:
        handler.numeric_features = [c for c in handler.numeric_features if c not in excluidas]
        handler.categorical_features = [c for c in handler.categorical_features if c not in excluidas]
        print(f"  Excluidas {len(excluidas)} features: {excluidas}\n")
    X, Y, le_y, _, _, _ = handler.preparar_datos_ml_completo(datos)

    fechas = pd.to_datetime(datos.loc[X.index, 'Fecha'])
    sub_datos = datos.loc[X.index].reset_index(drop=True)
    X = X.reset_index(drop=True)
    Y = np.asarray(Y)
    fechas = fechas.reset_index(drop=True)
    folds = folds_por_fecha(fechas, args.splits)
    test_global = np.zeros(len(X), dtype=bool)
    for _, test_mask in folds:
        test_global |= test_mask

    n_clases = len(le_y.classes_)
    print(f"\n  registros={len(datos)}  features={X.shape[1]}  clases={n_clases}")
    print(f"  rango={fechas.min().date()} → {fechas.max().date()}  test_total={int(test_global.sum())}\n")

    resultados = {}

    # --- Referencias (todo en espacio codificado 0..n_clases-1)
    sub_enc = sub_datos.copy()
    sub_enc['Num_Int'] = Y
    ranks_mk, ranks_fr = ranks_estadisticos(sub_enc, n_clases=n_clases)
    idx_test = np.where(test_global)[0]
    y_idx_test = Y[idx_test]
    fechas_test = fechas.iloc[idx_test]
    detalle = {}

    resultados['Baseline (azar)'] = {f'top{k}': min(k, n_clases) / n_clases for k in KS}
    resultados['Baseline (azar)'].update({'n': int(test_global.sum()), 'logloss': float(np.log(n_clases))})

    hits_mk = (np.asarray(ranks_mk)[idx_test] < 25).astype(float)
    resultados['Markov (1er orden)'] = topk_desde_ranks(ranks_mk[idx_test])
    resultados['Markov (1er orden)']['n'] = int(test_global.sum())

    hits_fr = (np.asarray(ranks_fr)[idx_test] < 25).astype(float)
    resultados['Frecuencia acumulada'] = topk_desde_ranks(ranks_fr[idx_test])
    resultados['Frecuencia acumulada']['n'] = int(test_global.sum())

    # --- Modelos
    mk_mat = markov_proba_causal(sub_enc, n_clases)
    detalle['Markov (1er orden)'] = (
        hits_mk,
        -np.log(np.clip(mk_mat[idx_test, y_idx_test], 1e-12, 1.0)),
    )
    detalle['Frecuencia acumulada'] = (hits_fr, None)

    for slug in slugs:
        print(f"  Entrenando {MODEL_REGISTRY[slug]['label']}…")
        t0 = time.time()
        proba_full = np.zeros((len(X), n_clases), dtype=float)
        label = MODEL_REGISTRY[slug]['label']
        resultados[label] = evaluar_modelo(
            slug, handler, X, Y, folds, le_y.classes_, proba_full=proba_full
        )
        print(f"    → {time.time() - t0:.1f}s")

        proba_test = proba_full[idx_test]
        detalle[label] = (
            (ranks_desde_proba(proba_test, y_idx_test) < 25).astype(float),
            -np.log(np.clip(proba_test[np.arange(len(y_idx_test)), y_idx_test], 1e-12, 1.0)),
        )

        # --- Ensemble con Markov (promedio de probabilidades)
        for alpha in (0.5, 0.7):
            combinada = alpha * proba_full + (1.0 - alpha) * mk_mat
            nombre = f"{label} + Markov α={alpha}"
            resultados[nombre] = metricas_desde_proba(y_idx_test, combinada[idx_test])
            comb_test = combinada[idx_test]
            detalle[nombre] = (
                (ranks_desde_proba(comb_test, y_idx_test) < 25).astype(float),
                -np.log(np.clip(comb_test[np.arange(len(y_idx_test)), y_idx_test], 1e-12, 1.0)),
            )

    # --- Intervalos de confianza (block bootstrap por fecha)
    if args.bootstrap > 0:
        for nombre, (hits, logloss) in detalle.items():
            resultados[nombre]['ic25'] = bootstrap_media_ic(fechas_test, hits, args.bootstrap)
            if logloss is not None:
                resultados[nombre]['ic_logloss'] = bootstrap_media_ic(fechas_test, logloss, args.bootstrap)

    # --- Tabla
    baseline25 = resultados['Baseline (azar)']['top25']
    print("\n" + "=" * 96)
    print(f"  {'Modelo':<34} {'Top-5':>8} {'Top-10':>8} {'Top-25':>8} {'IC95 Top-25':>17} {'LogLoss':>9}")
    print("  " + "-" * 92)
    for nombre, m in resultados.items():
        ic = m.get('ic25')
        if ic and ic[0] is not None:
            ic_txt = f"[{ic[0]*100:5.2f}–{ic[1]*100:5.2f}]"
        else:
            ic_txt = "—"
        print(f"  {nombre:<34} {m['top5']*100:>7.2f}% {m['top10']*100:>7.2f}% "
              f"{m['top25']*100:>7.2f}% {ic_txt:>17} {m.get('logloss', float('nan')):>9.4f}")
    print("=" * 96)
    print(f"  Azar en Top-25: {baseline25*100:.2f}%. Dos modelos con IC solapado están empatados.")
    print(f"  Regla de decisión: una mejora < 1,8 puntos (2 errores estándar) es ruido.\n")

    if not args.no_registro:
        ruta = registrar_experimento(
            resultados, args,
            features=handler.numeric_features + handler.categorical_features,
            n_clases=n_clases,
        )
        print(f"  Registrado en {os.path.relpath(ruta)}\n")

    if args.guardar:
        print("  Entrenando y guardando modelos finales…")
        for slug in slugs:
            try:
                with redirect_stdout(io.StringIO()):
                    _, metricas = analizador.entrenar_modelo(slug, datos)
                print(f"    ✓ {MODEL_REGISTRY[slug]['label']:<26} top25={metricas['top25']:.2%}")
            except Exception as e:
                print(f"    ✗ {MODEL_REGISTRY[slug]['label']}: {e}")
        print()

    return 0


if __name__ == '__main__':
    sys.exit(main())
