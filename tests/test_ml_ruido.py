"""Test de ruido: sin señal, ningún método debe superar el azar de forma significativa.

Estos tests protegen contra la reintroducción de fuga de datos. Si alguien vuelve a
calcular una feature con el resultado del propio sorteo, el "acierto" subirá y aquí
fallará.
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loteria_ml import MLModelHandler
from ml_eval import bootstrap_media_ic, ranks_estadisticos, topk_desde_ranks

N_CLASES = 37
TOP_K = 25
P_AZAR = TOP_K / N_CLASES


class _NullLogger:
    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass

    def error(self, *a, **k):
        pass


def _datos_uniformes(n=6000, semilla=0):
    """Sorteos independientes y uniformes: no hay ninguna señal que encontrar."""
    rng = np.random.default_rng(semilla)
    nums = rng.integers(0, N_CLASES, size=n)
    horas = [f'{h:02d}:00:00' for h in range(8, 20)]
    dias = pd.to_datetime('2025-01-01') + pd.to_timedelta(np.arange(n) // 12, unit='D')
    return pd.DataFrame({
        'Fecha': dias,
        'Hora': [horas[i % 12] for i in range(n)],
        'Num_Int': nums,
    })


def _error_estandar(p, n):
    return float(np.sqrt(p * (1 - p) / n))


def test_markov_no_supera_el_azar_con_datos_uniformes():
    datos = _datos_uniformes(6000, semilla=1)
    ranks, _ = ranks_estadisticos(datos, n_clases=N_CLASES)
    ranks = ranks[200:]
    m = topk_desde_ranks(ranks)

    tolerancia = 2 * _error_estandar(P_AZAR, len(ranks))
    assert abs(m['top25'] - P_AZAR) <= tolerancia, (
        f"Markov dio {m['top25']:.2%} sobre datos sin señal; azar={P_AZAR:.2%}, "
        f"tolerancia=±{tolerancia:.2%}"
    )


def test_markov_cae_al_azar_al_barajar_los_resultados():
    datos = _datos_uniformes(4000, semilla=2)
    rng = np.random.default_rng(3)
    barajado = datos.copy()
    barajado['Num_Int'] = rng.permutation(barajado['Num_Int'].to_numpy())

    ranks, _ = ranks_estadisticos(barajado, n_clases=N_CLASES)
    ranks = ranks[200:]
    m = topk_desde_ranks(ranks)

    tolerancia = 2 * _error_estandar(P_AZAR, len(ranks))
    assert abs(m['top25'] - P_AZAR) <= tolerancia


def test_bootstrap_ic_contiene_la_media_y_es_positivo():
    rng = np.random.default_rng(4)
    n = 2400
    fechas = pd.to_datetime('2025-01-01') + pd.to_timedelta(np.arange(n) // 12, unit='D')
    valores = rng.integers(0, 2, size=n).astype(float)

    lo, hi = bootstrap_media_ic(fechas, valores, n_boot=400)
    assert lo is not None and hi is not None
    assert lo <= valores.mean() <= hi
    assert hi > lo


def test_aviso_detecta_modelo_desactualizado():
    """El aviso de la UI debe distinguir un modelo al día de uno que no incluye lo último."""
    from ui.widgets.prediction import PredictionTab

    assert PredictionTab._modelo_desactualizado(
        '2025-01-01 12:00:00', {'fecha': '2025-01-02'}
    )
    assert not PredictionTab._modelo_desactualizado(
        '2025-01-02 12:00:00', {'fecha': '2025-01-02'}
    )
    assert not PredictionTab._modelo_desactualizado(None, {'fecha': '2025-01-02'})


def test_modelo_entrenado_con_features_viejas_se_ignora(tmp_path):
    """Un .pkl de antes de la limpieza no debe usarse: daría error de forma."""
    handler = MLModelHandler({'modelos_dir': str(tmp_path)}, _NullLogger())
    version = '20200101_000000'

    joblib.dump({'features': ['Num_Int_Prev'], 'le_y': None},
                tmp_path / f'random_forest_{version}_meta.pkl')
    joblib.dump({'pipeline_falso': True}, tmp_path / f'random_forest_{version}.pkl')
    (tmp_path / '_ultimo_random_forest.json').write_text(
        '{"version": "20200101_000000", "modelo": "random_forest"}', encoding='utf-8'
    )

    assert handler.cargar_modelo_entrenado('random_forest') is None
