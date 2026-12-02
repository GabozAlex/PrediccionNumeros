"""Tests del pipeline de Machine Learning: registry, features seguras, evaluación temporal."""

import os
import shutil
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loteria_base import Loteria
from loteria_ml import (
    MODEL_REGISTRY,
    MLModelHandler,
    SAFE_CATEGORICAL_FEATURES,
    SAFE_NUMERIC_FEATURES,
    construir_modelo,
    modelos_disponibles,
)
from utils import ANIMAL_A_NUM_INT, ANIMALES_38, GRUPOS_ANIMALES

MODELOS_DIR = '/tmp/test_ml_modelos'


def _config():
    return {
        'animales': ANIMALES_38,
        'grupos_animales': GRUPOS_ANIMALES,
        'logger_name': 'test_ml',
        'max_numero': 37,
        'modelos_dir': MODELOS_DIR,
        'excel_file': '/tmp/test_ml_data.xlsx',
    }


def _synthetic_data(n_dias=45, semilla=7):
    np.random.seed(semilla)
    horas = [f'{h:02d}:00:00' for h in range(8, 20)]
    animales = ANIMALES_38[:20]
    rows = []
    for d in range(n_dias):
        fecha = datetime(2026, 1, 1).date()
        fecha = pd.Timestamp(fecha) + pd.Timedelta(days=d)
        for h in horas:
            animal = np.random.choice(animales)
            rows.append({
                'Fecha': fecha.date(),
                'Hora': h,
                'Animal': animal,
                'Numero': ANIMALES_38.index(animal),
                'Num_Int': ANIMAL_A_NUM_INT[animal],
                'Timestamp': pd.to_datetime(f"{fecha.date()} {h}"),
                'Solo_hora': datetime.strptime(h, '%H:%M:%S').strftime('%I:%M %p').lstrip('0'),
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope='module')
def handler():
    return MLModelHandler(_config(), logger=_NullLogger())


class _NullLogger:
    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass

    def error(self, *a, **k):
        pass


@pytest.fixture(scope='module')
def datos_feat():
    loteria = Loteria(_config())
    return loteria.agregar_caracteristicas_avanzadas(_synthetic_data())


# ---------------------------------------------------------------------------

def test_registry_bien_formado():
    assert MODEL_REGISTRY
    for slug, info in MODEL_REGISTRY.items():
        assert 'label' in info and 'builder' in info
        assert callable(info['builder'])
    disponibles = modelos_disponibles()
    assert 'random_forest' in disponibles


def test_features_seguras_no_incluyen_leakage():
    """Ninguna feature puede depender del resultado del sorteo a predecir."""
    prohibidas = {
        'Dif_Ciclica_N', 'Diferencia_Ciclica', 'Repite_Num', 'Mismo_Num_3',
        'Racha_Num', 'Repite_Animal', 'Mismo_Animal_3_Sorteos',
        'Prob_Trans_Markov', 'Prob_Hist_Hora', 'Prob_Hist_Dia', 'Prob_Num_Hora',
        'Prob_Cooc', 'Frecuencia_10', 'Frecuencia_Animal_10',
        'Sorteos_Desde_Aparicion', 'Gap_Num', 'Lift_Dia', 'Freq_Dia_Num',
        'Color_Numero', 'Paridad_Numero', 'Grupo_Ruleta', 'Num_Int',
    }
    features = set(SAFE_NUMERIC_FEATURES) | set(SAFE_CATEGORICAL_FEATURES)
    assert features.isdisjoint(prohibidas)
    assert 'Num_Int_Prev' in features  # el lag sí es válido


def test_pipeline_fit_y_proba(handler, datos_feat):
    X, Y, le_y, _, _, _ = handler.preparar_datos_ml_completo(datos_feat)
    pipe = handler.crear_pipeline_ml(construir_modelo('random_forest'))
    pipe.fit(X, Y)
    proba = pipe.predict_proba(X.head(5))
    assert proba.shape == (5, len(le_y.classes_))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_pipeline_categoria_no_vista(handler, datos_feat):
    """OneHotEncoder(handle_unknown='ignore') no debe romper con valores nuevos."""
    X, Y, _, _, _, _ = handler.preparar_datos_ml_completo(datos_feat)
    pipe = handler.crear_pipeline_ml(construir_modelo('random_forest'))
    pipe.fit(X, Y)
    X_nuevo = X.head(3).copy()
    X_nuevo[SAFE_CATEGORICAL_FEATURES[0]] = 999
    proba = pipe.predict_proba(X_nuevo)
    assert proba.shape[0] == 3


def test_split_temporal_sin_solapamiento(handler, datos_feat):
    X, Y, _, _, _, _ = handler.preparar_datos_ml_completo(datos_feat)
    X_train, _, X_test, _ = handler.dividir_temporal(X, Y, frac_train=0.75)
    assert len(X_train) + len(X_test) == len(X)
    assert X_train.index.max() < X_test.index.min()


def test_metricas_de_azar(handler):
    """Un predictor uniforme debe dar ~k/n_clases en top-k."""
    rng = np.random.default_rng(0)
    n, n_clases = 4000, 37
    proba = rng.random((n, n_clases))
    proba /= proba.sum(axis=1, keepdims=True)
    y_true = rng.integers(0, n_clases, size=n)
    m = handler._metricas_topk(y_true, proba, np.arange(n_clases))
    assert abs(m['top25'] - 25 / 37) < 0.03
    assert abs(m['top10'] - 10 / 37) < 0.03


def test_metricas_no_son_in_sample(handler, datos_feat):
    X, Y, _, _, _, _ = handler.preparar_datos_ml_completo(datos_feat)
    _, metricas = handler.entrenar_modelo_ml(
        X, Y, construir_modelo('random_forest'), 'random_forest'
    )
    assert metricas['n_test'] > 0
    assert metricas['n_train'] + metricas['n_test'] == len(X)
    assert 0.0 <= metricas['top25'] <= 1.0
    assert metricas['logloss'] > 0


def test_entrenar_guardar_y_predecir():
    shutil.rmtree(MODELOS_DIR, ignore_errors=True)
    loteria = Loteria(_config())
    datos = loteria.agregar_caracteristicas_avanzadas(_synthetic_data())

    pipeline, metricas = loteria.entrenar_modelo('random_forest', datos)
    assert pipeline is not None
    assert metricas['top25'] >= 0.0

    res = loteria.predecir_con_modelo('random_forest', datos, top_k=5)
    assert len(res['top']) == 5
    assert res['modelo'] == 'random_forest'
    nums = [it['num'] for it in res['top']]
    scores = [it['score'] for it in res['top']]
    assert all(0 <= n <= 37 for n in nums)
    assert scores == sorted(scores, reverse=True)
    assert all(it['animal'] for it in res['top'])

    # El modelo guarda hasta qué fecha entrenó y la UI puede consultarlo.
    assert res['entrenado_hasta'] is not None
    info = loteria.info_modelo('random_forest')
    assert info is not None
    assert info['entrenado_hasta'] == res['entrenado_hasta']
    assert info['features'] == list(SAFE_NUMERIC_FEATURES) + list(SAFE_CATEGORICAL_FEATURES)


def test_features_siguiente_son_causales():
    loteria = Loteria(_config())
    datos = loteria.agregar_caracteristicas_avanzadas(_synthetic_data())
    X_next = loteria.construir_features_siguiente(datos)

    ultimo = datos.iloc[-1]
    assert X_next.iloc[0]['Num_Int_Prev'] == ultimo['Num_Int']
    esperado = datos['Num_Int'].tail(5).mean()
    assert abs(X_next.iloc[0]['Media_5_N'] - esperado) < 1e-6


def test_ranks_estadisticos_calibrados():
    """Con datos barajados, Markov no debe superar el azar de forma significativa."""
    from ml_eval import ranks_estadisticos, topk_desde_ranks

    datos = _synthetic_data(n_dias=60, semilla=3)
    n_clases = datos['Num_Int'].nunique()
    rng = np.random.default_rng(1)
    barajado = datos.copy()
    barajado['Num_Int'] = barajado['Num_Int'].to_numpy()[rng.permutation(len(barajado))]

    ranks, _ = ranks_estadisticos(barajado, n_clases=n_clases)
    m = topk_desde_ranks(ranks[200:])
    assert abs(m['top5'] - 5 / n_clases) < 0.08


def test_markov_proba_causal_es_una_distribucion():
    from ml_eval import markov_proba_causal

    datos = _synthetic_data(n_dias=10, semilla=5)
    n_clases = int(datos['Num_Int'].max()) + 1
    mat = markov_proba_causal(datos, n_clases)
    assert mat.shape == (len(datos), n_clases)
    assert np.allclose(mat.sum(axis=1), 1.0)


def test_ensemble_ml_markov():
    shutil.rmtree(MODELOS_DIR, ignore_errors=True)
    loteria = Loteria(_config())
    datos = loteria.agregar_caracteristicas_avanzadas(_synthetic_data())

    loteria.entrenar_modelo('random_forest', datos)
    res = loteria.predecir_con_modelo('random_forest', datos, top_k=5, combinar_markov=True)
    assert res['combinado_con_markov'] is True
    assert res['alpha'] == 0.5
    assert len(res['top']) == 5
    scores = [it['score'] for it in res['top']]
    assert scores == sorted(scores, reverse=True)


def test_vector_ml_combinado_normaliza():
    loteria = Loteria(_config())
    datos = loteria.agregar_caracteristicas_avanzadas(_synthetic_data())
    n_total = int(loteria.config['max_numero']) + 1
    vector = np.zeros(n_total)
    vector[3] = 1.0
    combinado = loteria._combinar_con_markov(datos, vector, alpha=0.5)
    assert abs(combinado.sum() - 1.0) < 1e-9
    assert combinado[3] > 0.5  # el ML pesa y da todo a esa clase
