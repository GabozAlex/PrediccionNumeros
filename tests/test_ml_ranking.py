"""Tests del dataset largo por candidato (Etapa D) y de la evaluación de ranking."""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml_ranking import FEATURES, _metricas_largo, construir_dataset_largo


def _sinteticos(n=160, clases=8, semilla=0):
    rng = np.random.default_rng(semilla)
    nums = rng.integers(0, clases, size=n)
    dias = pd.to_datetime('2025-01-01') + pd.to_timedelta(np.arange(n) // 6, unit='D')
    horas = [f'{8 + (i % 6):02d}:00:00' for i in range(n)]
    return pd.DataFrame({
        'Fecha': dias,
        'Hora': horas,
        'Num_Int': nums,
        'Timestamp': dias + pd.to_timedelta([int(h[:2]) for h in horas], unit='h'),
    })


def test_forma_y_un_positivo_por_sorteo():
    datos = _sinteticos(160, 8)
    ds = construir_dataset_largo(datos, warmup=10)

    assert ds['X'].shape == ((160 - 10) * 8, len(FEATURES))
    assert len(ds['X']) == len(ds['y']) == len(ds['draw_idx']) == len(ds['cand'])
    assert ds['y'].sum() == 160 - 10
    por_sorteo = pd.Series(ds['y']).groupby(ds['draw_idx']).sum()
    assert (por_sorteo == 1).all()
    assert np.isfinite(ds['X']).all()


def test_gap_es_causal():
    datos = _sinteticos(160, 8)
    ds = construir_dataset_largo(datos, warmup=10)
    nums = datos['Num_Int'].to_numpy()

    i = 80
    candidato = int(nums[i])
    anteriores = np.where(nums[:i] == candidato)[0]
    esperado = i - anteriores[-1] if len(anteriores) else i + 1

    fila = ds['X'][(ds['draw_idx'] == i) & (ds['cand'] == candidato)][0]
    idx_gap = FEATURES.index('gap')
    assert fila[idx_gap] == esperado


def test_features_no_miran_el_futuro():
    """Cambiar un sorteo posterior no puede alterar las features de uno anterior."""
    base = _sinteticos(160, 8, semilla=1)
    alterado = base.copy()
    alterado.loc[120, 'Num_Int'] = (int(alterado.loc[120, 'Num_Int']) + 1) % 8

    ds_base = construir_dataset_largo(base, warmup=10)
    ds_alt = construir_dataset_largo(alterado, warmup=10)

    filas = np.where(ds_base['draw_idx'] == 50)[0]
    assert np.array_equal(ds_base['X'][filas], ds_alt['X'][filas])
    assert np.array_equal(ds_base['y'][filas], ds_alt['y'][filas])


def test_probabilidades_y_diferencia_ciclica_en_rango():
    datos = _sinteticos(200, 8)
    ds = construir_dataset_largo(datos, warmup=10)

    for nombre in ('prob_trans_all', 'prob_trans_same_day'):
        col = ds['X'][:, FEATURES.index(nombre)]
        assert (col >= 0).all() and (col <= 1).all()
    dif = ds['X'][:, FEATURES.index('dif_ciclica_prev')]
    assert (dif >= 0).all() and (dif < ds['n_clases']).all()


def test_metricas_largo_detecta_ranking_correcto():
    draw_idx = np.array([0, 0, 1, 1])
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.1, 0.8, 0.2])

    m = _metricas_largo(draw_idx, scores, y)
    assert m['top5'] == 1.0
    assert m['top10'] == 1.0
    assert m['logloss'] > 0
    assert m['n'] == 2


def test_metricas_largo_no_regala_con_empates_totales():
    """Con todos los scores iguales, el rank debe ser el promedio, no 0."""
    draw_idx = np.repeat(np.arange(10), 8)
    y = np.zeros(80, dtype=int)
    y[::8] = 1
    scores = np.zeros(80)

    m = _metricas_largo(draw_idx, scores, y, ks=(1, 5))
    # rank medio con 8 candidatos = (8+1)/2 - 1 = 3.5 -> top5 acierta, top1 no.
    assert m['top1'] == 0.0
    assert m['top5'] == 1.0
