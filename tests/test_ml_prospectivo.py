"""Tests de la validacion prospectiva: matematica de acierto, ROI y ganancia fija."""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml_prospectivo import economia, evaluar_ranking, modo_ganancia_fija


def _verdad(ranks, fechas=None):
    ranks = np.asarray(ranks, dtype=float)
    if fechas is None:
        fechas = pd.date_range('2026-01-01', periods=len(ranks), freq='h').to_numpy()
    return pd.DataFrame({
        'rank': ranks,
        'rank_markov': ranks + 1,
        'rank_freq': ranks + 2,
        'fecha': fechas,
    })


def test_top1_perfecto_triplica_la_apuesta():
    verdad = _verdad(np.zeros(100))
    res = evaluar_ranking(verdad, n_clases=38, pago=30, ks=(1,), bootstrap=0)

    assert res[1]['top'] == 1.0
    assert res[1]['roi'] == 29.0  # cubres 1, cobras 30 -> +29
    assert res[1]['azar'] == 1 / 38


def test_roi_cero_en_el_punto_de_equilibrio():
    # k=10, pago=30 -> p* = 10/30 = 1/3
    ranks = np.array([0] * 100 + [100] * 200)
    res = evaluar_ranking(_verdad(ranks), n_clases=38, pago=30, ks=(10,), bootstrap=0)

    assert res[10]['top'] == 100 / 300
    assert abs(res[10]['roi']) < 1e-12


def test_economia_cuenta_aciertos_y_neto():
    # 2 aciertos de 10 sorteos cubriendo 5 animales a 30x
    ranks = np.array([0, 0] + [99] * 8)
    eco = economia(_verdad(ranks), pago=30, ks=(5,))

    fila = eco.iloc[0]
    assert fila['aciertos'] == 2
    assert fila['neto'] == 2 * (30 - 5) - 8 * 5
    assert abs(fila['roi'] - fila['neto'] / (5 * 10)) < 1e-12


def test_ganancia_fija_es_cero_en_el_equilibrio():
    # p = 1/3, k = 10, pago = 30
    ranks = np.array([0] * 100 + [100] * 200)
    fija = modo_ganancia_fija(_verdad(ranks), pago=30, ks=(10,))

    fila = fija.iloc[0]
    assert abs(fila['si_acierta'] - 2.0) < 1e-12  # 30/10 - 1
    assert abs(fila['ev']) < 1e-12


def test_cubrir_25_a_30x_no_puede_ganar():
    # El umbral de equilibrio para k=25 y pago 30 es 25/30 = 83,3 %.
    ranks = np.array([0] * 800 + [100] * 200)  # 80 % de aciertos
    res = evaluar_ranking(_verdad(ranks), n_clases=38, pago=30, ks=(25,), bootstrap=0)

    assert res[25]['top'] == 0.8
    assert res[25]['roi'] < 0
