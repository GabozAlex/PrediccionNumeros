"""Predicción del próximo sorteo con el modelo de ranking.

Comprueba que la fila ficticia no contamina sus propias features, que el
resultado anterior se puede simular y que el Top-k sale ordenado y sin repetir.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml_ranking import (
    _fila_ficticia,
    _modelo_binario,
    _normalizar_hora,
    _siguiente_slot,
    construir_dataset_largo,
    predecir_resto_dia,
    predecir_siguiente,
)
from utils import NUM_INT_A_ANIMAL


def _datos(n=300):
    """25 días × 12 sorteos, con las 38 clases presentes (paso 7 es coprimo con 38)."""
    horas = [f"{h:02d}:00:00" for h in range(8, 20)]
    base = pd.Timestamp('2026-01-01')
    filas = []
    for i in range(n):
        fecha = (base + pd.Timedelta(days=i // 12)).strftime('%Y-%m-%d')
        hora = horas[i % 12]
        num = int((i * 7) % 38)
        filas.append({
            'Fecha': fecha,
            'Hora': hora,
            'Timestamp': pd.Timestamp(f"{fecha} {hora}"),
            'Animal': NUM_INT_A_ANIMAL[num],
            'Numero': num,
            'Num_Int': num,
        })
    return pd.DataFrame(filas)


def test_normalizar_hora_acepta_varios_formatos():
    assert _normalizar_hora('10') == '10:00:00'
    assert _normalizar_hora('10:30') == '10:30:00'
    assert _normalizar_hora('9:05:07') == '09:05:07'


def test_siguiente_slot_salta_al_dia_siguiente_tras_la_ultima_hora():
    datos = _datos()
    ts, hora = _siguiente_slot(datos)
    assert hora == '08:00:00'
    assert ts == pd.Timestamp('2026-01-26 08:00:00')


def test_la_fila_ficticia_no_contamina_sus_propias_features():
    datos = _datos()
    ts, hora = _siguiente_slot(datos)
    ds0 = construir_dataset_largo(_fila_ficticia(datos, ts, hora, 0), warmup=100)
    ds37 = construir_dataset_largo(_fila_ficticia(datos, ts, hora, 37), warmup=100)
    ult0 = ds0['X'][ds0['draw_idx'] == len(ds0['datos']) - 1]
    ult37 = ds37['X'][ds37['draw_idx'] == len(ds37['datos']) - 1]
    assert np.allclose(ult0, ult37)


def test_siguiente_devuelve_top5_ordenado_y_sin_repetidos():
    datos = _datos()
    tabla, ctx = predecir_siguiente(datos, _modelo_binario(), top=5)

    assert len(tabla) == 5
    assert tabla['numero'].is_unique
    assert tabla['score'].is_monotonic_decreasing
    assert ctx['hora'] == '08:00:00'
    assert ctx['fecha'] > datos['Timestamp'].max()
    assert ctx['prev'] == int(datos['Num_Int'].iloc[-1])


def test_prev_simula_el_resultado_anterior_y_acepta_alias():
    datos = _datos()
    _, ctx = predecir_siguiente(datos, _modelo_binario(), prev='zebra', top=3)
    assert ctx['prev'] == 23
    assert ctx['prev_animal'] == 'CEBRA'


def test_resto_dia_marca_solo_el_primero_como_exacto():
    datos = _datos()
    salida = predecir_resto_dia(datos, _modelo_binario(), top=3)

    assert len(salida) == 12
    assert salida[0]['exacto'] is True
    assert all(not fila['exacto'] for fila in salida[1:])
    assert all(len(fila['tabla']) == 3 for fila in salida)
    assert salida[0]['fecha'] == pd.Timestamp('2026-01-26 08:00:00')
    assert salida[-1]['hora'] == '19:00:00'
