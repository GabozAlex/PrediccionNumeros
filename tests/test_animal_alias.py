"""El scraper publica ZEBRA, pero el diccionario interno usa CEBRA (número 23).

Sin el alias, load_and_prepare_data descarta esos sorteos en silencio y toda la
evaluación se mide sin una clase completa. Este test lo impide.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loteria_base import Loteria
from utils import ANIMALES_38, GRUPOS_ANIMALES, load_and_prepare_data


def _config():
    return {
        'animales': ANIMALES_38,
        'grupos_animales': GRUPOS_ANIMALES,
        'logger_name': 'test_alias',
        'max_numero': 37,
        'modelos_dir': '/tmp/test_alias_modelos',
        'excel_file': '/tmp/test_alias.xlsx',
    }


def test_zebra_se_normaliza_a_cebra_y_no_se_pierde(tmp_path):
    ruta = tmp_path / 'zebra.xlsx'
    pd.DataFrame([
        {'Fecha': '2026-01-01', 'Hora': '08:00:00', 'Animal': 'CEBRA', 'Numero': 23},
        {'Fecha': '2026-01-02', 'Hora': '08:00:00', 'Animal': 'ZEBRA', 'Numero': 23},
        {'Fecha': '2026-01-03', 'Hora': '08:00:00', 'Animal': 'zebra', 'Numero': 23},
        {'Fecha': '2026-01-04', 'Hora': '08:00:00', 'Animal': 'PERRO', 'Numero': 28},
    ]).to_excel(ruta, index=False)

    datos = load_and_prepare_data(str(ruta), Loteria(_config()))

    assert len(datos) == 4, "no se debe descartar ningún sorteo"
    assert (datos['Animal'] == 'CEBRA').sum() == 3
    assert datos.loc[datos['Animal'] == 'CEBRA', 'Num_Int'].eq(23).all()
