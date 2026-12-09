"""Parser y deduplicación del registrador de Mega Animalitos (sin red)."""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mega_animalitos as m


def test_hora_am_pm():
    assert m._a_24h('4:17pm') == '16:17'
    assert m._a_24h('4:17PM') == '16:17'
    assert m._a_24h('12:00am') == '00:00'
    assert m._a_24h('12:05pm') == '12:05'
    assert m._a_24h('4pm') == '16:00'


def test_guardar_solo_nuevos(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'CSV', tmp_path / 'mega.csv')
    base = [{'fecha': '2026-12-09', 'hora': '16:19', 'num_oficial': '00',
             'num_interno': '37', 'animal': 'BALLENA'},
            {'fecha': '2026-12-09', 'hora': '16:21', 'num_oficial': '29',
             'num_interno': '29', 'animal': 'ELEFANTE'}]
    assert m.guardar(base) == 2

    # La página repite los últimos 10 en cada pasada: no deben duplicarse.
    repetidos = base + [{'fecha': '2026-12-09', 'hora': '16:23',
                         'num_oficial': '05', 'num_interno': '5',
                         'animal': 'LEÓN'}]
    assert m.guardar(repetidos) == 1

    d = pd.read_csv(tmp_path / 'mega.csv', dtype=str)
    assert len(d) == 3
    assert list(d['hora']) == ['16:19', '16:21', '16:23']


def test_numero_oficial_vs_interno():
    # Ballena es el caso raro: el número del ticket es 00 y el interno 37.
    assert m.COLUMNAS == ['fecha', 'hora', 'num_oficial', 'num_interno', 'animal']


def test_numeros_delfin_y_ballena():
    # La web no imprime número en Delfín y su imagen es 38.png.
    assert m._numeros('DELFÍN', '', {'src': '/assets/img/animals/38.png'}) == (37, '0')
    assert m._numeros('BALLENA', '00', {'src': '/assets/img/animals/37.png'}) == (0, '37')
    assert m._numeros('LEÓN', '05', {'src': '/assets/img/animals/5.png'}) == (5, '5')
    assert m._clave('Delfín') == 'DELFIN'
    assert m._clave('Águila') == 'AGUILA'
