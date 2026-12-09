"""Lógica del bot de Telegram sin red: calendario, próxima jugada y avisos.

No toca la API de Telegram ni el Excel: solo comprueba que el plan y los
horarios de aviso son los que dicta `Plan de Apuestas.md`.
"""

import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot_telegram import PLAN, _avisos_pendientes, _proxima_jugada

# Fechas de referencia (2026): 9 = miércoles, 12 = sábado, 13 = domingo,
# 14 = lunes, 15 = martes.
MIE = datetime.date(2026, 12, 9)
SAB = datetime.date(2026, 12, 12)
DOM = datetime.date(2026, 12, 13)
LUN = datetime.date(2026, 12, 14)


def _dt(fecha, hora, minuto=0):
    return datetime.datetime(fecha.year, fecha.month, fecha.day, hora, minuto)


def test_plan_nucleo_y_satelites():
    # Lunes a viernes: Lotto Activo 17:00 y 19:00.
    for dia in range(5):
        assert PLAN[dia]['lotto_activo'] == ['17:00', '19:00']
    # Sábado: las dos loterías, con el satélite de las 13:00.
    assert PLAN[5]['lotto_activo'] == ['17:00', '19:00']
    assert PLAN[5]['la_granjita'] == ['13:00', '17:00', '19:00']
    # Domingo: solo La Granjita (nunca Lotto Activo).
    assert set(PLAN[6]) == {'la_granjita'}
    # Martes: el satélite de La Granjita a las 17:00.
    assert PLAN[1]['la_granjita'] == ['17:00']


def test_proxima_jugada():
    assert _proxima_jugada(_dt(MIE, 10)) == ('lotto_activo', '17:00', MIE)
    assert _proxima_jugada(_dt(MIE, 18)) == ('lotto_activo', '19:00', MIE)
    # Después de las 19:00 se salta al día siguiente.
    assert _proxima_jugada(_dt(MIE, 20)) == ('lotto_activo', '17:00',
                                              datetime.date(2026, 12, 10))
    # Sábado por la mañana manda el satélite de las 13:00.
    assert _proxima_jugada(_dt(SAB, 11)) == ('la_granjita', '13:00', SAB)
    # Domingo por la mañana: La Granjita 17:00.
    assert _proxima_jugada(_dt(DOM, 10)) == ('la_granjita', '17:00', DOM)
    # Domingo por la noche salta al lunes de Lotto Activo.
    assert _proxima_jugada(_dt(DOM, 20)) == ('lotto_activo', '17:00', LUN)
    # Filtro por lotería: desde el miércoles, la próxima Granjita es el sábado.
    assert _proxima_jugada(_dt(MIE, 10), solo_slug='la_granjita') == (
        'la_granjita', '13:00', SAB)


def test_ventana_de_avisos():
    estado = {'chats': [1], 'enviados': {}}
    # 15 minutos antes, ni antes ni después del sorteo.
    assert _avisos_pendientes(_dt(MIE, 16, 44), estado) == []
    assert _avisos_pendientes(_dt(MIE, 16, 45), estado) == [
        ('lotto_activo:17:00', 'lotto_activo', '17:00')]
    assert _avisos_pendientes(_dt(MIE, 16, 59), estado) != []
    assert _avisos_pendientes(_dt(MIE, 17, 0), estado) == []
    # Un aviso ya enviado no se repite.
    ya = {'chats': [1], 'enviados': {MIE.isoformat(): ['lotto_activo:17:00']}}
    assert _avisos_pendientes(_dt(MIE, 16, 50), ya) == []
    # Domingo: La Granjita 17:00 y 19:00, nada de Lotto Activo.
    claves = [c for c, _, _ in _avisos_pendientes(_dt(DOM, 16, 50), estado)]
    assert claves == ['la_granjita:17:00']
    # Sábado por la mañana: el satélite de las 13:00.
    claves = [c for c, _, _ in _avisos_pendientes(_dt(SAB, 12, 50), estado)]
    assert claves == ['la_granjita:13:00']
