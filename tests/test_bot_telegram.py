"""Lógica del bot de Telegram sin red: calendario, próxima jugada y avisos.

Plan vigente: solo La Granjita, sábados 17:00 y 19:00, avisos a las 16:10 y
18:10 (50 minutos antes, con el sorteo inmediatamente anterior publicado).
"""

import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot_telegram import PLAN, _avisos_pendientes, _proxima_jugada

# Fechas de referencia (2026): 9 = miércoles, 12 = sábado, 13 = domingo,
# 14 = lunes, 19 = sábado siguiente.
MIE = datetime.date(2026, 12, 9)
SAB = datetime.date(2026, 12, 12)
DOM = datetime.date(2026, 12, 13)
LUN = datetime.date(2026, 12, 14)
SAB2 = datetime.date(2026, 12, 19)


def _dt(fecha, hora, minuto=0):
    return datetime.datetime(fecha.year, fecha.month, fecha.day, hora, minuto)


def test_plan_solo_sabado_granjita():
    assert PLAN == {5: {'la_granjita': ['17:00', '19:00']}}


def test_proxima_jugada():
    # Entre semana y domingo se salta al sábado siguiente.
    assert _proxima_jugada(_dt(MIE, 10)) == ('la_granjita', '17:00', SAB)
    assert _proxima_jugada(_dt(DOM, 10)) == ('la_granjita', '17:00', SAB2)
    assert _proxima_jugada(_dt(LUN, 10)) == ('la_granjita', '17:00', SAB2)
    # Sábado: 17:00 y luego 19:00; después se salta al sábado siguiente.
    assert _proxima_jugada(_dt(SAB, 11)) == ('la_granjita', '17:00', SAB)
    assert _proxima_jugada(_dt(SAB, 18)) == ('la_granjita', '19:00', SAB)
    assert _proxima_jugada(_dt(SAB, 20)) == ('la_granjita', '17:00', SAB2)
    # El filtro por lotería da el mismo resultado (es la única del plan).
    assert _proxima_jugada(_dt(MIE, 10), solo_slug='la_granjita') == (
        'la_granjita', '17:00', SAB)


def test_ventana_de_avisos():
    estado = {'chats': [1], 'enviados': {}}
    # 50 minutos antes: 16:10 para el sorteo de las 17:00.
    assert _avisos_pendientes(_dt(SAB, 16, 9), estado) == []
    assert _avisos_pendientes(_dt(SAB, 16, 10), estado) == [
        ('la_granjita:17:00', 'la_granjita', '17:00')]
    assert _avisos_pendientes(_dt(SAB, 16, 59), estado) != []
    assert _avisos_pendientes(_dt(SAB, 17, 0), estado) == []
    # Segundo aviso: 18:10 para las 19:00.
    assert _avisos_pendientes(_dt(SAB, 18, 10), estado) == [
        ('la_granjita:19:00', 'la_granjita', '19:00')]
    # Un aviso ya enviado no se repite.
    ya = {'chats': [1], 'enviados': {SAB.isoformat(): ['la_granjita:17:00']}}
    assert _avisos_pendientes(_dt(SAB, 16, 50), ya) == []
    # Ni domingo ni lunes tienen avisos.
    for dia in (DOM, LUN):
        for hora in (16, 18):
            assert _avisos_pendientes(_dt(dia, hora, 10), estado) == []
