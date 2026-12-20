"""Pruebas del control de ciclos: pagos, neto, rachas, drawdown y retiro."""

import pandas as pd

from sesion import COLUMNAS, calcular_stats

ESTADO = {
    'ciclo': 1,
    'juego_objetivo': 50,
    'stake': 50,
    'caja_inicial': 5500,
    'piso': 3000,
    'retiro_pct': 0.5,
    'fecha_inicio': '2026-12-13',
    'pago': 30,
    'animales_por_boleta': 5,
}


def _df(filas):
    return pd.DataFrame(filas, columns=COLUMNAS)


def _fila(juego, acierto, stake=50):
    apostado = stake * 5
    pago = stake * 30 if acierto == 'si' else 0
    return {
        'juego': juego, 'fecha': '2026-12-13', 'loteria': 'La Granjita',
        'hora': '17:00', 'animales': 'A|B|C|D|E', 'stake': stake,
        'apostado': apostado, 'acierto': acierto, 'animal_real': 'PAVO 17',
        'pago_bruto': pago, 'ganancia_neta': pago - apostado, 'caja_final': 0,
        'nota': '',
    }


def test_ciclo_vacio_no_divide_por_cero():
    stats = calcular_stats(_df([]), ESTADO)
    assert stats['jugadas'] == 0
    assert stats['restantes'] == 50
    assert stats['caja'] == 5500
    assert stats['roi'] == 0
    assert stats['tasa'] == 0


def test_acierto_paga_30x_y_suma_a_la_caja():
    stats = calcular_stats(_df([_fila(1, 'si')]), ESTADO)
    assert stats['invertido'] == 250
    assert stats['pagado'] == 1500
    assert stats['neto'] == 1250
    assert stats['caja'] == 6750
    assert stats['aciertos'] == 1


def test_fallo_resta_el_costo_de_la_boleta():
    stats = calcular_stats(_df([_fila(1, 'no')]), ESTADO)
    assert stats['neto'] == -250
    assert stats['caja'] == 5250
    assert stats['racha_actual'] == 1
    assert stats['racha_max'] == 1


def test_racha_maxima_y_racha_actual():
    df = _df([_fila(1, 'no'), _fila(2, 'no'), _fila(3, 'si'), _fila(4, 'no')])
    stats = calcular_stats(df, ESTADO)
    assert stats['racha_max'] == 2
    assert stats['racha_actual'] == 1


def test_drawdown_mide_la_peor_caida_desde_el_pico():
    df = _df([_fila(1, 'si'), _fila(2, 'no'), _fila(3, 'no')])
    stats = calcular_stats(df, ESTADO)
    # pico 6750 -> 6500 -> 6250; drawdown = 500
    assert stats['drawdown'] == 500


def test_ciclo_completo_calcula_retiro_del_50_por_ciento():
    filas = [_fila(i, 'si' if i <= 10 else 'no') for i in range(1, 51)]
    stats = calcular_stats(_df(filas), ESTADO)
    assert stats['completo'] is True
    assert stats['jugadas'] == 50
    # 10 aciertos x +1250 y 40 fallos x -250 = 12500 - 10000 = 2500
    assert stats['neto'] == 2500
    assert stats['retiro'] == 1250
    assert stats['caja_tras_retiro'] == 6750


def test_ciclo_completo_en_perdida_no_retira():
    filas = [_fila(i, 'si' if i <= 3 else 'no') for i in range(1, 51)]
    stats = calcular_stats(_df(filas), ESTADO)
    assert stats['neto'] < 0
    assert stats['retiro'] == 0
    assert stats['caja_tras_retiro'] == stats['caja']


def test_piso_alcanzado():
    filas = [_fila(i, 'no') for i in range(1, 11)]
    stats = calcular_stats(_df(filas), ESTADO)
    # 10 fallos x -250 = -2500 -> caja 3000
    assert stats['caja'] == 3000
    assert stats['piso_alcanzado'] is True


def test_normalizar_mapea_columnas_del_historico():
    from sesion import _normalizar

    historico = pd.DataFrame([{
        'fecha': '2026-12-11', 'loteria': 'lotto_activo', 'hora': '19:00',
        'animales': 'PAVO|CEBRA', 'stake_por_animal': 100, 'total_apostado': 500,
        'acierto': 'si', 'animal_real': 'PAVO 17', 'pago_bruto': 3000,
        'ganancia_neta': 2500,
    }])
    fila = _normalizar(historico, 'historico').iloc[0]
    assert fila['stake'] == 100
    assert fila['apostado'] == 500
    assert fila['pago'] == 3000
    assert fila['neto'] == 2500
    assert fila['origen'] == 'historico'


def test_resumen_cuenta_ganadas_perdidas_y_roi():
    from sesion import _normalizar, _resumen

    df = _normalizar(_df([_fila(1, 'si'), _fila(2, 'no'), _fila(3, 'no')]), 'test')
    s = _resumen(df)
    assert s['jugadas'] == 3
    assert s['ganadas'] == 1
    assert s['perdidas'] == 2
    assert s['apostado'] == 750
    assert s['pagado'] == 1500
    assert s['neto'] == 750
    assert s['racha_max'] == 2
    assert s['roi'] == 1.0
