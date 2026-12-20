#!/usr/bin/env python3
"""Cierra una jugada pendiente: actualiza datos, busca el resultado y la registra.

Uso:
    python3 cerrar_jugada.py --hora 17:00
    python3 cerrar_jugada.py --hora 19:00 --sin-actualizar
"""

from __future__ import annotations

import argparse
import datetime
import unicodedata

import pandas as pd

from actualizar_datos import actualizar
from sesion import cargar_pendientes, cmd_registrar
from utils import ANIMAL_A_NUM_OFICIAL

LOTERIA = 'La Granjita'
EXCEL = 'data/LaGranjita.xlsx'
MODULO = 'scraper_la_granjita'


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize('NFKD', str(texto))
    texto = texto.encode('ascii', 'ignore').decode().upper().strip()
    return ' '.join(texto.split())


def buscar_resultado(fecha: str, hora: str):
    df = pd.read_excel(EXCEL)
    df['_fecha'] = pd.to_datetime(df['Fecha'], errors='coerce').dt.strftime('%Y-%m-%d')
    df['_hora'] = df['Hora'].astype(str).str.strip().str.zfill(8)
    objetivo = pd.Timestamp(f'{fecha} {hora}'.replace(' ', ' '))
    df['_ts'] = pd.to_datetime(df['_fecha'] + ' ' + df['_hora'], errors='coerce')
    fila = df[df['_ts'] == objetivo]
    if fila.empty:
        return None
    ultima = fila.iloc[-1]
    animal = normalizar(ultima['Animal'])
    numero = ANIMAL_A_NUM_OFICIAL.get(animal, int(ultima['Numero']))
    return {'animal': animal, 'numero': int(numero), 'ts': objetivo}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hora', required=True, help="hora del sorteo, p. ej. '17:00'")
    parser.add_argument('--fecha', default=datetime.date.today().isoformat())
    parser.add_argument('--sin-actualizar', action='store_true')
    args = parser.parse_args(argv)

    if not args.sin_actualizar:
        hoy = datetime.date.fromisoformat(args.fecha)
        print(f'Actualizando {LOTERIA} ({args.fecha})…')
        actualizar(LOTERIA, EXCEL, MODULO, hoy, hoy, 0.4)

    resultado = buscar_resultado(args.fecha, args.hora)
    if resultado is None:
        print(f'RESULTADO NO DISPONIBLE: no aparece {args.fecha} {args.hora} en {EXCEL}.')
        print('No se registra nada. Reintentar más tarde.')
        return 2

    print(f"Resultado {args.fecha} {args.hora}: "
          f"{resultado['animal']} {resultado['numero']:02d}")

    pendientes = cargar_pendientes()
    jugada = next(
        (p for p in pendientes
         if (p['fecha'], p['loteria'], p['hora'])
         == (args.fecha, LOTERIA, args.hora)),
        None,
    )
    if jugada is None:
        print('No hay boleta pendiente anotada para ese sorteo: no se registra.')
        return 3

    lista = [normalizar(a) for a in str(jugada['animales']).split('|')]
    acierto = 'si' if normalizar(resultado['animal']) in lista else 'no'
    puesto = lista.index(normalizar(resultado['animal'])) + 1 if acierto == 'si' else None

    print(f"Boleta: {' · '.join(jugada['animales'].split('|'))}")
    if acierto == 'si':
        stake = float(jugada['stake'])
        print(f"ACERTÓ en el puesto {puesto}. Pago {stake * 30:,.0f} Bs "
              f"(neto +{stake * 30 - stake * 5:,.0f} Bs).")
    else:
        stake = float(jugada['stake'])
        print(f"FALLÓ. {resultado['animal']} {resultado['numero']:02d} no está en la lista. "
              f"Pérdida {-stake * 5:,.0f} Bs.")
    print()

    from types import SimpleNamespace
    cmd_registrar(SimpleNamespace(
        fecha=args.fecha,
        loteria=LOTERIA,
        hora=args.hora,
        animales=jugada['animales'],
        acierto=acierto,
        animal_real=f"{resultado['animal']} {resultado['numero']}",
        stake=None,
        nota=f"Cierre automático · puesto {puesto}" if puesto else 'Cierre automático',
    ))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
