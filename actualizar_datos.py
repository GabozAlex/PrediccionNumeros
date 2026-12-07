"""Actualiza los Excel de las loterías y archiva el nuevo formato de Selva Plus.

- La Granjita, Lotto Activo, Lotto Activo RD y Lotto Activo Rd Int siguen con
  38 animales y 12 turnos: se rellenan las fechas que falten hasta hoy.
- Selva Plus cambió (desde 2026-09) a 100 animales y 13 turnos (08:15–20:15).
  Esos resultados se guardan aparte en `data/SelvaPlus100.xlsx`; NO se mezclan
  con `data/SelvaPlus.xlsx`, que conserva el histórico de 38 animales.

Uso:
    python3 actualizar_datos.py
    python3 actualizar_datos.py --desde 2026-06-11 --delay 1.0
"""

import argparse
import datetime
import importlib
import time
from pathlib import Path

import pandas as pd

from utils import GUACHARITO_ANIMALES

LOTERIAS_38 = [
    ('La Granjita', 'data/LaGranjita.xlsx', 'scraper_la_granjita'),
    ('Lotto Activo', 'data/LottoActivoINT.xlsx', 'scraper_lotto'),
    ('Lotto Activo RD', 'data/LottoActivoRD.xlsx', 'scraper_lotto_activo_rd'),
    ('Lotto Activo Rd Int', 'data/LottoActivoRDInt.xlsx', 'scraper_lotto_rd_int'),
]

SELVA_100 = ('Selva Plus 100', 'data/SelvaPlus100.xlsx', 'scraper_selva_plus')
INICIO_SELVA_100 = datetime.date(2026, 9, 1)


def _fechas_existentes(path):
    if not Path(path).exists():
        return set()
    df = pd.read_excel(path)
    if df.empty or 'Fecha' not in df.columns:
        return set()
    return set(pd.to_datetime(df['Fecha']).dt.strftime('%Y-%m-%d'))


def _faltantes(path, desde, hasta):
    existentes = _fechas_existentes(path)
    incompletos = set()
    if Path(path).exists():
        df = pd.read_excel(path)
        if not df.empty and 'Fecha' in df.columns:
            fechas = pd.to_datetime(df['Fecha']).dt.strftime('%Y-%m-%d')
            conteo = fechas.value_counts()
            if not conteo.empty:
                moda = int(conteo.tail(60).mode().iloc[0])
                incompletos = set(conteo[conteo < moda].index)
    faltan = []
    d = desde
    while d <= hasta:
        s = d.strftime('%Y-%m-%d')
        if s not in existentes or s in incompletos:
            faltan.append(s)
        d += datetime.timedelta(days=1)
    # El día en curso se vuelve a descargar siempre. La moda de los últimos 60
    # días puede ser menor que los 12 turnos reales (días a medias), y entonces
    # el último sorteo del día se queda fuera hasta el día siguiente.
    hoy = datetime.date.today().strftime('%Y-%m-%d')
    if hasta >= datetime.date.today() and hoy not in faltan:
        faltan.append(hoy)
    return faltan


def actualizar(nombre, path, modulo, desde, hasta, delay):
    mod = importlib.import_module(modulo)
    faltan = _faltantes(path, desde, hasta)
    print(f'\n[{nombre}] {len(faltan)} fechas faltantes ({desde} -> {hasta})')
    if not faltan:
        print('  Al día.')
        return 0

    registros = []
    for i, fecha in enumerate(faltan, 1):
        recs = mod.scrape_date(fecha)
        if recs:
            registros.extend(recs)
        if i % 10 == 0 or i == len(faltan):
            print(f'  Progreso: {i}/{len(faltan)} · {len(registros)} registros')
        time.sleep(delay)

    if not registros:
        print('  No se encontraron registros nuevos.')
        return 0

    df = pd.DataFrame(registros)
    mod.save_to_excel(df, path)
    print(f'  Guardados {len(registros)} registros nuevos en {path}')
    return len(registros)


def archivar_selva_100(desde, hasta, delay):
    nombre, path, modulo = SELVA_100
    mod = importlib.import_module(modulo)
    faltan = _faltantes(path, desde, hasta)
    print(f'\n[{nombre}] {len(faltan)} fechas faltantes ({desde} -> {hasta})')
    if not faltan:
        print('  Al día.')
        return 0

    registros = []
    for i, fecha in enumerate(faltan, 1):
        recs = mod.scrape_date(fecha)
        registros.extend(recs)
        if i % 10 == 0 or i == len(faltan):
            print(f'  Progreso: {i}/{len(faltan)} · {len(registros)} registros')
        time.sleep(delay)

    if not registros:
        print('  No se encontraron registros nuevos.')
        return 0

    df = pd.DataFrame(registros)
    malos = df[~df['Animal'].isin(GUACHARITO_ANIMALES)]
    if not malos.empty:
        print(f'  AVISO: {len(malos)} animales no están en el diccionario de 100; se descartan.')
        df = df[df['Animal'].isin(GUACHARITO_ANIMALES)].copy()
    df = df[pd.to_numeric(df['Numero'], errors='coerce').between(0, 99)]
    mod.save_to_excel(df, path)
    print(f'  Guardados {len(df)} registros nuevos en {path}')
    return len(df)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--desde', default='2026-06-11',
                        help='fecha inicial para loterías de 38 (default 2026-06-11)')
    parser.add_argument('--delay', type=float, default=1.0,
                        help='segundos entre peticiones (default 1.0)')
    args = parser.parse_args(argv)

    hoy = datetime.date.today()
    desde = datetime.date.fromisoformat(args.desde)
    total = 0
    for nombre, path, modulo in LOTERIAS_38:
        total += actualizar(nombre, path, modulo, desde, hoy, args.delay)
    total += archivar_selva_100(INICIO_SELVA_100, hoy, args.delay)

    print(f'\nTotal registros nuevos: {total}')
    print('\nResumen de archivos:')
    for _, path, _ in LOTERIAS_38 + [SELVA_100]:
        if Path(path).exists():
            df = pd.read_excel(path)
            f = pd.to_datetime(df['Fecha'])
            print(f'  {path}: {len(df):,} filas · {f.min().date()} -> {f.max().date()}')


if __name__ == '__main__':
    main()
