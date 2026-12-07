"""Actualiza una lotería y muestra el Top-k del próximo sorteo (o de una hora).

Pensado para el uso diario: un solo comando pone al día el Excel y devuelve la
lista de animales que hay que jugar.

Uso:
    python3 predecir_ahora.py                       # Lotto Activo, próximo turno
    python3 predecir_ahora.py --hora 19:00          # Lotto Activo a las 19:00
    python3 predecir_ahora.py --loteria la_granjita
    python3 predecir_ahora.py --sin-actualizar      # no descarga, solo predice
"""

import argparse
import datetime

import pandas as pd

from actualizar_datos import LOTERIAS_38, actualizar
from ml_eval import cargar_loteria
from ml_ranking import _modelo_binario, predecir_siguiente
from utils import ANIMAL_A_NUM_OFICIAL, load_and_prepare_data

NOMBRES = {
    'la_granjita': 'La Granjita',
    'lotto_activo': 'Lotto Activo',
}


def _config(slug):
    for nombre, path, modulo in LOTERIAS_38:
        if nombre == NOMBRES[slug]:
            return nombre, path, modulo
    raise SystemExit(f'Lotería no soportada: {slug}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--loteria', default='lotto_activo',
                        choices=sorted(NOMBRES))
    parser.add_argument('--hora', default=None,
                        help="hora objetivo, p. ej. '19:00'")
    parser.add_argument('--top', type=int, default=5)
    parser.add_argument('--delay', type=float, default=0.4,
                        help='segundos entre peticiones al actualizar')
    parser.add_argument('--sin-actualizar', action='store_true',
                        help='no descarga datos; predice con el Excel actual')
    args = parser.parse_args(argv)

    nombre, path, modulo = _config(args.loteria)
    if not args.sin_actualizar:
        hoy = datetime.date.today()
        print(f'Actualizando {nombre} hasta {hoy.isoformat()}…')
        actualizar(nombre, path, modulo, hoy, hoy, args.delay)

    config, analizador = cargar_loteria(args.loteria)
    datos = load_and_prepare_data(config['excel_file'], analizador)
    datos['Timestamp'] = pd.to_datetime(datos['Timestamp'])

    tabla, ctx = predecir_siguiente(
        datos, _modelo_binario(), hora=args.hora, top=args.top
    )

    ultimo = datos.loc[datos['Timestamp'].idxmax()]
    print(f"\nÚltimo resultado: {ultimo['Animal']} "
          f"({ANIMAL_A_NUM_OFICIAL.get(ultimo['Animal'], int(ultimo['Num_Int']))}) · "
          f"{ultimo['Timestamp']:%Y-%m-%d %H:%M}")
    print(f"Sorteo objetivo: {ctx['fecha']:%Y-%m-%d %H:%M} "
          f"(anterior: {ctx['prev_animal']})")
    if ctx['fecha'] < pd.Timestamp.now():
        print('AVISO: esa hora ya pasó. Se muestra el mismo turno de mañana.')
    print()
    for i, fila in tabla.iterrows():
        print(f"  {i:>2}. {fila['animal']:<12} {int(fila['num_oficial']):02d}   "
              f"{fila['score'] * 100:5.2f}%")
    print(f"\nTop-{args.top} · suma de probabilidades: "
          f"{tabla['score'].sum() * 100:.1f}%")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
