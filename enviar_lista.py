"""Envía el Top-5 de La Granjita a Telegram por HTTP.

Pensado para GitHub Actions: no abre archivos de token, lee todo de variables
de entorno (TELEGRAM_TOKEN, TELEGRAM_CHAT_ID). La lista se calcula con los
resultados ya publicados, igual que el comando /g17 del bot.
"""

import argparse
import datetime
import os
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
os.chdir(BASE)

from actualizar_datos import actualizar
from ml_eval import cargar_loteria
from ml_ranking import _modelo_binario, predecir_siguiente
from utils import ANIMAL_A_NUM_OFICIAL, load_and_prepare_data

API = 'https://api.telegram.org/bot{token}/sendMessage'


def _obligatoria(nombre):
    valor = os.environ.get(nombre, '').strip()
    if not valor:
        raise SystemExit(f'Falta la variable de entorno {nombre}.')
    return valor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hora', required=True, choices=['17:00', '19:00'],
                        help='sorteo objetivo')
    parser.add_argument('--sin-actualizar', action='store_true',
                        help='no descarga resultados; usa el Excel del repo')
    args = parser.parse_args(argv)

    config, analizador = cargar_loteria('la_granjita')
    if not args.sin_actualizar:
        hoy = datetime.date.today()
        try:
            actualizar('La Granjita', config['excel_file'],
                       'scraper_la_granjita', hoy, hoy, 0.4)
        except SystemExit as e:
            print(f'Aviso: no se pudo actualizar, uso el Excel actual: {e}')
        except Exception as e:  # noqa: BLE001
            print(f'Aviso: no se pudo actualizar, uso el Excel actual: {e}')

    datos = load_and_prepare_data(config['excel_file'], analizador)
    datos['Timestamp'] = pd.to_datetime(datos['Timestamp'])
    tabla, ctx = predecir_siguiente(
        datos, _modelo_binario(), hora=args.hora, top=5
    )

    ultimo = datos.loc[datos['Timestamp'].idxmax()]
    lineas = [
        f'<b>🐮 La Granjita · {args.hora}</b>',
        f'Sorteo: {ctx["fecha"]:%d/%m %H:%M} · anterior: {ctx["prev_animal"]} ({ultimo["Timestamp"]:%d/%m %H:%M})',
        '',
    ]
    for i, fila in tabla.iterrows():
        num = ANIMAL_A_NUM_OFICIAL.get(fila['animal'])
        num_txt = f'{int(num):02d}' if num is not None else '--'
        lineas.append(f'{i}. <b>{fila["animal"]}</b>  <code>{num_txt}</code>')
    lineas.append('')
    lineas.append(f'Último resultado: {ultimo["Animal"]} · '
                  f'{ultimo["Timestamp"]:%d/%m %H:%M}')
    texto = '\n'.join(lineas)

    token = _obligatoria('TELEGRAM_TOKEN')
    chat = _obligatoria('TELEGRAM_CHAT_ID')
    r = requests.post(
        API.format(token=token),
        json={'chat_id': chat, 'text': texto, 'parse_mode': 'HTML',
              'disable_web_page_preview': True},
        timeout=60,
    )
    respuesta = r.json()
    if not respuesta.get('ok'):
        raise SystemExit(f'Telegram rechazó el mensaje: {respuesta}')
    print(f'Enviado a {chat}: {args.hora}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
