"""Bot de Telegram para pedir la lista Top-5 desde el teléfono.

No usa librerías nuevas: habla con la API de Telegram por HTTP con `requests`
(el sistema tiene PEP 668, así que nada de `pip install`).

Configuración (una sola vez):
    1. En Telegram, habla con @BotFather -> /newbot -> copia el token.
    2. Guarda el token en ~/.config/prediccion_numeros/telegram.env:
           TELEGRAM_TOKEN=123456:ABC-DEF...
    3. Arranca el bot desde la carpeta del repo:
           python3 bot_telegram.py
    4. En Telegram, abre tu bot y manda /start.

Comandos:
    /start          registra tu chat y muestra la ayuda
    /siguiente      próxima jugada del plan (la hora más cercana)
    /lotto          próxima de Lotto Activo
    /granjita       próxima de La Granjita
    /l17 /l19       Lotto Activo a las 17:00 / 19:00
    /g13 /g17 /g19  La Granjita a las 13:00 / 17:00 / 19:00
    /plan           calendario semanal

Además, si se arranca sin `--sin-avisos`, manda solo la lista 15 minutos antes
de cada jugada del plan (16:45, 18:45 y sábado 12:45).

Importante: la lista se calcula SIEMPRE con los resultados ya publicados. Por
eso los avisos se mandan 15 minutos antes y no por la mañana: una lista
congelada desde el día anterior baja del 22 % al 10 % de acierto.
"""

import argparse
import datetime
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

from actualizar_datos import actualizar
from ml_eval import cargar_loteria
from ml_ranking import _modelo_binario, predecir_siguiente
from utils import ANIMAL_A_NUM_OFICIAL, load_and_prepare_data

BASE = Path(__file__).resolve().parent
ESTADO = Path.home() / '.local/share/prediccion_numeros'
FICHERO_ESTADO = ESTADO / 'bot.json'
FICHERO_TOKEN = Path.home() / '.config/prediccion_numeros/telegram.env'
API = 'https://api.telegram.org/bot{token}/{metodo}'

# slug -> (nombre para actualizar_datos, módulo scraper, emoji)
LOTERIAS = {
    'lotto_activo': ('Lotto Activo', 'scraper_lotto', '🎰'),
    'la_granjita': ('La Granjita', 'scraper_la_granjita', '🐮'),
}

# Plan cerrado: día de la semana (lunes=0) -> {slug: [horas]}
PLAN = {
    0: {'lotto_activo': ['17:00', '19:00']},
    1: {'lotto_activo': ['17:00', '19:00'], 'la_granjita': ['17:00']},
    2: {'lotto_activo': ['17:00', '19:00']},
    3: {'lotto_activo': ['17:00', '19:00']},
    4: {'lotto_activo': ['17:00', '19:00']},
    5: {'lotto_activo': ['17:00', '19:00'],
        'la_granjita': ['13:00', '17:00', '19:00']},
    6: {'la_granjita': ['17:00', '19:00']},
}
MINUTOS_ANTES = 15
DIAS = ['lunes', 'martes', 'miércoles', 'jueves', 'viernes', 'sábado', 'domingo']


# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------

def _token():
    tok = os.environ.get('TELEGRAM_TOKEN', '').strip()
    if tok:
        return tok
    if FICHERO_TOKEN.exists():
        for linea in FICHERO_TOKEN.read_text().splitlines():
            linea = linea.strip()
            if linea.startswith('TELEGRAM_TOKEN='):
                return linea.split('=', 1)[1].strip()
    raise SystemExit(
        'Falta el token del bot.\n'
        f'Crea {FICHERO_TOKEN} con una línea: TELEGRAM_TOKEN=123456:ABC...\n'
        '(El token te lo da @BotFather en Telegram con /newbot.)'
    )


def _api(metodo, **params):
    url = API.format(token=_token(), metodo=metodo)
    r = requests.post(url, json=params, timeout=70)
    datos = r.json()
    if not datos.get('ok'):
        raise RuntimeError(f'Telegram {metodo}: {datos}')
    return datos['result']


def _enviar(chat_id, texto):
    try:
        _api('sendMessage', chat_id=chat_id, text=texto,
             parse_mode='HTML', disable_web_page_preview=True)
        return True
    except Exception as e:  # noqa: BLE001
        print(f'  No se pudo enviar a {chat_id}: {e}')
        return False


# ---------------------------------------------------------------------------
# Estado (chats registrados y avisos ya enviados)
# ---------------------------------------------------------------------------

def _leer_estado():
    if FICHERO_ESTADO.exists():
        try:
            return json.loads(FICHERO_ESTADO.read_text())
        except json.JSONDecodeError:
            pass
    return {'chats': [], 'enviados': {}}


def _guardar_estado(estado):
    ESTADO.mkdir(parents=True, exist_ok=True)
    FICHERO_ESTADO.write_text(json.dumps(estado, ensure_ascii=False, indent=2))


def _registrar_chat(estado, chat_id):
    if chat_id not in estado['chats']:
        estado['chats'].append(chat_id)
        _guardar_estado(estado)


# ---------------------------------------------------------------------------
# Predicción
# ---------------------------------------------------------------------------

def _datos_al_dia(slug, actualizar_datos=True):
    config, analizador = cargar_loteria(slug)
    if actualizar_datos:
        nombre, modulo, _ = LOTERIAS[slug]
        hoy = datetime.date.today()
        try:
            actualizar(nombre, config['excel_file'], modulo, hoy, hoy, 0.4)
        except SystemExit:
            pass
        except Exception as e:  # noqa: BLE001
            print(f'  Aviso: no se pudo actualizar {nombre}: {e}')
    datos = load_and_prepare_data(config['excel_file'], analizador)
    datos['Timestamp'] = pd.to_datetime(datos['Timestamp'])
    return datos.sort_values('Timestamp').reset_index(drop=True)


def _formato_lista(slug, hora, tabla, ctx, datos):
    emoji = LOTERIAS[slug][2]
    nombre = LOTERIAS[slug][0]
    ultimo = datos.loc[datos['Timestamp'].idxmax()]
    lineas = [f'<b>{emoji} {nombre} · {hora[:5]}</b>',
              f'Sorteo: {ctx["fecha"]:%d/%m %H:%M} · anterior: {ctx["prev_animal"]}']
    if ctx['fecha'].date() != datetime.date.today():
        lineas.append('⚠️ Esa hora ya pasó hoy: esta lista es para el próximo día.')
    lineas.append('')
    for i, fila in tabla.iterrows():
        num = ANIMAL_A_NUM_OFICIAL.get(fila['animal'])
        num_txt = f'{int(num):02d}' if num is not None else '--'
        lineas.append(f'{i}. <b>{fila["animal"]}</b>  <code>{num_txt}</code>')
    lineas.append('')
    lineas.append(f'Último resultado: {ultimo["Animal"]} · '
                  f'{ultimo["Timestamp"]:%d/%m %H:%M}')
    return '\n'.join(lineas)


def _predecir(slug, hora=None, top=5, actualizar_datos=True):
    datos = _datos_al_dia(slug, actualizar_datos)
    tabla, ctx = predecir_siguiente(datos, _modelo_binario(), hora=hora, top=top)
    return _formato_lista(slug, ctx['hora'], tabla, ctx, datos)


def _proxima_jugada(momento=None, solo_slug=None):
    """(slug, hora, fecha) de la próxima jugada del plan desde `momento`."""
    ahora = momento or datetime.datetime.now()
    mejor = None
    for salto in range(8):
        fecha = (ahora + datetime.timedelta(days=salto)).date()
        for slug, horas in PLAN.get(fecha.weekday(), {}).items():
            if solo_slug and slug != solo_slug:
                continue
            for h in horas:
                ts = pd.Timestamp(f'{fecha} {h}')
                if ts > ahora and (mejor is None or ts < mejor[0]):
                    mejor = (ts, slug, h, fecha)
    if mejor is None:
        return None, None, None
    return mejor[1], mejor[2], mejor[3]


# ---------------------------------------------------------------------------
# Comandos
# ---------------------------------------------------------------------------

AYUDA = (
    '<b>Lista Top-5</b>\n\n'
    '/siguiente — próxima jugada del plan\n'
    '/lotto — próxima de Lotto Activo\n'
    '/granjita — próxima de La Granjita\n'
    '/l17 /l19 — Lotto Activo 17:00 / 19:00\n'
    '/g13 /g17 /g19 — La Granjita 13:00 / 17:00 / 19:00\n'
    '/plan — calendario semanal\n\n'
    'Los avisos automáticos llegan 15 min antes de cada jugada.'
)


def _comando(texto):
    partes = texto.strip().split()
    cmd = partes[0].lower().split('@')[0]
    return cmd, partes[1:]


def _responder(chat_id, texto, estado):
    _enviar(chat_id, texto)
    _guardar_estado(estado)


def _manejar(chat_id, texto, estado):
    cmd, args = _comando(texto)
    fijos = {'/l17': ('lotto_activo', '17:00'), '/l19': ('lotto_activo', '19:00'),
             '/g13': ('la_granjita', '13:00'), '/g17': ('la_granjita', '17:00'),
             '/g19': ('la_granjita', '19:00')}

    if cmd in ('/start', '/ayuda', '/help'):
        _responder(chat_id, f'{AYUDA}\n\nTu chat_id es <code>{chat_id}</code>.', estado)
        return True

    if cmd in fijos:
        slug, hora = fijos[cmd]
        print(f'  {slug} {hora} (a petición)')
        _responder(chat_id, _predecir(slug, hora), estado)
        return True

    if cmd in ('/lotto', '/granjita'):
        slug = 'lotto_activo' if cmd == '/lotto' else 'la_granjita'
        _, hora, _ = _proxima_jugada(solo_slug=slug)
        _responder(chat_id, _predecir(slug, hora), estado)
        return True

    if cmd in ('/siguiente', '/hoy', '/lista'):
        slug, hora, fecha = _proxima_jugada()
        if not slug:
            _responder(chat_id, 'No hay jugadas programadas.', estado)
            return True
        textos = [f'<b>Próxima jugada: {DIAS[fecha.weekday()]} {hora}</b>',
                  _predecir(slug, hora)]
        # Si a esa misma hora toca otra lotería del plan, se manda también.
        for otro in PLAN.get(fecha.weekday(), {}):
            if otro != slug and hora in PLAN[fecha.weekday()][otro]:
                textos.append(_predecir(otro, hora))
        _responder(chat_id, '\n\n'.join(textos), estado)
        return True

    if cmd == '/plan':
        lineas = ['<b>Calendario semanal</b>']
        for d in range(7):
            if d not in PLAN:
                continue
            partes = []
            for slug, horas in PLAN[d].items():
                partes.append(f'{LOTERIAS[slug][2]} {LOTERIAS[slug][0]}: '
                              f'{", ".join(horas)}')
            lineas.append(f'<b>{DIAS[d].capitalize()}</b> — ' + ' · '.join(partes))
        lineas.append('')
        lineas.append('Núcleo 100 Bs/animal · satélites (LG mar 17:00, sáb 13:00) 50 Bs')
        _responder(chat_id, '\n'.join(lineas), estado)
        return True

    _responder(chat_id, 'No entiendo ese comando.\n\n' + AYUDA, estado)
    return True


# ---------------------------------------------------------------------------
# Avisos automáticos
# ---------------------------------------------------------------------------

def _avisos_pendientes(ahora, estado):
    hoy = ahora.date().isoformat()
    enviados = set(estado['enviados'].get(hoy, []))
    pendientes = []
    for slug, horas in PLAN.get(ahora.weekday(), {}).items():
        for hora in horas:
            objetivo = datetime.datetime.combine(ahora.date(),
                                                 datetime.time.fromisoformat(hora))
            aviso = objetivo - datetime.timedelta(minutes=MINUTOS_ANTES)
            clave = f'{slug}:{hora}'
            if clave in enviados:
                continue
            if aviso <= ahora < objetivo:
                pendientes.append((clave, slug, hora))
    return pendientes


def _marcar_enviado(estado, clave, ahora):
    hoy = ahora.date().isoformat()
    estado['enviados'].setdefault(hoy, []).append(clave)
    # Limpieza de días viejos
    for dia in list(estado['enviados']):
        if dia < hoy:
            del estado['enviados'][dia]
    _guardar_estado(estado)


def _enviar_avisos(estado):
    ahora = datetime.datetime.now()
    for clave, slug, hora in _avisos_pendientes(ahora, estado):
        if not estado['chats']:
            continue
        print(f'  Aviso {slug} {hora} -> {len(estado["chats"])} chat(s)')
        try:
            texto = _predecir(slug, hora)
        except Exception as e:  # noqa: BLE001
            print(f'  Error calculando {slug} {hora}: {e}')
            continue
        for chat_id in estado['chats']:
            _enviar(chat_id, texto)
        _marcar_enviado(estado, clave, ahora)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sin-avisos', action='store_true',
                        help='no manda los avisos automáticos; solo atiende comandos')
    parser.add_argument('--prueba', action='store_true',
                        help='manda una lista de prueba a los chats registrados y sale')
    args = parser.parse_args(argv)

    os.chdir(BASE)
    estado = _leer_estado()

    if args.prueba:
        if not estado['chats']:
            raise SystemExit('No hay chats registrados: arranca el bot y manda /start.')
        slug, hora, _ = _proxima_jugada()
        texto = _predecir(slug, hora)
        for chat_id in estado['chats']:
            print('Enviado a', chat_id, '->', _enviar(chat_id, texto))
        return 0

    print('Bot arrancado. Ctrl+C para parar.')
    _api('getMe')
    offset = None
    while True:
        try:
            params = {'timeout': 30, 'allowed_updates': ['message']}
            if offset is not None:
                params['offset'] = offset
            updates = _api('getUpdates', **params)
            for upd in updates:
                offset = upd['update_id'] + 1
                msg = upd.get('message') or {}
                chat_id = msg.get('chat', {}).get('id')
                texto = msg.get('text', '')
                if not chat_id or not texto.startswith('/'):
                    continue
                _registrar_chat(estado, chat_id)
                print(f'  Comando {texto} de {chat_id}')
                try:
                    _manejar(chat_id, texto, estado)
                except Exception as e:  # noqa: BLE001
                    print(f'  Error: {e}')
                    _enviar(chat_id, f'Error calculando la lista: <code>{e}</code>')
        except requests.RequestException as e:
            print(f'  Sin conexión con Telegram: {e}')
            time.sleep(5)

        if not args.sin_avisos:
            _enviar_avisos(estado)


if __name__ == '__main__':
    raise SystemExit(main())
