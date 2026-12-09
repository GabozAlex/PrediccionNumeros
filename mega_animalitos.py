"""Registro de Mega Animalitos (juegoactivo.com).

Mega Animalitos sortea cada 2 minutos, paga 30x y usa 38 animales. El sitio
solo publica los ÚLTIMOS 10 sorteos y no guarda histórico (la lotería arrancó
el 2026-12-09), así que hay que encuestar la página cada minuto y acumular.

Uso:
    python3 mega_animalitos.py --recientes    # una pasada, imprime y guarda
    python3 mega_animalitos.py --vigilar      # bucle cada 60 s (dejar corriendo)
    python3 mega_animalitos.py --estado       # resumen de lo acumulado

Salida: data/MegaAnimalitos.csv (fecha,hora,num_oficial,num_interno,animal)
"""

import argparse
import datetime
import re
import time
import unicodedata
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from utils import ANIMAL_A_NUM_OFICIAL

BASE = Path(__file__).resolve().parent
URL = 'https://juegoactivo.com/resultados/animalitos/hoy'
CSV = BASE / 'data/MegaAnimalitos.csv'
SECCION = 'Mega Animalitos'
HEADERS = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 '
                         '(KHTML, like Gecko) Chrome/126 Safari/537.36'}
COLUMNAS = ['fecha', 'hora', 'num_oficial', 'num_interno', 'animal']


def _a_24h(texto):
    """'4:17pm' -> '16:17'. Tolera '4pm' sin minutos."""
    t = texto.strip().lower().replace(' ', '')
    fmt = '%I:%M%p' if ':' in t else '%I%p'
    return datetime.datetime.strptime(t, fmt).strftime('%H:%M')


def _clave(animal):
    """'Delfín' -> 'DELFIN' (sin acentos, mayúsculas)."""
    plano = unicodedata.normalize('NFD', animal.upper())
    return ''.join(c for c in plano if unicodedata.category(c) != 'Mn')


def _numeros(animal, texto_num, img):
    """(número oficial del ticket, interno 0..37).

    La web no muestra número en Delfín y usa imágenes 1..38 (38 = Delfín), así
    que el oficial se toma del mapa del ticket y el interno se normaliza.
    """
    oficial = ANIMAL_A_NUM_OFICIAL.get(_clave(animal))
    if oficial is None:
        digitos = re.sub(r'\D', '', texto_num or '')
        oficial = int(digitos) if digitos else None
    interno = ''
    if img and img.get('src'):
        trozo = img['src'].rsplit('/', 1)[-1].split('.')[0]
        if trozo.isdigit():
            interno = str(int(trozo) % 38)
    return oficial, interno


def scrape_recientes(session=None, timeout=30):
    """Últimos sorteos publicados de Mega Animalitos."""
    session = session or requests.Session()
    resp = session.get(URL, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, 'lxml')

    cabecera = None
    for h2 in soup.find_all('h2'):
        texto = ' '.join(h2.get_text(' ', strip=True).split())
        if texto == f'Resultados {SECCION}':
            cabecera = h2
            break
    if cabecera is None:
        raise RuntimeError(f'No se encontró la sección "Resultados {SECCION}"')

    contenedor = cabecera.find_next('div', class_='items')
    if contenedor is None:
        return []

    registros = []
    for item in contenedor.select('div.item'):
        num = item.select_one('div.number')
        animal = item.select_one('h3.title')
        hora = item.select_one('h4.info b')
        img = item.select_one('div.img-box img')
        if not (num and animal and hora):
            continue
        alt = img.get('alt', '') if img else ''
        m = re.search(r'(\d{2})-(\d{2})-(\d{4})', alt)
        if m:
            dia, mes, anio = (int(x) for x in m.groups())
            fecha = datetime.date(anio, mes, dia).isoformat()
        else:
            fecha = datetime.date.today().isoformat()
        animal_txt = animal.get_text(strip=True).upper()
        oficial, interno = _numeros(animal_txt, num.get_text(), img)
        registros.append({
            'fecha': fecha,
            'hora': _a_24h(hora.get_text()),
            'num_oficial': f'{oficial:02d}' if oficial is not None else '',
            'num_interno': interno,
            'animal': animal_txt,
        })
    return registros


def guardar(registros):
    """Añade solo los sorteos nuevos (clave fecha+hora). Devuelve cuántos."""
    if not registros:
        return 0
    nuevo = pd.DataFrame(registros, columns=COLUMNAS)
    if CSV.exists():
        viejo = pd.read_csv(CSV, dtype=str)
        antes = len(viejo)
        junto = pd.concat([viejo, nuevo], ignore_index=True)
    else:
        antes = 0
        junto = nuevo
    junto = junto.drop_duplicates(subset=['fecha', 'hora'], keep='last')
    junto = junto.sort_values(['fecha', 'hora']).reset_index(drop=True)
    CSV.parent.mkdir(parents=True, exist_ok=True)
    junto.to_csv(CSV, index=False)
    return len(junto) - antes


def estado():
    if not CSV.exists():
        print('Todavía no hay datos. Corre --vigilar un rato.')
        return
    d = pd.read_csv(CSV, dtype=str)
    print(f'{len(d)} sorteos · {d.fecha.min()} .. {d.fecha.max()} · '
          f'{d.fecha.nunique()} día(s)')
    print(f'Horas cubiertas: {d.hora.min()} .. {d.hora.max()}')
    conteo = d['animal'].value_counts()
    print(f'\nAnimales distintos: {len(conteo)}')
    print('Más frecuentes: ' + ', '.join(f'{a} {n}' for a, n in conteo.head(5).items()))
    print('Menos frecuentes: ' + ', '.join(f'{a} {n}' for a, n in conteo.tail(5).items()))

    interno = pd.to_numeric(d['num_interno'], errors='coerce').dropna().astype(int)
    cuentas = interno.value_counts().reindex(range(38), fill_value=0).sort_index()
    esperado = len(interno) / 38
    print(f'\nEsperado por animal si es justo: {esperado:.1f}')
    try:
        from scipy.stats import chisquare
        chi, p = chisquare(cuentas.values)
        print(f'Chi-cuadrado de uniformidad (38 animales): p = {p:.4f} '
              f'({"sin sesgo" if p > 0.05 else "POSIBLE SESGO"})')
    except Exception as e:  # noqa: BLE001
        print(f'(no se pudo calcular chi-cuadrado: {e})')


def huecos():
    """Sorteos que faltan entre el primero y el último de cada día (cada 2 min)."""
    if not CSV.exists():
        print('Todavía no hay datos.')
        return
    d = pd.read_csv(CSV, dtype=str)
    total_falta = 0
    for fecha, g in d.groupby('fecha'):
        horas = sorted(g['hora'])
        ini = datetime.datetime.combine(datetime.date.fromisoformat(fecha),
                                        datetime.time.fromisoformat(horas[0]))
        fin = datetime.datetime.combine(datetime.date.fromisoformat(fecha),
                                        datetime.time.fromisoformat(horas[-1]))
        esperados = []
        t = ini
        while t <= fin:
            esperados.append(t.strftime('%H:%M'))
            t += datetime.timedelta(minutes=2)
        faltan = [h for h in esperados if h not in set(horas)]
        total_falta += len(faltan)
        estado_txt = 'sin huecos' if not faltan else f'faltan {len(faltan)}'
        print(f'{fecha}: {len(horas)} registrados de {len(esperados)} posibles '
              f'({horas[0]}..{horas[-1]}) → {estado_txt}')
        if faltan:
            print('   ' + ', '.join(faltan[:15]) + (' …' if len(faltan) > 15 else ''))
    print(f'\nTotal de sorteos perdidos en la ventana observada: {total_falta}')


def vigilar(intervalo=60):
    print(f'Vigilando {SECCION} cada {intervalo}s. Ctrl+C para parar.')
    session = requests.Session()
    while True:
        try:
            regs = scrape_recientes(session)
            nuevos = guardar(regs)
            if nuevos:
                ultimo = regs[-1]
                print(f'  +{nuevos} · último {ultimo["hora"]} '
                      f'{ultimo["animal"]} ({ultimo["num_oficial"]})', flush=True)
        except Exception as e:  # noqa: BLE001
            print(f'  error: {e}', flush=True)
        time.sleep(intervalo)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--recientes', action='store_true')
    g.add_argument('--vigilar', action='store_true')
    g.add_argument('--estado', action='store_true')
    g.add_argument('--huecos', action='store_true')
    p.add_argument('--intervalo', type=int, default=60)
    args = p.parse_args(argv)

    if args.estado:
        estado()
        return 0
    if args.huecos:
        huecos()
        return 0
    if args.recientes:
        regs = scrape_recientes()
        for r in regs:
            print(f'  {r["fecha"]} {r["hora"]}  {r["num_oficial"]} {r["animal"]:<10} '
                  f'(interno {r["num_interno"]})')
        print(f'\n{len(regs)} sorteos · nuevos guardados: {guardar(regs)}')
        return 0
    vigilar(args.intervalo)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
