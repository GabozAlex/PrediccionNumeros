"""
Entrena modelos ML en una o todas las loterías.

Uso:
    python train_all.py                          # menú interactivo (compatibilidad)
    python train_all.py --modelos random_forest,xgboost
    python train_all.py --modelos todos --loteria la_granjita
    python train_all.py --listar
"""

import argparse
import importlib
import os
import sys
import time
from contextlib import redirect_stdout
import io

from loteria_ml import MODEL_REGISTRY, modelos_disponibles
from utils import load_and_prepare_data


LOTTERIES = [
    {'name': 'Lotto Activo', 'module': 'lotto_activo'},
    {'name': 'La Granjita', 'module': 'la_granjita'},
    {'name': 'Selva Plus', 'module': 'selva_plus'},
    {'name': 'Lotto Activo Rd Int', 'module': 'lotto_rd_int'},
    {'name': 'Lotto Activo RD', 'module': 'lotto_activo_rd'},
]


def import_modules(solo=None):
    loterias = []
    for lot in LOTTERIES:
        if solo and solo.lower() not in (lot['module'], lot['name'].lower()):
            continue
        try:
            mod = importlib.import_module(lot['module'])
        except Exception as e:
            print(f"  No se pudo importar {lot['module']}: {e}")
            continue
        loterias.append({
            'name': lot['name'],
            'module': lot['module'],
            'analizador': mod.analizador,
            'config': mod.CONFIG,
        })
    return loterias


def load_data(lot):
    excel_file = lot['config']['excel_file']
    if not os.path.exists(excel_file):
        print(f"  Archivo no encontrado: {excel_file}")
        return None
    with redirect_stdout(io.StringIO()):
        return load_and_prepare_data(excel_file, lot['analizador'])


def train_lottery(lot, slug):
    analizador = lot['analizador']
    print(f"\n{'=' * 60}")
    print(f"  {MODEL_REGISTRY[slug]['label'].upper()} - {lot['name']}")
    print(f"{'=' * 60}")

    datos = load_data(lot)
    if datos is None or len(datos) < 50:
        print(f"  Datos insuficientes: {len(datos) if datos is not None else 0} registros")
        return False

    t0 = time.time()
    try:
        _, metricas = analizador.entrenar_modelo(slug, datos)
    except Exception as e:
        print(f"  ERROR: {e}")
        return False

    print(f"  Train={metricas['n_train']} Test={metricas['n_test']} ({time.time() - t0:.1f}s)")
    print(f"  Top-5={metricas['top5']:.2%}  Top-10={metricas['top10']:.2%}  "
          f"Top-25={metricas['top25']:.2%}  (azar {metricas['baseline_top25']:.2%})")
    print(f"  LogLoss={metricas['logloss']:.4f}")
    return True


def resolver_modelos(entrada):
    disponibles = modelos_disponibles()
    if entrada.strip().lower() == 'todos':
        slugs = list(MODEL_REGISTRY)
    else:
        slugs = [s.strip() for s in entrada.split(',') if s.strip()]

    desconocidos = [s for s in slugs if s not in MODEL_REGISTRY]
    if desconocidos:
        print(f"Modelos desconocidos: {desconocidos}")
        print(f"Registrados: {list(MODEL_REGISTRY)}")
        return []
    omitidos = [s for s in slugs if s not in disponibles]
    if omitidos:
        print(f"Omitidos (dependencia no instalada): {omitidos}")
    return [s for s in slugs if s in disponibles]


def menu_interactivo():
    disponibles = modelos_disponibles()
    print("TRAIN ALL - ENTRENAR MODELOS EN TODAS LAS LOTERIAS\n")
    slugs = list(disponibles)
    for i, slug in enumerate(slugs, 1):
        print(f"{i}. {disponibles[slug]}")
    print(f"{len(slugs) + 1}. Todos")

    opcion = input("\nSelecciona opcion: ").strip()
    try:
        idx = int(opcion) - 1
    except ValueError:
        print("Opcion no valida")
        return []
    if idx == len(slugs):
        return slugs
    if 0 <= idx < len(slugs):
        return [slugs[idx]]
    print("Opcion no valida")
    return []


def main(argv=None):
    parser = argparse.ArgumentParser(description="Entrenar modelos ML por lotería")
    parser.add_argument('--modelos', default=None,
                        help="lista separada por comas o 'todos' (sin argumento: menú interactivo)")
    parser.add_argument('--loteria', default=None, help="slug o nombre; por defecto todas")
    parser.add_argument('--listar', action='store_true', help="listar modelos disponibles y salir")
    args = parser.parse_args(argv)

    if args.listar:
        for slug, label in modelos_disponibles().items():
            print(f"  {slug:<24} {label}")
        faltan = [s for s in MODEL_REGISTRY if s not in modelos_disponibles()]
        if faltan:
            print(f"\n  No instalados: {', '.join(faltan)}")
        return 0

    if args.modelos is None:
        slugs = menu_interactivo()
    else:
        slugs = resolver_modelos(args.modelos)

    if not slugs:
        return 1

    loterias = import_modules(args.loteria)
    if not loterias:
        print(f"No se encontró la lotería: {args.loteria}")
        return 1

    ok = 0
    total = 0
    for slug in slugs:
        for lot in loterias:
            total += 1
            if train_lottery(lot, slug):
                ok += 1
            time.sleep(0.5)

    print(f"\nEntrenamiento completado: {ok}/{total} modelos guardados en modelos/")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
