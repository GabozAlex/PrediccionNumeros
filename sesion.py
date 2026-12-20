#!/usr/bin/env python3
"""Control de ciclos de apuestas del plan Top-5.

Un ciclo tiene una línea de salida clara: N jugadas, una caja inicial, un piso
de seguridad y una regla de retiro. Solo cuentan las boletas realmente jugadas.

Uso:
    python3 sesion.py estado
    python3 sesion.py registrar --loteria "La Granjita" --hora 17:00 \
        --animales "PAVO|CEBRA|CHIVO|ARDILLA|TORO" --acierto si \
        --animal-real "PAVO 17"
    python3 sesion.py cerrar
    python3 sesion.py historial
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
RESULTADOS = BASE / 'resultados'
ESTADO_PATH = RESULTADOS / 'ciclo_estado.json'
ACTUAL_PATH = RESULTADOS / 'ciclo_actual.csv'
CICLOS_PATH = RESULTADOS / 'ciclos.csv'
PENDIENTES_PATH = RESULTADOS / 'ciclo_pendientes.json'
ARCHIVO_DIR = RESULTADOS / 'ciclos'

COLUMNAS = [
    'juego', 'fecha', 'loteria', 'hora', 'animales', 'stake', 'apostado',
    'acierto', 'animal_real', 'pago_bruto', 'ganancia_neta', 'caja_final', 'nota',
]
COLUMNAS_CICLOS = [
    'ciclo', 'fecha_inicio', 'fecha_fin', 'juegos_objetivo', 'juegos_jugados',
    'caja_inicial', 'caja_final', 'invertido', 'pagado', 'neto', 'roi_pct',
    'retirado', 'nota',
]

ESTADO_DEFAULT = {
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


def cargar_estado() -> dict:
    if ESTADO_PATH.exists():
        with open(ESTADO_PATH, encoding='utf-8') as f:
            estado = json.load(f)
    else:
        estado = dict(ESTADO_DEFAULT)
        guardar_estado(estado)
    for clave, valor in ESTADO_DEFAULT.items():
        estado.setdefault(clave, valor)
    return estado


def guardar_estado(estado: dict) -> None:
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    ESTADO_PATH.write_text(
        json.dumps(estado, ensure_ascii=False, indent=2), encoding='utf-8'
    )


def cargar_jugadas() -> pd.DataFrame:
    if ACTUAL_PATH.exists():
        df = pd.read_csv(ACTUAL_PATH)
        for col in COLUMNAS:
            if col not in df.columns:
                df[col] = None
        return df[COLUMNAS]
    return pd.DataFrame(columns=COLUMNAS)


def guardar_jugadas(df: pd.DataFrame) -> None:
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    df.to_csv(ACTUAL_PATH, index=False)


def cargar_ciclos() -> pd.DataFrame:
    if CICLOS_PATH.exists():
        return pd.read_csv(CICLOS_PATH)
    return pd.DataFrame(columns=COLUMNAS_CICLOS)


def guardar_ciclos(df: pd.DataFrame) -> None:
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    df.to_csv(CICLOS_PATH, index=False)


def cargar_pendientes() -> list:
    if PENDIENTES_PATH.exists():
        with open(PENDIENTES_PATH, encoding='utf-8') as f:
            return json.load(f)
    return []


def guardar_pendientes(items: list) -> None:
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    PENDIENTES_PATH.write_text(
        json.dumps(items, ensure_ascii=False, indent=2), encoding='utf-8'
    )


def quitar_pendiente(fecha: str, loteria: str, hora: str) -> bool:
    pend = cargar_pendientes()
    resto = [p for p in pend
             if (p['fecha'], p['loteria'], p['hora']) != (fecha, loteria, hora)]
    if len(resto) != len(pend):
        guardar_pendientes(resto)
        return True
    return False


def calcular_stats(df: pd.DataFrame, estado: dict) -> dict:
    objetivo = int(estado['juego_objetivo'])
    caja_inicial = float(estado['caja_inicial'])
    piso = float(estado['piso'])
    retiro_pct = float(estado['retiro_pct'])

    n = len(df)
    invertido = float(df['apostado'].sum()) if n else 0.0
    pagado = float(df['pago_bruto'].sum()) if n else 0.0
    neto = float(df['ganancia_neta'].sum()) if n else 0.0
    caja = caja_inicial + neto
    aciertos = int((df['acierto'] == 'si').sum()) if n else 0
    tasa = aciertos / n if n else 0.0
    roi = neto / invertido if invertido else 0.0

    racha_actual = 0
    racha_max = 0
    if n:
        for valor in df['acierto'].astype(str):
            if valor == 'no':
                racha_actual += 1
                racha_max = max(racha_max, racha_actual)
            else:
                racha_actual = 0

    cajas = [caja_inicial]
    if n:
        cajas += list(caja_inicial + df['ganancia_neta'].astype(float).cumsum())
    pico = cajas[0]
    drawdown = 0.0
    for valor in cajas:
        pico = max(pico, valor)
        drawdown = max(drawdown, pico - valor)

    completo = n >= objetivo
    retiro = max(neto, 0.0) * retiro_pct

    return {
        'ciclo': int(estado['ciclo']),
        'objetivo': objetivo,
        'jugadas': n,
        'restantes': max(objetivo - n, 0),
        'caja_inicial': caja_inicial,
        'caja': caja,
        'piso': piso,
        'invertido': invertido,
        'pagado': pagado,
        'neto': neto,
        'roi': roi,
        'aciertos': aciertos,
        'tasa': tasa,
        'racha_actual': racha_actual,
        'racha_max': racha_max,
        'drawdown': drawdown,
        'completo': completo,
        'piso_alcanzado': caja <= piso,
        'retiro': retiro,
        'caja_tras_retiro': caja - retiro,
    }


def imprimir_estado(stats: dict) -> None:
    print(f"\n=== CICLO {stats['ciclo']} · {stats['jugadas']}/{stats['objetivo']} jugadas ===")
    print(f"Caja: {stats['caja']:,.0f} Bs  (inicial {stats['caja_inicial']:,.0f}) · "
          f"piso {stats['piso']:,.0f} Bs")
    print(f"Faltan: {stats['restantes']} jugadas")
    print(f"Aciertos: {stats['aciertos']} ({stats['tasa'] * 100:.1f} %) · "
          f"racha actual de fallos: {stats['racha_actual']} · "
          f"racha máx: {stats['racha_max']}")
    print(f"Invertido: {stats['invertido']:,.0f} Bs · Pagado: {stats['pagado']:,.0f} Bs · "
          f"Neto: {stats['neto']:+,.0f} Bs · ROI: {stats['roi'] * 100:+.1f} %")
    print(f"Drawdown máx: {stats['drawdown']:,.0f} Bs")

    if stats['jugadas']:
        equilibrio = stats['jugadas'] / 6
        diferencia = stats['aciertos'] - equilibrio
        if diferencia > 0:
            marcha = f"vas {diferencia:+.1f} por encima del parejo"
        elif diferencia < 0:
            marcha = f"vas {abs(diferencia):.1f} por debajo del parejo"
        else:
            marcha = "estás justo en el parejo"
        print(f"Parejo: 1 acierto cada 6 jugadas (16,7 %). Con {stats['jugadas']} jugadas "
              f"el punto de equilibrio es {equilibrio:.1f} aciertos; llevas "
              f"{stats['aciertos']} → {marcha}.")
    else:
        print("Parejo: 1 acierto cada 6 jugadas (16,7 %). Todavía no hay jugadas.")

    if stats['piso_alcanzado']:
        print("\n*** PISO ALCANZADO: parar el ciclo y revisar. ***")
    elif stats['completo']:
        print(f"\n*** CICLO COMPLETO: retiro sugerido {stats['retiro']:,.0f} Bs "
              f"(50 % del neto). Caja tras retiro: {stats['caja_tras_retiro']:,.0f} Bs. ***")
    else:
        print(f"\nSiguiente jugada: {stats['jugadas'] + 1} de {stats['objetivo']}.")


def _normalizar(df: pd.DataFrame, origen: str) -> pd.DataFrame:
    vacio = pd.DataFrame(columns=[
        'fecha', 'loteria', 'hora', 'animales', 'stake', 'apostado',
        'acierto', 'animal_real', 'pago', 'neto', 'origen',
    ])
    if df is None or df.empty:
        return vacio
    col_stake = 'stake_por_animal' if 'stake_por_animal' in df.columns else 'stake'
    col_apostado = 'total_apostado' if 'total_apostado' in df.columns else 'apostado'
    out = pd.DataFrame({
        'fecha': pd.to_datetime(df['fecha'], errors='coerce').dt.strftime('%Y-%m-%d'),
        'loteria': df['loteria'].astype(str),
        'hora': df['hora'].astype(str),
        'animales': df['animales'].astype(str),
        'stake': pd.to_numeric(df[col_stake], errors='coerce').fillna(0),
        'apostado': pd.to_numeric(df[col_apostado], errors='coerce').fillna(0),
        'acierto': df['acierto'].astype(str).str.lower().str.strip(),
        'animal_real': df['animal_real'].fillna('').astype(str),
        'pago': pd.to_numeric(df['pago_bruto'], errors='coerce').fillna(0),
        'neto': pd.to_numeric(df['ganancia_neta'], errors='coerce').fillna(0),
        'origen': origen,
    })
    out['u'] = out['neto'] / out['stake'].replace(0, pd.NA)
    return out.sort_values(['fecha', 'hora']).reset_index(drop=True)


def _resumen(df: pd.DataFrame) -> dict:
    n = len(df)
    ganadas = int((df['acierto'] == 'si').sum()) if n else 0
    apostado = float(df['apostado'].sum()) if n else 0.0
    pagado = float(df['pago'].sum()) if n else 0.0
    neto = float(df['neto'].sum()) if n else 0.0
    unidades = float(df['u'].fillna(0).sum()) if 'u' in df.columns and n else 0.0
    racha = 0
    racha_max = 0
    if n:
        for valor in df['acierto']:
            racha = racha + 1 if valor == 'no' else 0
            racha_max = max(racha_max, racha)
    return {
        'jugadas': n,
        'ganadas': ganadas,
        'perdidas': n - ganadas,
        'tasa': ganadas / n if n else 0.0,
        'apostado': apostado,
        'pagado': pagado,
        'neto': neto,
        'unidades': unidades,
        'roi': neto / apostado if apostado else 0.0,
        'racha_max': racha_max,
    }


def _imprimir_tabla(df: pd.DataFrame, caja_inicial=None) -> None:
    if caja_inicial is None:
        print(f"  {'#':>3}  {'fecha':<11} {'lotería':<14} {'hora':>5} "
              f"{'apostado':>9} {'resultado':<8} {'salió':<13} {'neto':>9} {'U':>6} {'acum':>9}")
    else:
        print(f"  {'#':>3}  {'fecha':<11} {'lotería':<14} {'hora':>5} "
              f"{'apostado':>9} {'resultado':<8} {'salió':<13} {'neto':>9} {'U':>6} {'caja':>9}")
    acum = 0.0
    for i, r in enumerate(df.itertuples(), 1):
        acum += r.neto
        resultado = 'GANÓ' if r.acierto == 'si' else 'perdió'
        salida = r.animal_real if r.animal_real else '—'
        bolsa = caja_inicial + acum if caja_inicial is not None else acum
        unidad = f"{r.u:+.0f}" if pd.notna(r.u) else '—'
        print(f"  {i:>3}  {r.fecha:<11} {r.loteria:<14} {r.hora:>5} "
              f"{r.apostado:>9,.0f} {resultado:<8} {salida:<13} "
              f"{r.neto:>+9,.0f} {unidad:>6} {bolsa:>9,.0f}")


def _imprimir_resumen(df: pd.DataFrame, etiqueta: str = 'Subtotal') -> None:
    s = _resumen(df)
    print(f"  {etiqueta}: {s['jugadas']} jugadas · {s['ganadas']} ganadas / "
          f"{s['perdidas']} perdidas ({s['tasa'] * 100:.1f} %) · "
          f"apostado {s['apostado']:,.0f} Bs · pagado {s['pagado']:,.0f} Bs · "
          f"neto {s['neto']:+,.0f} Bs ({s['unidades']:+.0f} U) · "
          f"ROI {s['roi'] * 100:+.1f} %")


def _imprimir_dias(df: pd.DataFrame) -> None:
    print(f"  {'fecha':<11} {'juegos':>6} {'G':>2} {'P':>2} "
          f"{'apostado':>9} {'pagado':>9} {'neto':>9} {'U':>6} {'acum':>9}")
    acum = 0.0
    for fecha, grupo in df.groupby('fecha', sort=True):
        s = _resumen(grupo)
        acum += s['neto']
        print(f"  {fecha:<11} {s['jugadas']:>6} {s['ganadas']:>2} {s['perdidas']:>2} "
              f"{s['apostado']:>9,.0f} {s['pagado']:>9,.0f} {s['neto']:>+9,.0f} "
              f"{s['unidades']:>+6.0f} {acum:>9,.0f}")


def cmd_contabilidad(args) -> None:
    estado = cargar_estado()
    bloques = []

    hist_path = RESULTADOS / 'plan_top5.csv'
    if hist_path.exists():
        bloques.append((
            'HISTÓRICO ANTERIOR · plan previo (fuera del ciclo)',
            _normalizar(pd.read_csv(hist_path), 'historico'),
            None,
        ))

    if ARCHIVO_DIR.exists():
        for archivo in sorted(ARCHIVO_DIR.glob('ciclo_*.csv')):
            numero = archivo.stem.replace('ciclo_', '')
            bloques.append((
                f'CICLO {int(numero)} · cerrado',
                _normalizar(pd.read_csv(archivo), f'ciclo_{numero}'),
                None,
            ))

    actual = cargar_jugadas()
    if not actual.empty:
        bloques.append((
            f"CICLO {estado['ciclo']} · EN CURSO",
            _normalizar(actual, 'actual'),
            float(estado['caja_inicial']),
        ))

    print(f"\n{'=' * 92}")
    print("  CONTABILIDAD DE JUGADAS")
    print(f"{'=' * 92}")

    total = []
    por_dia = getattr(args, 'por_dia', False)
    for titulo, df, caja in bloques:
        print(f"\n  {titulo}")
        print(f"  {'─' * 88}")
        if por_dia:
            _imprimir_dias(df)
        else:
            _imprimir_tabla(df, caja)
        print()
        _imprimir_resumen(df)
        total.append(df)

    if total:
        todo = pd.concat(total, ignore_index=True)
        print(f"\n{'=' * 92}")
        _imprimir_resumen(todo, etiqueta='TOTAL GENERAL')
        s = _resumen(todo)
        print(f"  Racha máxima de fallos: {s['racha_max']} · "
              f"stake actual: {estado['stake']:.0f} Bs/animal")
        print(f"{'=' * 92}")

    stats = calcular_stats(cargar_jugadas(), estado)
    print(f"\n  CICLO {stats['ciclo']} · LÍNEA DE SALIDA")
    print(f"  {'─' * 88}")
    print(f"  Inicio: {estado['fecha_inicio']} · Meta: {stats['objetivo']} jugadas · "
          f"Progreso: {stats['jugadas']}/{stats['objetivo']} (faltan {stats['restantes']})")
    print(f"  Caja: {stats['caja']:,.0f} Bs (inicial {stats['caja_inicial']:,.0f}) · "
          f"piso {stats['piso']:,.0f} Bs · retiro al cerrar: "
          f"{estado['retiro_pct'] * 100:.0f} % del neto positivo")
    print("  Termina cuando: se completan las 50 jugadas, o la caja toca el piso "
          "(lo que ocurra primero).\n")


def cmd_pendiente(args) -> None:
    fecha = args.fecha or date.today().isoformat()
    pend = cargar_pendientes()
    for p in pend:
        if (p['fecha'], p['loteria'], p['hora']) == (fecha, args.loteria, args.hora):
            raise SystemExit('Ya hay una jugada pendiente con esa fecha, lotería y hora.')
    estado = cargar_estado()
    stake = float(args.stake if args.stake is not None else estado['stake'])
    pend.append({
        'fecha': fecha,
        'loteria': args.loteria,
        'hora': args.hora,
        'animales': args.animales,
        'stake': stake,
        'creado': date.today().isoformat(),
    })
    guardar_pendientes(pend)
    print(f"Pendiente anotada: {fecha} {args.loteria} {args.hora} · "
          f"{args.animales} · {stake * 5:,.0f} Bs. "
          'Se registra en el ciclo cuando salga el resultado.')


def cmd_estado(_args) -> None:
    estado = cargar_estado()
    df = cargar_jugadas()
    imprimir_estado(calcular_stats(df, estado))
    pend = cargar_pendientes()
    if pend:
        print('\nPendientes de resultado:')
        for p in pend:
            print(f"  · {p['fecha']} {p['loteria']} {p['hora']} · "
                  f"{p['animales']} · {float(p['stake']) * 5:,.0f} Bs")


def cmd_registrar(args) -> None:
    estado = cargar_estado()
    df = cargar_jugadas()
    stats = calcular_stats(df, estado)

    if stats['completo']:
        raise SystemExit('El ciclo ya está completo. Usa "cerrar" antes de registrar más.')
    if stats['piso_alcanzado']:
        raise SystemExit('La caja está en el piso. No se registran más jugadas: toca cerrar y revisar.')

    stake = float(args.stake if args.stake is not None else estado['stake'])
    apostado = stake * int(estado['animales_por_boleta'])
    acierto = args.acierto.lower()
    if acierto not in ('si', 'no'):
        raise SystemExit('--acierto debe ser "si" o "no".')
    pago = stake * float(estado['pago']) if acierto == 'si' else 0.0
    neto = pago - apostado

    juego = len(df) + 1
    caja_final = estado['caja_inicial'] + float(df['ganancia_neta'].sum()) + neto
    fila = {
        'juego': juego,
        'fecha': args.fecha or date.today().isoformat(),
        'loteria': args.loteria,
        'hora': args.hora,
        'animales': args.animales,
        'stake': stake,
        'apostado': apostado,
        'acierto': acierto,
        'animal_real': args.animal_real or '',
        'pago_bruto': pago,
        'ganancia_neta': neto,
        'caja_final': caja_final,
        'nota': args.nota or '',
    }
    df = pd.concat([df, pd.DataFrame([fila])], ignore_index=True)
    guardar_jugadas(df)
    quitar_pendiente(fila['fecha'], fila['loteria'], fila['hora'])
    print(f"Jugada {juego} registrada: {neto:+,.0f} Bs · caja {caja_final:,.0f} Bs.")
    imprimir_estado(calcular_stats(df, estado))


def cmd_cerrar(args) -> None:
    estado = cargar_estado()
    df = cargar_jugadas()
    stats = calcular_stats(df, estado)

    if not stats['completo'] and not args.forzar:
        raise SystemExit(
            f"Faltan {stats['restantes']} jugadas para cerrar el ciclo. "
            'Usa --forzar solo si decides cortar antes.'
        )

    retiro = stats['retiro']
    caja_nueva = stats['caja_tras_retiro']
    fila = {
        'ciclo': stats['ciclo'],
        'fecha_inicio': estado['fecha_inicio'],
        'fecha_fin': date.today().isoformat(),
        'juegos_objetivo': stats['objetivo'],
        'juegos_jugados': stats['jugadas'],
        'caja_inicial': stats['caja_inicial'],
        'caja_final': stats['caja'],
        'invertido': stats['invertido'],
        'pagado': stats['pagado'],
        'neto': stats['neto'],
        'roi_pct': stats['roi'] * 100,
        'retirado': retiro,
        'nota': args.nota or '',
    }
    ciclos = pd.concat([cargar_ciclos(), pd.DataFrame([fila])], ignore_index=True)
    guardar_ciclos(ciclos)

    ARCHIVO_DIR.mkdir(parents=True, exist_ok=True)
    archivo = ARCHIVO_DIR / f"ciclo_{stats['ciclo']:02d}.csv"
    df.to_csv(archivo, index=False)

    guardar_jugadas(pd.DataFrame(columns=COLUMNAS))
    estado['ciclo'] = stats['ciclo'] + 1
    estado['caja_inicial'] = caja_nueva
    estado['fecha_inicio'] = date.today().isoformat()
    guardar_estado(estado)

    print(f"\nCiclo {stats['ciclo']} cerrado.")
    print(f"  Neto: {stats['neto']:+,.0f} Bs · ROI: {stats['roi'] * 100:+.1f} %")
    print(f"  Retirado: {retiro:,.0f} Bs (50 % del neto positivo)")
    print(f"  Caja para el ciclo {estado['ciclo']}: {caja_nueva:,.0f} Bs")
    try:
        ruta = archivo.relative_to(BASE)
    except ValueError:
        ruta = archivo
    print(f"  Historial guardado en {ruta}")


def cmd_historial(_args) -> None:
    ciclos = cargar_ciclos()
    if ciclos.empty:
        print('Todavía no hay ciclos cerrados.')
        return
    print(ciclos.to_string(index=False, float_format=lambda x: f'{x:,.1f}'))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='comando', required=True)

    p_estado = sub.add_parser('estado', help='ver el tablero del ciclo actual')
    p_estado.set_defaults(func=cmd_estado)

    p_conta = sub.add_parser('contabilidad', help='libro completo: jugadas, ganadas, '
                                                 'perdidas, apostado y neto')
    p_conta.add_argument('--por-dia', action='store_true',
                         help='agrupar por fecha en vez de jugada por jugada')
    p_conta.set_defaults(func=cmd_contabilidad)

    p_pend = sub.add_parser('pendiente', help='anotar una boleta comprada sin resultado')
    p_pend.add_argument('--fecha', default=None, help='YYYY-MM-DD (por defecto hoy)')
    p_pend.add_argument('--loteria', required=True)
    p_pend.add_argument('--hora', required=True)
    p_pend.add_argument('--animales', required=True)
    p_pend.add_argument('--stake', type=float, default=None)
    p_pend.set_defaults(func=cmd_pendiente)

    p_reg = sub.add_parser('registrar', help='registrar una jugada completada')
    p_reg.add_argument('--fecha', default=None, help='YYYY-MM-DD (por defecto hoy)')
    p_reg.add_argument('--loteria', required=True)
    p_reg.add_argument('--hora', required=True)
    p_reg.add_argument('--animales', required=True)
    p_reg.add_argument('--acierto', required=True, choices=['si', 'no'])
    p_reg.add_argument('--animal-real', default='')
    p_reg.add_argument('--stake', type=float, default=None,
                       help='Bs por animal (por defecto, el del ciclo)')
    p_reg.add_argument('--nota', default='')
    p_reg.set_defaults(func=cmd_registrar)

    p_cerrar = sub.add_parser('cerrar', help='cerrar el ciclo y calcular el retiro')
    p_cerrar.add_argument('--forzar', action='store_true',
                          help='cerrar aunque no se hayan completado las jugadas')
    p_cerrar.add_argument('--nota', default='')
    p_cerrar.set_defaults(func=cmd_cerrar)

    p_hist = sub.add_parser('historial', help='ver los ciclos cerrados')
    p_hist.set_defaults(func=cmd_historial)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
