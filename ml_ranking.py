"""
Etapa D — Formato largo por candidato (la apuesta).

En lugar de una fila por sorteo, se construye una fila por (sorteo, candidato):
12.442 sorteos x 38 clases ~= 469.000 filas (tras warmup), con y=1 solo para
el número que salió.

Todas las features de un candidato se calculan SOLO con sorteos anteriores:
gap, frecuencias recientes, P(candidato | anterior), preferencia por día/hora,
relación con el número previo y posición en la frecuencia reciente.

Uso:
    python3 ml_ranking.py --loteria la_granjita --splits 3
    python3 ml_ranking.py --loteria la_granjita --modelos binary --no-registro
    python3 ml_ranking.py --loteria la_granjita --modelos binary,lambdarank

El corte es siempre temporal y usa los mismos folds por fecha que ml_eval.py.
"""

import argparse
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ml_eval import (
    KS,
    bootstrap_media_ic,
    cargar_loteria,
    folds_por_fecha,
    ranks_estadisticos,
    registrar_experimento,
    topk_desde_ranks,
)
from utils import (
    ALIAS_ANIMALES,
    ANIMAL_A_NUM_INT,
    ANIMAL_A_NUM_OFICIAL,
    NUM_INT_A_ANIMAL,
    load_and_prepare_data,
)

FEATURES = [
    'gap',
    'freq_10',
    'freq_50',
    'freq_100',
    'freq_total',
    'freq_wd',
    'freq_hora',
    'prob_trans_all',
    'prob_trans_same_day',
    'es_prev',
    'dif_ciclica_prev',
    'rank_freq_10',
    'rank_freq_50',
]

VENTANAS = (10, 50, 100)


# ---------------------------------------------------------------------------
# Construcción del dataset largo
# ---------------------------------------------------------------------------

def _rank_ascendente(valores):
    """Rank 0 = mayor valor; empates comparten el número de valores estrictamente mayores."""
    valores = np.asarray(valores, dtype=float)
    return (valores[None, :] > valores[:, None]).sum(axis=1).astype(float)


def diagnostico_repeticion(datos, lags=(1, 2, 3, 4)):
    """Ratio de repetición a lag k frente a un sorteo iid (1.0 = iid).

    Un valor < 1 indica anti-repetición: el histórico evita que se repita un número
    reciente. Es la regularidad que explota el formato largo vía `gap`.
    """
    columnas = ['Timestamp'] if 'Timestamp' in datos.columns else ['Fecha']
    nums = datos.dropna(subset=['Num_Int']).sort_values(columnas)['Num_Int'].astype(int).to_numpy()
    k = len(np.unique(nums))
    return {lag: float((nums[lag:] == nums[:-lag]).mean() * k) for lag in lags if lag < len(nums)}


def construir_dataset_largo(datos, warmup=100, ventanas=VENTANAS):
    """Expande cada sorteo a una fila por candidato, con features causales.

    Devuelve un dict con X, y, draw_idx (posición original del sorteo), cand,
    nombres de features y el DataFrame ordenado usado.
    """
    columnas = ['Timestamp'] if 'Timestamp' in datos.columns else ['Fecha']
    ordenado = datos.dropna(subset=['Num_Int']).sort_values(columnas).reset_index(drop=True)
    nums = ordenado['Num_Int'].astype(int).to_numpy()
    fechas = pd.to_datetime(ordenado['Fecha']).to_numpy()
    horas = ordenado['Hora'].astype(str).to_numpy() if 'Hora' in ordenado.columns else None
    dias_semana = pd.to_datetime(ordenado['Fecha']).dt.weekday.to_numpy()

    n = len(nums)
    clases = np.array(sorted(pd.unique(nums)), dtype=int)
    n_clases = len(clases)
    col_de = {int(v): j for j, v in enumerate(clases)}

    n_filas = n * n_clases
    X = np.zeros((n_filas, len(FEATURES)), dtype=np.float32)
    y = np.zeros(n_filas, dtype=np.int8)
    draw_idx = np.repeat(np.arange(n, dtype=np.int32), n_clases)
    cand = np.tile(clases.astype(np.int32), n)

    # Estado causal (todo lo visto antes del sorteo i)
    last_seen = np.full(n_clases, -1, dtype=np.int32)
    historial = deque(maxlen=max(ventanas))
    freq_total = np.zeros(n_clases, dtype=np.float64)
    freq_dia = np.zeros((7, n_clases), dtype=np.float64)
    total_dia = np.zeros(7, dtype=np.float64)
    freq_hora = {}
    total_hora = {}
    trans_todas = {}
    trans_todas_total = {}
    trans_mismo_dia = {}
    trans_mismo_dia_total = {}

    for i in range(n):
        real = int(nums[i])
        prev = int(nums[i - 1]) if i > 0 else None
        mismo_dia = i > 0 and fechas[i] == fechas[i - 1]
        wd = int(dias_semana[i])
        hora = horas[i] if horas is not None else ''

        # --- Features por candidato (mirando solo el pasado) ---
        gap = np.where(last_seen >= 0, i - last_seen, i + 1).astype(np.float64)
        hist_idx = np.fromiter((col_de[int(v)] for v in historial), dtype=np.int32,
                               count=len(historial))
        freq_win = {}
        for w in ventanas:
            recorte = hist_idx[-w:] if len(hist_idx) >= w else hist_idx
            conteo = np.bincount(recorte, minlength=n_clases)
            freq_win[w] = conteo / max(len(recorte), 1)

        f_total = freq_total / max(i, 1)
        f_dia = freq_dia[wd] / max(total_dia[wd], 1.0)
        f_hora = (freq_hora.get(hora, np.zeros(n_clases)) /
                  max(total_hora.get(hora, 0), 1.0))

        if prev is not None:
            prev_col = col_de.get(prev)
            if prev_col is not None:
                c_todas = trans_todas.get(prev_col)
                t_todas = trans_todas_total.get(prev_col, 0)
                p_todas = ((c_todas + 0.5) / (t_todas + 0.5 * n_clases)
                           if c_todas is not None else f_total)
                c_dia = trans_mismo_dia.get(prev_col)
                t_dia = trans_mismo_dia_total.get(prev_col, 0)
                p_dia = ((c_dia + 0.5) / (t_dia + 0.5 * n_clases)
                         if c_dia is not None and mismo_dia else f_total)
            else:
                p_todas = p_dia = f_total
            es_prev = (clases == prev).astype(np.float64)
            dif_ciclica = ((clases - prev) % n_clases).astype(np.float64)
        else:
            p_todas = p_dia = f_total
            es_prev = np.zeros(n_clases, dtype=np.float64)
            dif_ciclica = np.zeros(n_clases, dtype=np.float64)

        rank10 = _rank_ascendente(freq_win[10])
        rank50 = _rank_ascendente(freq_win[50])

        offset = i * n_clases
        bloque = X[offset:offset + n_clases]
        bloque[:, 0] = gap
        bloque[:, 1] = freq_win[10]
        bloque[:, 2] = freq_win[50]
        bloque[:, 3] = freq_win[100]
        bloque[:, 4] = f_total
        bloque[:, 5] = f_dia
        bloque[:, 6] = f_hora
        bloque[:, 7] = p_todas
        bloque[:, 8] = p_dia
        bloque[:, 9] = es_prev
        bloque[:, 10] = dif_ciclica
        bloque[:, 11] = rank10
        bloque[:, 12] = rank50
        y[offset + col_de[real]] = 1

        # --- Actualizar estado con el resultado real ---
        col_real = col_de[real]
        last_seen[col_real] = i
        historial.append(real)
        freq_total[col_real] += 1
        freq_dia[wd, col_real] += 1
        total_dia[wd] += 1
        if hora:
            freq_hora.setdefault(hora, np.zeros(n_clases))[col_real] += 1
            total_hora[hora] = total_hora.get(hora, 0) + 1

        if prev is not None:
            prev_col = col_de.get(prev)
            if prev_col is not None:
                if prev_col not in trans_todas:
                    trans_todas[prev_col] = np.zeros(n_clases)
                    trans_todas_total[prev_col] = 0
                trans_todas[prev_col][col_real] += 1
                trans_todas_total[prev_col] += 1
                if mismo_dia:
                    if prev_col not in trans_mismo_dia:
                        trans_mismo_dia[prev_col] = np.zeros(n_clases)
                        trans_mismo_dia_total[prev_col] = 0
                    trans_mismo_dia[prev_col][col_real] += 1
                    trans_mismo_dia_total[prev_col] += 1

    keep = draw_idx >= warmup
    return {
        'X': X[keep],
        'y': y[keep],
        'draw_idx': draw_idx[keep],
        'cand': cand[keep],
        'features': list(FEATURES),
        'datos': ordenado,
        'clases': clases,
        'n_clases': n_clases,
    }


# ---------------------------------------------------------------------------
# Predicción del próximo sorteo
# ---------------------------------------------------------------------------

def _normalizar_hora(valor):
    """Acepta '10', '10:00' o '10:00:00' y devuelve 'HH:MM:SS'."""
    partes = str(valor).strip().split(':')
    if not 1 <= len(partes) <= 3:
        raise ValueError(f"Hora inválida: {valor}")
    enteros = [int(p) for p in partes] + [0] * (3 - len(partes))
    h, m, s = enteros
    return f"{h:02d}:{m:02d}:{s:02d}"


def _horas_observadas(datos):
    horas = []
    for valor in datos['Hora'].dropna().astype(str):
        try:
            horas.append(_normalizar_hora(valor))
        except (TypeError, ValueError):
            continue
    return sorted(set(horas))


def _siguiente_slot(datos, hora=None):
    """Timestamp y hora del próximo sorteo (o del indicado, si es posterior)."""
    ts = pd.to_datetime(datos['Timestamp']).max()
    horas = _horas_observadas(datos)
    if not horas:
        raise SystemExit("El histórico no tiene horas; no se puede inferir el próximo sorteo")
    if hora is not None:
        h = _normalizar_hora(hora)
        objetivo = pd.Timestamp(f"{ts.date()} {h}")
        if objetivo <= ts:
            objetivo += pd.Timedelta(days=1)
        return objetivo, h
    actual = ts.strftime('%H:%M:%S')
    siguientes = [h for h in horas if h > actual]
    if siguientes:
        return pd.Timestamp(f"{ts.date()} {siguientes[0]}"), siguientes[0]
    manana = ts + pd.Timedelta(days=1)
    return pd.Timestamp(f"{manana.date()} {horas[0]}"), horas[0]


def _resolver_animal(valor):
    """Animal ('CEBRA', 'zebra') o número (23) -> Num_Int."""
    txt = str(valor).strip().upper()
    txt = ALIAS_ANIMALES.get(txt, txt)
    if txt in ANIMAL_A_NUM_INT:
        return int(ANIMAL_A_NUM_INT[txt])
    try:
        num = int(txt)
    except ValueError as exc:
        raise SystemExit(f"Animal o número desconocido: {valor}") from exc
    if num not in NUM_INT_A_ANIMAL:
        raise SystemExit(f"Número fuera de rango: {valor}")
    return num


def _fila_ficticia(datos, ts, hora, num):
    """Copia de `datos` + un sorteo ficticio al final (solo para calcular features).

    El resultado ficticio solo se usa para actualizar el estado DESPUÉS de la fila,
    así que no contamina las features del propio sorteo.
    """
    fila = {c: np.nan for c in datos.columns}
    fila.update({
        'Fecha': ts.strftime('%Y-%m-%d'),
        'Hora': hora,
        'Timestamp': ts,
        'Animal': NUM_INT_A_ANIMAL.get(int(num), 'DELFIN'),
        'Numero': int(num),
        'Num_Int': int(num),
    })
    combinado = pd.concat([datos, pd.DataFrame([fila])], ignore_index=True)
    combinado['Timestamp'] = pd.to_datetime(combinado['Timestamp'])
    return combinado


def predecir_siguiente(datos, modelo, hora=None, prev=None, top=5):
    """Top-k del próximo sorteo.

    - `hora`: hora objetivo ('10:00'); si se omite, se infiere el siguiente turno.
    - `prev`: animal o número para simular que el sorteo anterior salió eso.
    """
    datos = datos.sort_values('Timestamp').reset_index(drop=True).copy()
    if prev is not None:
        num_prev = _resolver_animal(prev)
        datos.loc[datos.index[-1], 'Num_Int'] = num_prev
        datos.loc[datos.index[-1], 'Animal'] = NUM_INT_A_ANIMAL.get(
            num_prev, datos.loc[datos.index[-1], 'Animal']
        )
    ts, h = _siguiente_slot(datos, hora)
    ds = construir_dataset_largo(_fila_ficticia(datos, ts, h, 0), warmup=100)

    total = len(ds['datos'])
    ficticias = ds['draw_idx'] == (total - 1)
    reales = ds['draw_idx'] < (total - 1)
    if not ficticias.any():
        raise SystemExit("No se pudo construir el sorteo ficticio (¿histórico demasiado corto?)")

    modelo.fit(ds['X'][reales], ds['y'][reales])
    proba = modelo.predict_proba(ds['X'][ficticias])[:, 1]
    cand = ds['cand'][ficticias].astype(int)
    tabla = pd.DataFrame({
        'numero': cand,
        'animal': [NUM_INT_A_ANIMAL.get(int(c), '?') for c in cand],
        'score': proba,
    }).sort_values('score', ascending=False).head(top).reset_index(drop=True)
    tabla.index = tabla.index + 1
    tabla['num_oficial'] = tabla['animal'].map(ANIMAL_A_NUM_OFICIAL)

    num_prev = int(datos['Num_Int'].iloc[-1])
    contexto = {
        'fecha': ts,
        'hora': h,
        'prev': num_prev,
        'prev_animal': NUM_INT_A_ANIMAL.get(num_prev, '?'),
    }
    return tabla, contexto


def predecir_resto_dia(datos, modelo, hora=None, prev=None, top=5):
    """Escenario para cada sorteo que queda del día.

    El primero usa el resultado real anterior. Los siguientes asumen que en el
    sorteo previo salió el Top-1 del escenario anterior: son escenarios, no certezas.
    """
    datos = datos.sort_values('Timestamp').reset_index(drop=True).copy()
    if prev is not None:
        num_prev = _resolver_animal(prev)
        datos.loc[datos.index[-1], 'Num_Int'] = num_prev
        datos.loc[datos.index[-1], 'Animal'] = NUM_INT_A_ANIMAL.get(
            num_prev, datos.loc[datos.index[-1], 'Animal']
        )

    ts0, h0 = _siguiente_slot(datos, hora)
    horas = [h for h in _horas_observadas(datos) if h >= h0] or [h0]

    ds_real = construir_dataset_largo(datos, warmup=100)
    modelo.fit(ds_real['X'], ds_real['y'])

    filas = []  # (timestamp, hora, resultado_asumido)
    salida = []
    for j, h in enumerate(horas, 1):
        ts = pd.Timestamp(f"{ts0.date()} {h}")
        datos_j = datos.copy()
        for ts_f, h_f, num_f in filas:
            datos_j = _fila_ficticia(datos_j, ts_f, h_f, num_f)
        ds_j = construir_dataset_largo(_fila_ficticia(datos_j, ts, h, 0), warmup=100)

        total = len(ds_j['datos'])
        ficticias = ds_j['draw_idx'] == (total - 1)
        proba = modelo.predict_proba(ds_j['X'][ficticias])[:, 1]
        cand = ds_j['cand'][ficticias].astype(int)
        tabla = pd.DataFrame({
            'numero': cand,
            'animal': [NUM_INT_A_ANIMAL.get(int(c), '?') for c in cand],
            'score': proba,
        }).sort_values('score', ascending=False).head(top).reset_index(drop=True)
        tabla.index = tabla.index + 1
        tabla['num_oficial'] = tabla['animal'].map(ANIMAL_A_NUM_OFICIAL)

        if j == 1:
            num_prev = int(datos['Num_Int'].iloc[-1])
        else:
            num_prev = int(filas[-1][2])
        salida.append({
            'fecha': ts,
            'hora': h,
            'tabla': tabla,
            'exacto': j == 1,
            'prev': num_prev,
            'prev_animal': NUM_INT_A_ANIMAL.get(num_prev, '?'),
        })
        filas.append((ts, h, int(tabla.loc[1, 'numero'])))
    return salida


# ---------------------------------------------------------------------------
# Modelos y evaluación
# ---------------------------------------------------------------------------

def _modelo_binario():
    import lightgbm as lgb
    return lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1,
    )


def _modelo_rank():
    import lightgbm as lgb
    return lgb.LGBMRanker(
        objective='lambdarank', n_estimators=300, learning_rate=0.05,
        num_leaves=31, max_depth=6, subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbose=-1, label_gain=[0, 1],
    )


def _metricas_largo(draw_idx, scores, y, ks=KS):
    """Top-k y logloss (softmax por sorteo) a partir del score de cada candidato."""
    df = pd.DataFrame({
        'draw': np.asarray(draw_idx),
        'score': np.asarray(scores, dtype=float),
        'y': np.asarray(y, dtype=int),
    })
    df['rank'] = df.groupby('draw')['score'].rank(method='average', ascending=False)
    verdad = df[df['y'] == 1]
    ranks = verdad['rank'].to_numpy() - 1

    desplazado = df['score'] - df.groupby('draw')['score'].transform('max')
    df['exp'] = np.exp(desplazado)
    df['p'] = df['exp'] / df.groupby('draw')['exp'].transform('sum')
    p_true = df.loc[df['y'] == 1, 'p'].to_numpy()

    out = {f'top{k}': float((ranks < k).mean()) for k in ks}
    out['logloss'] = float(-np.mean(np.log(np.clip(p_true, 1e-12, 1.0))))
    out['n'] = int(len(ranks))
    return out


def _entrenar_fold(modelo_slug, X, y, draw_idx, train_mask, test_mask):
    filas_train = train_mask[draw_idx]
    filas_test = test_mask[draw_idx]
    X_train, y_train = X[filas_train], y[filas_train]
    X_test = X[filas_test]

    if modelo_slug == 'binary':
        modelo = _modelo_binario()
        modelo.fit(X_train, y_train)
        # log(p) es monótono (no altera el ranking) y permite que el softmax
        # por sorteo usado en el logloss sea equivalente a normalizar p.
        proba = modelo.predict_proba(X_test)[:, 1]
        scores = np.log(np.clip(proba, 1e-12, 1.0))
    elif modelo_slug == 'lambdarank':
        modelo = _modelo_rank()
        _, grupos = np.unique(draw_idx[filas_train], return_counts=True)
        modelo.fit(X_train, y_train, group=grupos)
        scores = modelo.predict(X_test)
    else:
        raise ValueError(f"Modelo de ranking desconocido: {modelo_slug}")

    return scores, draw_idx[filas_test], y[filas_test]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _imprimir_tabla(tabla):
    print(f"  {'#':>2}  {'Animal':<12} {'Núm':>4} {'Score':>8}")
    for i, fila in tabla.iterrows():
        print(f"  {i:>2}  {fila['animal']:<12} {int(fila['num_oficial']):02d} {fila['score']*100:>7.2f}%")


def _cli_prediccion(args, datos):
    modelo = _modelo_binario()
    if args.resto_dia:
        salida = predecir_resto_dia(
            datos, modelo, hora=args.hora, prev=args.prev, top=args.top
        )
        primera = salida[0]
        print(f"\nPróximo sorteo: {primera['fecha']:%Y-%m-%d %H:%M} · "
              f"anterior: {primera['prev_animal']} "
              f"({ANIMAL_A_NUM_OFICIAL.get(primera['prev_animal'], primera['prev'])})")
        print("Solo el primero usa el resultado real anterior. Los demás son escenarios "
              "que asumen que salió el Top-1 del sorteo previo.\n")
        for fila in salida:
            etiqueta = ("exacto" if fila['exacto']
                        else f"escenario (prev: {fila['prev_animal']})")
            print(f"Sorteo {fila['hora']} · {etiqueta}")
            _imprimir_tabla(fila['tabla'])
            print()
        return 0

    tabla, ctx = predecir_siguiente(
        datos, modelo, hora=args.hora, prev=args.prev, top=args.top
    )
    print(f"\nÚltimo resultado: {ctx['prev_animal']} "
          f"({ANIMAL_A_NUM_OFICIAL.get(ctx['prev_animal'], ctx['prev'])})")
    print(f"Próximo sorteo: {ctx['fecha']:%Y-%m-%d %H:%M}")
    if args.prev is not None:
        print(f"(simulando que el sorteo anterior salió {ctx['prev_animal']})")
    print()
    _imprimir_tabla(tabla)
    print(f"\nTop-{args.top} · suma de probabilidades: {tabla['score'].sum()*100:.1f}%")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description='Etapa D: formato largo por candidato')
    parser.add_argument('--loteria', default='la_granjita')
    parser.add_argument('--splits', type=int, default=3)
    parser.add_argument('--modelos', default='binary,lambdarank',
                        help='binary,lambdarank')
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--no-registro', action='store_true')
    parser.add_argument('--solo-dataset', action='store_true',
                        help='construir el dataset y salir (para inspección)')
    parser.add_argument('--siguiente', action='store_true',
                        help='predecir el Top-k del próximo sorteo')
    parser.add_argument('--resto-dia', action='store_true',
                        help='escenario para los sorteos que quedan del día')
    parser.add_argument('--hora', default=None,
                        help="hora objetivo, p. ej. '10:00' (implica --siguiente)")
    parser.add_argument('--prev', default=None,
                        help='animal o número para simular el sorteo anterior')
    parser.add_argument('--top', type=int, default=5,
                        help='cuántos animales mostrar (default 5)')
    args = parser.parse_args(argv)

    modelos = [m.strip() for m in args.modelos.split(',') if m.strip()]

    config, analizador = cargar_loteria(args.loteria)
    print(f"Cargando {args.loteria}…")
    datos = load_and_prepare_data(config['excel_file'], analizador)
    datos = datos.sort_values('Timestamp').reset_index(drop=True) \
        if 'Timestamp' in datos.columns else datos.sort_values('Fecha').reset_index(drop=True)

    if args.siguiente or args.resto_dia or args.hora or args.prev:
        return _cli_prediccion(args, datos)

    repeticion = diagnostico_repeticion(datos)
    print("Anti-repetición vs iid (1.0 = iid; <1 = evita repetir): "
          + ", ".join(f"lag{k}={v:.2f}" for k, v in repeticion.items()))

    t0 = time.time()
    ds = construir_dataset_largo(datos, warmup=args.warmup)
    print(f"Dataset largo: {len(ds['X']):,} filas x {len(ds['features'])} features "
          f"({ds['n_clases']} candidatos, {time.time() - t0:.1f}s)")
    if args.solo_dataset:
        return 0

    folds = folds_por_fecha(datos['Fecha'], n_splits=args.splits)
    ranks_mk, ranks_fr = ranks_estadisticos(datos, n_clases=ds['n_clases'])

    acumulado = {nombre: {'ranks': [], 'fechas': [], 'logloss': []}
                 for nombre in ('Markov (1er orden)', 'Frecuencia acumulada')}
    for slug in modelos:
        acumulado[f'Ranking LightGBM ({slug})'] = {'ranks': [], 'fechas': [], 'logloss': []}

    for j, (train_mask, test_mask) in enumerate(folds, 1):
        idx_test = np.where(test_mask)[0]
        idx_test = idx_test[idx_test >= args.warmup]
        fechas_test = pd.to_datetime(datos['Fecha']).iloc[idx_test].to_numpy()

        # Referencias causales
        acumulado['Markov (1er orden)']['ranks'].append(ranks_mk[idx_test])
        acumulado['Frecuencia acumulada']['ranks'].append(ranks_fr[idx_test])
        acumulado['Markov (1er orden)']['fechas'].append(fechas_test)
        acumulado['Frecuencia acumulada']['fechas'].append(fechas_test)
        acumulado['Markov (1er orden)']['logloss'].append(np.array([]))
        acumulado['Frecuencia acumulada']['logloss'].append(np.array([]))

        for slug in modelos:
            inicio = time.time()
            scores, draw_rows, y_rows = _entrenar_fold(
                slug, ds['X'], ds['y'], ds['draw_idx'], train_mask, test_mask
            )
            m = _metricas_largo(draw_rows, scores, y_rows)
            nombre = f'Ranking LightGBM ({slug})'
            acumulado[nombre]['ranks'].append(
                _ranks_verdad(draw_rows, scores, y_rows)
            )
            acumulado[nombre]['fechas'].append(
                pd.to_datetime(datos['Fecha']).iloc[np.unique(draw_rows)].to_numpy()
            )
            acumulado[nombre]['logloss'].append(np.array([m['logloss']]))
            print(f"  fold {j} · {slug}: top25={m['top25']:.2%} "
                  f"logloss={m['logloss']:.4f} ({time.time() - inicio:.1f}s)")

    resultados = {}
    resultados['Baseline (azar)'] = {
        f'top{k}': min(k, ds['n_clases']) / ds['n_clases'] for k in KS
    }
    for nombre, datos_acum in acumulado.items():
        ranks = np.concatenate(datos_acum['ranks'])
        fechas = np.concatenate([f for f in datos_acum['fechas'] if len(f)])
        res = topk_desde_ranks(ranks)
        logloss = [x for x in datos_acum['logloss'] if len(x)]
        res['logloss'] = float(np.mean(np.concatenate(logloss))) if logloss else float('nan')
        res['n'] = int(len(ranks))
        if args.bootstrap > 0:
            res['ic25'] = bootstrap_media_ic(
                fechas, (ranks < 25).astype(float), args.bootstrap
            )
        resultados[nombre] = res

    print("\n" + "=" * 100)
    print(f"  {'Modelo':<32} {'Top-5':>8} {'Top-10':>8} {'Top-25':>8} "
          f"{'IC95 Top-25':>17} {'LogLoss':>9}")
    print("  " + "-" * 96)
    for nombre, m in resultados.items():
        ic = m.get('ic25')
        ic_txt = f"[{ic[0]*100:5.2f}–{ic[1]*100:5.2f}]" if ic and ic[0] is not None else "—"
        print(f"  {nombre:<32} {m['top5']*100:>7.2f}% {m['top10']*100:>7.2f}% "
              f"{m['top25']*100:>7.2f}% {ic_txt:>17} {m.get('logloss', float('nan')):>9.4f}")
    print("=" * 100)
    print(f"  Azar Top-25: {resultados['Baseline (azar)']['top25']*100:.2f}%. "
          "Regla: < 1,8 pts es ruido.\n")

    if not args.no_registro:
        ruta = registrar_experimento(
            resultados,
            SimpleNamespace(loteria=args.loteria, splits=args.splits, excluir=''),
            features=ds['features'],
            n_clases=ds['n_clases'],
        )
        print(f"  Registrado en {ruta}\n")
    return 0


def _ranks_verdad(draw_idx, scores, y):
    """Rank 0-based del candidato real en cada sorteo."""
    df = pd.DataFrame({
        'draw': np.asarray(draw_idx),
        'score': np.asarray(scores, dtype=float),
        'y': np.asarray(y, dtype=int),
    })
    df['rank'] = df.groupby('draw')['score'].rank(method='average', ascending=False)
    return (df.loc[df['y'] == 1, 'rank'].to_numpy() - 1).astype(float)


if __name__ == '__main__':
    raise SystemExit(main())
