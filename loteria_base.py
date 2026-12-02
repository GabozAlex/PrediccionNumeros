import pandas as pd
import os
import numpy as np
import json
from datetime import datetime, date, timedelta


from utils import setup_logging, mostrar_menu, ANIMALES_38, GRUPOS_ANIMALES, HORA_MAP_12_TO_24, ANIMAL_A_NUM_INT, NUM_INT_A_ANIMAL

class Loteria:
    """Base class for lottery analysis and prediction (38 animals, 0-37 range)."""

    def __init__(self, config):
        self.config = config
        self.logger = setup_logging(config.get('logger_name', 'loteria'))
        self.animales_carac = {a: 0 for a in config['animales']}
        self.animal_a_grupo = {}
        for grupo, animales in config['grupos_animales'].items():
            for a in animales:
                self.animal_a_grupo[a] = grupo
        self.le_global = None
        self.animal_a_num_int = ANIMAL_A_NUM_INT
        self.num_int_a_animal = NUM_INT_A_ANIMAL
        self._cache_markov = {}
        self._matriz_hora_cache = None
        self._matriz_hora_cache_key = None
        try:
            from loteria_ml import MLModelHandler
            self.ml_handler = MLModelHandler(config, self.logger)
        except Exception:
            self.ml_handler = None

    def _transiciones_markov(self, df):
        from collections import defaultdict
        trans_count = defaultdict(lambda: defaultdict(int))
        trans_total = defaultdict(int)
        for i in range(1, len(df)):
            if df.iloc[i-1]['Fecha'] == df.iloc[i]['Fecha']:
                prev = df.iloc[i-1]['Num_Int']
                cur = df.iloc[i]['Num_Int']
                trans_count[prev][cur] += 1
                trans_total[prev] += 1
        trans_prob = {}
        for prev, followers in trans_count.items():
            for cur, cnt in followers.items():
                trans_prob[(prev, cur)] = cnt / trans_total[prev] * 100
        return trans_prob, trans_total

    def _frecuencias_hora(self, df, col_hora='Hora'):
        freq = df.groupby(col_hora)['Num_Int'].value_counts(normalize=True).mul(100)
        result = {}
        for (hora, num), prob in freq.items():
            result.setdefault(hora, {})[num] = prob
        return result

    def _mh_ranking(self, markov_scores, hourly_scores, numeros_validos):
        max_m = max(markov_scores.values()) if markov_scores else 1
        combined = {}
        for n in numeros_validos:
            mp = markov_scores.get(n, 0) / max_m * 100
            hp = hourly_scores.get(n, 0)
            combined[n] = mp + hp
        top20 = sorted(combined, key=combined.get, reverse=True)[:25]
        rankings = {}
        for i, n in enumerate(top20, 1):
            rankings[n] = (i, combined[n])
        return rankings, combined

    def _resolver_animal(self, entrada):
        if isinstance(entrada, str):
            entrada = entrada.strip()
        # Try numeric
        try:
            n = int(entrada)
            if 0 <= n <= self.config['max_numero']:
                animal = self.num_int_a_animal.get(n)
                if animal:
                    return animal
        except (ValueError, TypeError):
            pass
        # Try animal name
        animal = str(entrada).upper().strip()
        if animal in self.animales_carac:
            return animal
        raise ValueError(
            f"'{entrada}' no es numero valido (0-{self.config['max_numero']}) ni nombre de animal"
        )

    def verificar_diccionario_animales(self):
        self.logger.info("\nVERIFICANDO LISTA DE ANIMALES...")
        total_animales = len(self.animales_carac)
        self.logger.info(f"  Total de animales: {total_animales}")
        if total_animales != len(self.config['animales']):
            self.logger.error(f"Se esperaban {len(self.config['animales'])} animales, pero hay {total_animales}")
            return False
        self.logger.info(f"Lista correcta - {total_animales} animales")
        self.logger.info("Lista completa de animales:")
        for i, animal in enumerate(sorted(self.animales_carac.keys()), 1):
            self.logger.info(f"   {i:2d}. {animal}")
        return True

    def validar_animal(self, animal):
        return self._resolver_animal(animal)

    def validar_numero(self, numero):
        if not (0 <= numero <= self.config['max_numero']):
            raise ValueError(f"Numero {numero} fuera de rango. Debe ser entre 0-{self.config['max_numero']}")
        return numero

    def calcular_diferencia_ciclica(self, actual, previo, max_val=None):
        if max_val is None:
            max_val = self.config['max_numero'] + 1
        if pd.isna(actual) or pd.isna(previo):
            return np.nan
        actual = int(actual)
        previo = int(previo)
        diferencia_base = abs(actual - previo)
        diferencia_opuesta = max_val - diferencia_base
        return min(diferencia_base, diferencia_opuesta)

    def agregar_caracteristicas_avanzadas(self, datos):
        df = datos.copy()
        if 'Timestamp' in df.columns:
            df['Dia_Semana'] = df['Timestamp'].dt.dayofweek
            df['Mes'] = df['Timestamp'].dt.month
            df['Hora_Num'] = df['Timestamp'].dt.hour
            df['Es_Fin_Semana'] = df['Dia_Semana'].isin([5, 6]).astype(int)
        df['Posicion_Previo'] = df['Numero'].shift(1)
        df['Animal_Previo'] = df['Animal'].shift(1)
        df['Diferencia_Ciclica'] = df.apply(
            lambda row: self.calcular_diferencia_ciclica(row['Numero'], row['Posicion_Previo']),
            axis=1
        )
        df['Frecuencia_Animal_10'] = df.groupby('Animal')['Animal'].transform(
            lambda x: x.shift(1).rolling(10, min_periods=1).count()
        )
        df['Repite_Animal'] = (df['Animal'] == df['Animal_Previo']).astype(int)
        df['Mismo_Animal_3_Sorteos'] = (df['Animal'] == df['Animal'].shift(1)) & (df['Animal'] == df['Animal'].shift(2))
        df['Mismo_Animal_3_Sorteos'] = df['Mismo_Animal_3_Sorteos'].astype(int)
        df['Media_Movil_5'] = df['Numero'].shift(1).rolling(5, min_periods=1).mean()
        df['Std_Movil_5'] = df['Numero'].shift(1).rolling(5, min_periods=1).std()
        df['Hora_Sorteo'] = df['Hora'].astype(str).str.strip().str.zfill(8)
        # Features basadas en Num_Int
        df['Num_Int_Prev'] = df['Num_Int'].shift(1)
        df['Dif_Ciclica_N'] = df.apply(
            lambda row: self.calcular_diferencia_ciclica(row['Num_Int'], row['Num_Int_Prev'], max_val=38),
            axis=1
        )
        df['Media_5_N'] = df['Num_Int'].shift(1).rolling(5, min_periods=1).mean()
        df['Std_5_N'] = df['Num_Int'].shift(1).rolling(5, min_periods=1).std()
        df['Repite_Num'] = (df['Num_Int'] == df['Num_Int_Prev']).astype(int)
        df['Mismo_Num_3'] = ((df['Num_Int'] == df['Num_Int'].shift(1)) & (df['Num_Int'] == df['Num_Int'].shift(2))).astype(int)

        def grupo_ruleta(numero):
            if numero <= 9:
                return 0
            elif numero <= 19:
                return 1
            elif numero <= 29:
                return 2
            else:
                return 3

        df['Grupo_Ruleta'] = df['Numero'].apply(grupo_ruleta)
        df['Grupo_Ruleta_Previo'] = df['Grupo_Ruleta'].shift(1)

        # --- Color y Paridad de la ruleta ---
        def color_numero(num):
            if num == 0 or num == 37:
                return 0  # Verde
            rojos = {1,3,5,7,9,12,14,16,18,19,21,23,25,27,30,32,34,36}
            return 1 if num in rojos else 2  # 1=Rojo, 2=Negro

        def paridad_numero(num):
            if num == 0 or num == 37:
                return 0  # Especial
            return 1 if num % 2 == 0 else 2  # 1=Par, 2=Impar

        df['Color_Numero'] = df['Numero'].apply(color_numero)
        df['Color_Previo'] = df['Color_Numero'].shift(1)
        df['Paridad_Numero'] = df['Numero'].apply(paridad_numero)
        df['Paridad_Previo'] = df['Paridad_Numero'].shift(1)

        # --- Nuevas features: lags, diferencias, paridad, rango, cíclicas ---
        df['Lag_2_Num'] = df['Num_Int'].shift(2)
        df['Lag_12_Num'] = df['Num_Int'].shift(12)
        df['Lag_24_Num'] = df['Num_Int'].shift(24)
        df['Dif_Num_2'] = df['Num_Int_Prev'] - df['Lag_2_Num']
        df['Hora_Sin'] = np.sin(2 * np.pi * df['Hora_Num'] / 24)
        df['Hora_Cos'] = np.cos(2 * np.pi * df['Hora_Num'] / 24)
        df['Dia_Sin'] = np.sin(2 * np.pi * df['Dia_Semana'] / 7)
        df['Dia_Cos'] = np.cos(2 * np.pi * df['Dia_Semana'] / 7)
        df['Mes_Sin'] = np.sin(2 * np.pi * df['Mes'] / 12)
        df['Mes_Cos'] = np.cos(2 * np.pi * df['Mes'] / 12)

        from collections import defaultdict, deque
        # Expanding window features (no future leakage)
        hour_animal_cnt = defaultdict(lambda: defaultdict(int))
        hour_total_cnt = defaultdict(int)
        dia_animal_cnt = defaultdict(lambda: defaultdict(int))
        dia_total_cnt = defaultdict(int)
        trans_cnt = defaultdict(lambda: defaultdict(int))
        trans_total_cnt = defaultdict(int)
        last_pos = {}
        # Contadores basados en Num_Int
        hour_num_cnt = defaultdict(lambda: defaultdict(int))
        hour_num_total = defaultdict(int)
        last_num_pos = {}
        # Co-ocurrencia en el mismo dia
        cooc_cnt = defaultdict(lambda: defaultdict(int))
        cooc_total = defaultdict(int)
        # Lift por dia de semana
        dia_num_cnt = defaultdict(lambda: defaultdict(int))
        dia_num_total = defaultdict(int)
        global_num_cnt = defaultdict(int)
        global_total = 0
        prob_hora_vals = []
        prob_dia_vals = []
        prob_trans_vals = []
        freq10_vals = []
        distancia_vals = []
        prob_hora_num_vals = []
        gap_num_vals = []
        racha_num_vals = []
        prob_cooc_vals = []
        lift_dia_vals = []
        freq_dia_num_vals = []
        recent_window = deque(maxlen=10)
        recent_num_window = deque(maxlen=10)
        # Track last fecha for co-occurrence
        last_fecha = None
        last_num_int = None
        for idx in range(len(df)):
            cur_animal = df.iloc[idx]['Animal']
            cur_num = df.iloc[idx]['Num_Int']
            cur_hour = df.iloc[idx]['Solo_hora']
            cur_dia = df.iloc[idx]['Dia_Semana']
            cur_fecha = df.iloc[idx]['Fecha'] if 'Fecha' in df.columns else None
            # Calculate probabilities using PREVIOUS data only (no look-ahead)
            prob_hora_vals.append(
                (hour_animal_cnt[cur_hour][cur_animal] / hour_total_cnt[cur_hour] * 100)
                if hour_total_cnt[cur_hour] > 0 else 0.0
            )
            hour_animal_cnt[cur_hour][cur_animal] += 1
            hour_total_cnt[cur_hour] += 1

            prob_dia_vals.append(
                (dia_animal_cnt[cur_dia][cur_animal] / dia_total_cnt[cur_dia] * 100)
                if dia_total_cnt[cur_dia] > 0 else 0.0
            )
            dia_animal_cnt[cur_dia][cur_animal] += 1
            dia_total_cnt[cur_dia] += 1

            if idx > 0:
                prev = df.iloc[idx-1]['Animal']
                if df.iloc[idx-1]['Fecha'] == df.iloc[idx]['Fecha']:
                    trans_cnt[prev][cur_animal] += 1
                    trans_total_cnt[prev] += 1
                prob_trans_vals.append(
                    (trans_cnt[prev][cur_animal] / trans_total_cnt[prev] * 100)
                    if trans_total_cnt[prev] > 0 else 0.0
                )
            else:
                prob_trans_vals.append(0.0)

            # (Markov×Hora / Markov×Dia removed — keep only global transition probs)

            # Frequency of this animal in last 10 draws (before current)
            freq10_vals.append(recent_window.count(cur_animal))
            recent_window.append(cur_animal)
            # Draws since this animal last appeared before current draw
            if cur_animal in last_pos:
                distancia_vals.append(idx - last_pos[cur_animal] - 1)
            else:
                distancia_vals.append(-1)
            last_pos[cur_animal] = idx
            # --- Features basadas en Num_Int (expanding) ---
            prob_hora_num_vals.append(
                (hour_num_cnt[cur_hour][cur_num] / hour_num_total[cur_hour] * 100)
                if hour_num_total[cur_hour] > 0 else 0.0
            )
            hour_num_cnt[cur_hour][cur_num] += 1
            hour_num_total[cur_hour] += 1
            # Gap (sorteos desde ultima aparicion de este Num_Int)
            if cur_num in last_num_pos:
                gap_num_vals.append(idx - last_num_pos[cur_num] - 1)
            else:
                gap_num_vals.append(-1)
            last_num_pos[cur_num] = idx
            # Racha del mismo Num_Int consecutivo
            if idx > 0 and df.iloc[idx-1]['Num_Int'] == cur_num:
                racha_num_vals.append(racha_num_vals[-1] + 1 if racha_num_vals else 2)
            else:
                racha_num_vals.append(1)
            # Co-ocurrencia en el mismo dia
            if cur_fecha is not None and last_num_int is not None and last_fecha == cur_fecha:
                prob_cooc_vals.append(
                    (cooc_cnt[last_num_int][cur_num] / cooc_total[last_num_int] * 100)
                    if cooc_total[last_num_int] > 0 else 0.0
                )
            else:
                prob_cooc_vals.append(0.0)
            if cur_fecha is not None and last_num_int is not None and last_fecha == cur_fecha:
                cooc_cnt[last_num_int][cur_num] += 1
                cooc_total[last_num_int] += 1
            # Lift por dia de semana
            prob_global_num = (global_num_cnt[cur_num] / global_total * 100) if global_total > 0 else 0.0
            prob_dia_num = (dia_num_cnt[cur_dia][cur_num] / dia_num_total[cur_dia] * 100) if dia_num_total[cur_dia] > 0 else 0.0
            if prob_global_num > 0:
                lift_dia_vals.append((prob_dia_num / prob_global_num - 1) * 100)
            else:
                lift_dia_vals.append(0.0)
            freq_dia_num_vals.append(prob_dia_num)
            global_num_cnt[cur_num] += 1
            global_total += 1
            dia_num_cnt[cur_dia][cur_num] += 1
            dia_num_total[cur_dia] += 1
            last_fecha = cur_fecha
            last_num_int = cur_num
        df['Prob_Hist_Hora'] = prob_hora_vals
        df['Prob_Hist_Dia'] = prob_dia_vals
        df['Prob_Trans_Markov'] = prob_trans_vals
        df['Frecuencia_10'] = freq10_vals
        df['Sorteos_Desde_Aparicion'] = distancia_vals
        df['Prob_Num_Hora'] = prob_hora_num_vals
        df['Gap_Num'] = gap_num_vals
        df['Racha_Num'] = racha_num_vals
        df['Prob_Cooc'] = prob_cooc_vals
        df['Lift_Dia'] = lift_dia_vals
        df['Freq_Dia_Num'] = freq_dia_num_vals

        # --- Versiones rezagadas (lag-1) para ML sin fuga de datos ---
        # Dif_Ciclica_N, Repite_Num, Racha_Num, etc. se calculan con el resultado
        # del propio sorteo; para predecir hay que usarlas con un sorteo de retraso.
        df['Dif_Ciclica_N_Prev'] = df['Dif_Ciclica_N'].shift(1)
        df['Repite_Num_Prev'] = df['Repite_Num'].shift(1)
        df['Mismo_Num_3_Prev'] = df['Mismo_Num_3'].shift(1)
        df['Racha_Num_Prev'] = df['Racha_Num'].shift(1)
        df['Repite_Animal_Prev'] = df['Repite_Animal'].shift(1)
        df['Mismo_Animal_3_Sorteos_Prev'] = df['Mismo_Animal_3_Sorteos'].shift(1)


        try:
            self.logger.info(f"Caracteristicas avanzadas anadidas: {len(df.columns)} features totales")
        except Exception:
            print(f"Caracteristicas avanzadas anadidas: {len(df.columns)} features totales")
        return df

    def preparar_datos_ml_completo(self, datos):
        if self.ml_handler is None:
            raise RuntimeError('MLModelHandler no disponible')
        return self.ml_handler.preparar_datos_ml_completo(datos)

    def crear_pipeline_ml(self, modelo, numeric_features=None, categorical_features=None):
        if self.ml_handler is None:
            raise RuntimeError('MLModelHandler no disponible')
        return self.ml_handler.crear_pipeline_ml(modelo, numeric_features, categorical_features)

    def random_forest_optimizado(self, datos):
        if self.ml_handler is None:
            raise RuntimeError('MLModelHandler no disponible')
        return self.ml_handler.random_forest_optimizado(datos)

    def xgboost_optimizado(self, datos):
        if self.ml_handler is None:
            raise RuntimeError('MLModelHandler no disponible')
        return self.ml_handler.xgboost_optimizado(datos)

    def lightgbm_optimizado(self, datos):
        if self.ml_handler is None:
            raise RuntimeError('MLModelHandler no disponible')
        return self.ml_handler.lightgbm_optimizado(datos)

    def extra_trees_optimizado(self, datos):
        if self.ml_handler is None:
            raise RuntimeError('MLModelHandler no disponible')
        return self.ml_handler.extra_trees_optimizado(datos)

    def hist_gradient_boosting_optimizado(self, datos):
        if self.ml_handler is None:
            raise RuntimeError('MLModelHandler no disponible')
        return self.ml_handler.hist_gradient_boosting_optimizado(datos)

    def logistic_regression_optimizado(self, datos):
        if self.ml_handler is None:
            raise RuntimeError('MLModelHandler no disponible')
        return self.ml_handler.logistic_regression_optimizado(datos)

    def knn_optimizado(self, datos):
        if self.ml_handler is None:
            raise RuntimeError('MLModelHandler no disponible')
        return self.ml_handler.knn_optimizado(datos)

    # -- API de ML genérica (por nombre de modelo) --------------------------

    def modelos_ml_disponibles(self):
        """{slug: etiqueta} de los modelos con dependencias instaladas."""
        if self.ml_handler is None:
            return {}
        from loteria_ml import modelos_disponibles
        return modelos_disponibles()

    def entrenar_modelo(self, nombre_modelo, datos):
        """Entrena y guarda un modelo del registry con evaluación temporal."""
        if self.ml_handler is None:
            raise RuntimeError('MLModelHandler no disponible')
        if 'Num_Int_Prev' not in datos.columns:
            datos = self.agregar_caracteristicas_avanzadas(datos)
        pipeline, metricas = self.ml_handler.entrenar_y_evaluar(nombre_modelo, datos)
        return pipeline, metricas

    def cargar_modelo_entrenado(self, nombre_modelo):
        if self.ml_handler is None:
            return None
        return self.ml_handler.cargar_modelo_entrenado(nombre_modelo)

    def info_modelo(self, nombre_modelo):
        """Metadatos del modelo (incluye `entrenado_hasta`); None si no existe o está viejo."""
        if self.ml_handler is None:
            return None
        return self.ml_handler.info_modelo(nombre_modelo)

    def construir_features_siguiente(self, datos, timestamp=None):
        """Fila de features para predecir el PRÓXIMO sorteo.

        Se añade una fila ficticia al final (resultado desconocido) y se recalculan
        las features: como todas las de `SAFE_*_FEATURES` dependen solo de sorteos
        anteriores, la última fila resultante es exactamente el vector a predecir.
        """
        from loteria_ml import SAFE_NUMERIC_FEATURES, SAFE_CATEGORICAL_FEATURES

        df = datos.copy()
        if 'Timestamp' in df.columns:
            df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
            df = df.sort_values('Timestamp').reset_index(drop=True)

        if 'Num_Int_Prev' not in df.columns:
            df = self.agregar_caracteristicas_avanzadas(df)

        ultimo = df.iloc[-1]
        ts_last = pd.to_datetime(ultimo.get('Timestamp'))
        if timestamp is None:
            # Heurística: siguiente franja del último día; si ya era la última, mañana.
            dias = pd.to_datetime(df['Timestamp']).dt.normalize()
            ultimo_dia = df[dias == dias.iloc[-1]]
            horas = sorted(ultimo_dia['Hora'].astype(str).unique())
            h_last = str(ultimo.get('Hora'))
            if horas and h_last in horas and horas.index(h_last) + 1 < len(horas):
                timestamp = pd.Timestamp(f"{ts_last.date()} {horas[horas.index(h_last) + 1]}")
            elif horas:
                timestamp = pd.Timestamp(f"{(ts_last + pd.Timedelta(days=1)).date()} {horas[0]}")
            else:
                timestamp = ts_last + pd.Timedelta(hours=1)
        timestamp = pd.to_datetime(timestamp)

        fila = {c: ultimo.get(c) for c in df.columns}
        fila.update({
            'Fecha': timestamp,
            'Timestamp': timestamp,
            'Hora': timestamp.strftime('%H:%M:%S'),
            'Solo_hora': timestamp.strftime('%I:%M %p').strip(),
            'Hora_Sorteo': timestamp.strftime('%H:%M:%S').zfill(8),
            'Animal': '',
            'Animal_Previo': ultimo.get('Animal'),
            'Numero': np.nan,
            'Num_Int': np.nan,
        })

        con_futuro = pd.concat([df, pd.DataFrame([fila])], ignore_index=True)
        con_futuro = self.agregar_caracteristicas_avanzadas(con_futuro)
        columnas = list(SAFE_NUMERIC_FEATURES) + list(SAFE_CATEGORICAL_FEATURES)
        return con_futuro.iloc[[-1]][columnas].reset_index(drop=True)

    def _combinar_con_markov(self, datos, vector_ml, alpha=0.5):
        """Promedio de la distribución ML con la de Markov(1) del último sorteo."""
        n_total = len(vector_ml)
        ultimo = int(datos.iloc[-1]['Num_Int'])
        trans_prob, _ = self._transiciones_markov(datos)

        marcador = np.zeros(n_total, dtype=float)
        for n in range(n_total):
            marcador[n] = trans_prob.get((ultimo, n), 0.0)
        if marcador.sum() == 0:
            marcador = np.ones(n_total, dtype=float)
        marcador = marcador / marcador.sum()

        vector = np.asarray(vector_ml, dtype=float)
        if vector.sum() <= 0:
            vector = np.ones(n_total, dtype=float) / n_total
        vector = vector / vector.sum()

        combinado = alpha * vector + (1.0 - alpha) * marcador
        return combinado / combinado.sum()

    def predecir_con_modelo(self, nombre_modelo, datos, top_k=25, combinar_markov=False, alpha=0.5):
        """Predicción del próximo sorteo con un modelo ya entrenado.

        Si `combinar_markov=True`, promedia las probabilidades del modelo con la
        distribución de transiciones de Markov(1) del último resultado.

        Devuelve la misma estructura que los métodos estadísticos:
        {'top': [...], 'ultimo': {...}, 'modelo': ..., 'metricas': ...}
        """
        if self.ml_handler is None:
            raise RuntimeError('MLModelHandler no disponible')

        cargado = self.ml_handler.cargar_modelo_entrenado(nombre_modelo)
        if cargado is None:
            raise FileNotFoundError(
                f"No hay un modelo '{nombre_modelo}' entrenado con el conjunto de features "
                f"actual para {self.config.get('nombre')} (puede haber quedado desactualizado). "
                "Entrénalo primero."
            )
        pipeline, meta = cargado

        if 'Num_Int_Prev' not in datos.columns:
            datos = self.agregar_caracteristicas_avanzadas(datos)

        X_next = self.construir_features_siguiente(datos)
        proba = pipeline.predict_proba(X_next)[0]
        le_y = meta.get('le_y')

        # Vector por número (0..max_numero) para poder combinar con Markov
        n_total = int(self.config.get('max_numero', 37)) + 1
        vector = np.zeros(n_total, dtype=float)
        if le_y is not None:
            for valor, p in zip(le_y.classes_, proba):
                idx = int(valor)
                if 0 <= idx < n_total:
                    vector[idx] = float(p)
        else:
            vector[:len(proba)] = proba

        if combinar_markov:
            vector = self._combinar_con_markov(datos, vector, alpha)

        indices = np.argsort(-vector)[:top_k]
        pares = [(int(i), float(vector[i])) for i in indices]

        top = []
        for rank, (num, prob) in enumerate(pares, 1):
            animal = self.num_int_a_animal.get(int(num), '?')
            top.append({
                'rank': rank,
                'num': int(num),
                'animal': animal,
                'score': round(float(prob) * 100, 2),
            })

        ultimo = datos.iloc[-1]
        return {
            'top': top,
            'ultimo': {
                'fecha': str(ultimo.get('Fecha', '')),
                'hora': str(ultimo.get('Hora', '')),
                'animal': str(ultimo.get('Animal', '')),
                'num': int(ultimo.get('Num_Int', -1)) if pd.notna(ultimo.get('Num_Int')) else '',
            },
            'modelo': nombre_modelo,
            'combinado_con_markov': bool(combinar_markov),
            'alpha': float(alpha) if combinar_markov else None,
            'metricas': meta.get('metricas', {}),
            'entrenado_hasta': meta.get('entrenado_hasta'),
        }


    def _add_markov_hora_hit(self, df, i, prev_state, actual, num_real, trans_h, total_h, trans_prob=None, trans_total=None):
        hp = prev_state['Hora']
        hn = actual['Hora']
        pareja = (hp, hn)
        markov_hora_scores = {}
        ultimo_num = prev_state['Num_Int']
        if pareja in trans_h and ultimo_num in total_h.get(pareja, {}):
            tot_h = total_h[pareja][ultimo_num]
            if tot_h > 0:
                for n2, cnt in trans_h[pareja][ultimo_num].items():
                    markov_hora_scores[n2] = cnt / tot_h * 100
        if not markov_hora_scores:
            return False
        # Fill to 25 with global Markov probabilities (by highest prob, not numeric order)
        if len(markov_hora_scores) < 25 and trans_prob is not None and trans_total is not None and ultimo_num in trans_total and trans_total[ultimo_num] > 0:
            candidates = [(n2, trans_prob.get((ultimo_num, n2), 0)) for n2 in range(38)
                          if n2 not in markov_hora_scores and trans_prob.get((ultimo_num, n2), 0) > 0]
            candidates.sort(key=lambda x: x[1], reverse=True)
            for n2, p in candidates:
                markov_hora_scores[n2] = p
                if len(markov_hora_scores) >= 25:
                    break
        if len(markov_hora_scores) < 25:
            global_freq = df['Num_Int'].value_counts(normalize=True).mul(100)
            for n2, pct in global_freq.items():
                if n2 not in markov_hora_scores:
                    markov_hora_scores[n2] = pct
                    if len(markov_hora_scores) >= 25:
                        break
        markov_hora_top = sorted(markov_hora_scores, key=markov_hora_scores.get, reverse=True)[:25]
        return num_real in markov_hora_top

    def _eval_gxhora_hit(self, prev_state, actual, num_real, trans_prob, trans_total, trans_h, total_h, df, top_k=38):
        """Retorna True si num_real esta en top_k de GxHora para la transicion."""
        ultimo_num = int(prev_state['Num_Int'])
        hp = prev_state['Hora']
        hn = actual['Hora']
        pareja_h = (hp, hn)

        markov_scores = {}
        if ultimo_num in trans_total and trans_total[ultimo_num] > 0:
            for n in range(38):
                p = trans_prob.get((ultimo_num, n), 0)
                if p > 0:
                    markov_scores[n] = p

        markov_hora_scores = {}
        if pareja_h in trans_h and ultimo_num in total_h.get(pareja_h, {}):
            tot_hh = total_h[pareja_h][ultimo_num]
            if tot_hh > 0:
                for n2, cnt in trans_h[pareja_h][ultimo_num].items():
                    markov_hora_scores[n2] = cnt / tot_hh * 100
        if not markov_hora_scores and not markov_scores:
            return False
        # Fill MkHora to top_k (by highest global prob, not numeric order)
        if len(markov_hora_scores) < top_k and ultimo_num in trans_total and trans_total[ultimo_num] > 0:
            candidates = []
            for n2 in range(38):
                if n2 not in markov_hora_scores:
                    p = trans_prob.get((ultimo_num, n2), 0)
                    if p > 0:
                        candidates.append((n2, p))
            candidates.sort(key=lambda x: x[1], reverse=True)
            for n2, p in candidates:
                markov_hora_scores[n2] = p
                if len(markov_hora_scores) >= top_k:
                    break
        if len(markov_hora_scores) < top_k:
            gf = df['Num_Int'].value_counts(normalize=True).mul(100)
            for n2, pct in gf.items():
                if n2 not in markov_hora_scores:
                    markov_hora_scores[n2] = pct
                    if len(markov_hora_scores) >= top_k:
                        break

        m_hh = total_h.get(pareja_h, {}).get(ultimo_num, 0)
        w_hh = min(0.9, max(0.1, m_hh / 50))
        todos = set(markov_scores) | set(markov_hora_scores)
        gxh = {}
        for n2 in todos:
            gxh[n2] = markov_scores.get(n2, 0) * (1 - w_hh) + markov_hora_scores.get(n2, 0) * w_hh
        top = sorted(gxh, key=gxh.get, reverse=True)[:top_k]
        return num_real in top

    def get_matriz_markov_por_dia(self, datos):
        df = datos.copy()
        df['Dia_Semana'] = pd.to_datetime(df['Fecha'].astype(str)).dt.day_name()
        matrices = {}
        for dia in df['Dia_Semana'].unique():
            sub = df[df['Dia_Semana'] == dia]
            if len(sub) < 5:
                continue
            matrices[dia] = self._transiciones_markov(sub)
        return matrices

    def prediccion_markov_dia_semana(self, datos, top_k=38, animal=None, hora=None, incluir_trasnocho=False):
        df = datos.copy()
        if len(df) < 10:
            return {'top': [], 'por_hora': {}, 'dia': '', 'ultimo': {}}
        matrices = self.get_matriz_markov_por_dia(df)
        from datetime import timedelta
        fechas = pd.to_datetime(df['Fecha'].astype(str))
        ultima_fecha = fechas.iloc[-1]

        if animal is not None:
            animal_resuelto = self._resolver_animal(animal)
            ultimo_num = self.animal_a_num_int.get(animal_resuelto)
            if ultimo_num is None:
                return {'top': [], 'por_hora': {}, 'dia': '', 'ultimo': {}}
            num_animal = animal_resuelto
            if hora is None:
                hora_str = "desconocida"
                dia_hoy = ultima_fecha.strftime('%A')
            else:
                hora_str = hora
                dt_h = pd.to_datetime(hora_str, format="%I:%M %p")
                solo_hora = dt_h.strftime("%H:%M:%S")
                if incluir_trasnocho and solo_hora == '19:00:00':
                    dia_hoy = (ultima_fecha + timedelta(days=1)).strftime('%A')
                else:
                    dia_hoy = ultima_fecha.strftime('%A')
            ultimo_fecha_str = ultima_fecha.strftime('%Y-%m-%d')
            ultimo_hora = hora_str
        else:
            ultimo = df.iloc[-1]
            dia_hoy = ultima_fecha.strftime('%A')
            ultimo_num = int(ultimo['Num_Int'])
            num_animal = self.num_int_a_animal.get(ultimo_num, '?')
            hora_str = ultimo['Solo_hora'] if 'Solo_hora' in ultimo else 'desconocida'
            ultimo_fecha_str = str(ultimo['Fecha'])
            ultimo_hora = hora_str

        if dia_hoy not in matrices:
            return {'top': [], 'por_hora': {}, 'dia': dia_hoy, 'ultimo': {
                'fecha': pd.to_datetime(ultimo_fecha_str).strftime('%d/%m/%Y'),
                'hora': ultimo_hora,
                'num': ultimo_num,
                'animal': num_animal
            }}

        trans_prob, trans_total = matrices[dia_hoy]

        # Helper para generar top 38 para una hora dada usando la matriz del día
        def _top_para_hora(hora_24h, scores_dict):
            """Genera lista de 38 items con rank, num, animal, score para una hora."""
            items = []
            for n, score in sorted(scores_dict.items(), key=lambda x: -x[1]):
                items.append({'rank': len(items)+1, 'num': n, 'animal': self.num_int_a_animal.get(n, '?'), 'score': round(score, 2)})
            return items[:38]

        # top principal (sin hora específica, solo matriz del día)
        scores = {}
        if ultimo_num in trans_total and trans_total[ultimo_num] > 0:
            for n in range(38):
                p = trans_prob.get((ultimo_num, n), 0)
                if p > 0:
                    scores[n] = p
        top_items = []
        for i, (n, score) in enumerate(sorted(scores.items(), key=lambda x: -x[1])[:top_k], 1):
            top_items.append({'rank': i, 'num': n, 'animal': self.num_int_a_animal.get(n, '?'), 'score': round(score, 2)})

        # por_hora: 12 horas usando la misma matriz del día + frecuencias horarias
        horas_orden = ["08:00 AM", "09:00 AM", "10:00 AM", "11:00 AM",
                       "12:00 PM", "01:00 PM", "02:00 PM", "03:00 PM",
                       "04:00 PM", "05:00 PM", "06:00 PM", "07:00 PM"]
        hora_freq = self._frecuencias_hora(df, 'Solo_hora')
        por_hora = {}
        for hora in horas_orden:
            h_scores = {}
            if ultimo_num in trans_total and trans_total[ultimo_num] > 0:
                for n in range(38):
                    mp = trans_prob.get((ultimo_num, n), 0)
                    hp = hora_freq.get(hora, {}).get(n, 0)
                    if mp > 0 or hp > 0:
                        h_scores[n] = mp + hp
            items = []
            for i, (n, score) in enumerate(sorted(h_scores.items(), key=lambda x: -x[1])[:38], 1):
                items.append({'rank': i, 'num': n, 'animal': self.num_int_a_animal.get(n, '?'), 'score': round(score, 2)})
            por_hora[hora] = items

        return {
            'top': top_items,
            'por_hora': por_hora,
            'dia': dia_hoy,
            'ultimo': {
                'fecha': pd.to_datetime(ultimo_fecha_str).strftime('%d/%m/%Y'),
                'hora': ultimo_hora,
                'num': ultimo_num,
                'animal': num_animal
            }
        }

    def evaluar_markov_dia_semana(self, datos, top_k=38):
        df = datos.copy()
        if len(df) < 10: print("Pocos datos"); return
        matrices = self.get_matriz_markov_por_dia(df)
        hits, horas, dias = [], [], []
        for i in range(1, len(df)):
            if df.iloc[i-1]['Fecha'] != df.iloc[i]['Fecha']: continue
            prev, act = df.iloc[i-1], df.iloc[i]
            num_real = act['Num_Int']
            dia = pd.to_datetime(act['Fecha']).strftime('%A')
            ul = int(prev['Num_Int'])
            hit = False
            if dia in matrices:
                tp_d, tt_d = matrices[dia]
                scores = {}
                if ul in tt_d and tt_d[ul] > 0:
                    for n in range(38):
                        p = tp_d.get((ul, n), 0)
                        if p > 0: scores[n] = p
                top = sorted(scores, key=scores.get, reverse=True)[:top_k]
                hit = num_real in top
            hits.append(hit)
            horas.append(act['Solo_hora'])
            dias.append(dia)
        self._print_model_stats(hits, horas, dias, 'Markov x Dia', top_k)
        return hits

    def _numeros_por_dia(self, df):
        """Retorna dict dia -> set de numeros que han aparecido en ese dia."""
        dfc = df.copy()
        dfc['Dia_Semana'] = pd.to_datetime(dfc['Fecha'].astype(str)).dt.day_name()
        return {d: set(g['Num_Int'].unique()) for d, g in dfc.groupby('Dia_Semana')}

    def generar_prediccion_gxhora(self, datos, top_k=25):
        """Genera prediccion GxHora en estructura {top, por_hora, ultimo}."""
        df = datos.copy()
        if len(df) < 10:
            return {'top': [], 'por_hora': {}, 'ultimo': {}}
        trans_prob, trans_total = self._transiciones_markov(df)
        d_prep = self.preparar_datos_markov(df)
        _, _, trans_h, total_h = self.construir_matrices_markov(d_prep, incluir_trasnocho=False)
        ultimo = df.iloc[-1]
        ultimo_num = int(ultimo['Num_Int'])
        ultimo_animal = self.num_int_a_animal.get(ultimo_num, '?')
        ultimo_hora = self._norm_hora(ultimo['Solo_hora']) if 'Solo_hora' in ultimo else None
        ultimo_fecha = pd.to_datetime(ultimo['Fecha']).strftime('%d/%m/%Y') if 'Fecha' in ultimo else ''
        hp = ultimo['Hora']
        hn = None
        for o, d in self.get_parejas_horarias():
            if o == ultimo['Solo_hora']:
                hn = d
                break
        mk_scores = {}
        if ultimo_num in trans_total and trans_total[ultimo_num] > 0:
            for n in range(38):
                p = trans_prob.get((ultimo_num, n), 0)
                if p > 0:
                    mk_scores[n] = p
        mh_scores = {}
        if hn is not None:
            pareja_h = (hp, hn)
            if pareja_h in trans_h and ultimo_num in total_h.get(pareja_h, {}):
                tot = total_h[pareja_h][ultimo_num]
                if tot > 0:
                    for n2, cnt in trans_h[pareja_h][ultimo_num].items():
                        mh_scores[n2] = cnt / tot * 100
            if len(mh_scores) < 38 and ultimo_num in trans_total and trans_total[ultimo_num] > 0:
                candidates = [(n2, trans_prob.get((ultimo_num, n2), 0)) for n2 in range(38)
                              if n2 not in mh_scores and trans_prob.get((ultimo_num, n2), 0) > 0]
                candidates.sort(key=lambda x: x[1], reverse=True)
                for n2, p in candidates:
                    mh_scores[n2] = p
                    if len(mh_scores) >= 38:
                        break
        if len(mh_scores) < 38:
            gf = df['Num_Int'].value_counts(normalize=True).mul(100)
            for n2, pct in gf.items():
                if n2 not in mh_scores:
                    mh_scores[n2] = pct
                    if len(mh_scores) >= 38:
                        break
        m_hh = total_h.get((hp, hn), {}).get(ultimo_num, 0) if hn is not None else 0
        w_hh = min(0.9, max(0.1, m_hh / 50)) if hn is not None else 0.5
        todos = set(mk_scores) | set(mh_scores)
        gxh = {}
        for n2 in todos:
            gxh[n2] = mk_scores.get(n2, 0) * (1 - w_hh) + mh_scores.get(n2, 0) * w_hh
        top_items = []
        for i, n in enumerate(sorted(gxh, key=gxh.get, reverse=True)[:top_k], 1):
            top_items.append({'rank': i, 'num': n, 'animal': self.num_int_a_animal.get(n, '?'), 'score': round(gxh.get(n, 0), 2)})
        return {
            'top': top_items,
            'por_hora': {},
            'ultimo': {'fecha': ultimo_fecha, 'hora': ultimo_hora, 'num': ultimo_num, 'animal': ultimo_animal}
        }

    def prediccion_gxhora_filtro_dia(self, datos, top_k=38):
        """Predice con GxHora filtrando solo numeros que han salido en el dia actual."""
        df = datos.copy()
        if len(df) < 10:
            print("Pocos datos")
            return
        trans_prob, trans_total = self._transiciones_markov(df)
        d_prep = self.preparar_datos_markov(df)
        _, _, trans_h, total_h = self.construir_matrices_markov(d_prep, incluir_trasnocho=False)
        nums_por_dia = self._numeros_por_dia(df)
        ultimo = df.iloc[-1]
        dia = pd.to_datetime(ultimo['Fecha']).strftime('%A')
        DIA_NOMBRE = {'Monday':'Lunes','Tuesday':'Martes','Wednesday':'Miercoles','Thursday':'Jueves','Friday':'Viernes','Saturday':'Sabado','Sunday':'Domingo'}
        candidatos = nums_por_dia.get(dia, set(range(38)))
        print(f"\n{'='*70}")
        print(f"  PREDICCION GxHora + FILTRO POR DIA")
        print(f"  Dia: {DIA_NOMBRE.get(dia, dia)} | Candidatos: {len(candidatos)}/38")
        print(f"  Ultimo: {ultimo['Solo_hora']} - {ultimo['Animal']} (#{ultimo['Num_Int']})")
        print(f"{'='*70}")
        ultimo_num = int(ultimo['Num_Int'])
        hp = ultimo['Hora']
        hn = None
        for o, d in self.get_parejas_horarias():
            if o == ultimo['Solo_hora']:
                hn = d
                break
        if hn is None:
            print("\n  No hay hora siguiente definida")
            return
        pareja_h = (hp, hn)
        mk_scores = {}
        if ultimo_num in trans_total and trans_total[ultimo_num] > 0:
            for n in range(38):
                p = trans_prob.get((ultimo_num, n), 0)
                if p > 0:
                    mk_scores[n] = p
        mh_scores = {}
        if pareja_h in trans_h and ultimo_num in total_h.get(pareja_h, {}):
            tot = total_h[pareja_h][ultimo_num]
            if tot > 0:
                for n2, cnt in trans_h[pareja_h][ultimo_num].items():
                    mh_scores[n2] = cnt / tot * 100
        if len(mh_scores) < top_k and ultimo_num in trans_total and trans_total[ultimo_num] > 0:
            candidates = [(n2, trans_prob.get((ultimo_num, n2), 0)) for n2 in range(38)
                          if n2 not in mh_scores and trans_prob.get((ultimo_num, n2), 0) > 0]
            candidates.sort(key=lambda x: x[1], reverse=True)
            for n2, p in candidates:
                mh_scores[n2] = p
                if len(mh_scores) >= top_k:
                    break
        if len(mh_scores) < top_k:
            gf = df['Num_Int'].value_counts(normalize=True).mul(100)
            for n2, pct in gf.items():
                if n2 not in mh_scores:
                    mh_scores[n2] = pct
                    if len(mh_scores) >= top_k:
                        break
        m_hh = total_h.get(pareja_h, {}).get(ultimo_num, 0)
        w_hh = min(0.9, max(0.1, m_hh / 50))
        todos = set(mk_scores) | set(mh_scores)
        gxh = {}
        for n2 in todos:
            gxh[n2] = mk_scores.get(n2, 0) * (1 - w_hh) + mh_scores.get(n2, 0) * w_hh
        top = sorted([(n, gxh.get(n, 0)) for n in candidatos if n in gxh], key=lambda x: x[1], reverse=True)[:top_k]
        print(f"\n  {'#':<3} {'Num':<6} {'Animal':<16} {'Prob':<8}")
        print(f"  {'-'*35}")
        if not top:
            print("  (sin datos para esta combinacion)")
        for i, (n, p) in enumerate(top, 1):
            nom = self.num_int_a_animal.get(n, '?')
            print(f"  {i:<3} {n:<6} {nom:<16} {p:<8.2f}%")
        print(f"\n  Nota: se filtraron {38 - len(candidatos)} numeros que nunca salieron en {DIA_NOMBRE.get(dia, dia)}")
        print(f"\n{'='*70}\n")
        return top

    def evaluar_gxhora_filtro_dia(self, datos, top_k=38):
        """Backtesting: compara GxHora normal vs GxHora con filtro por dia."""
        df = datos.copy()
        if len(df) < 10:
            print("Pocos datos")
            return
        trans_prob, trans_total = self._transiciones_markov(df)
        d_prep = self.preparar_datos_markov(df)
        _, _, trans_h, total_h = self.construir_matrices_markov(d_prep, incluir_trasnocho=False)
        nums_por_dia = self._numeros_por_dia(df)
        df['Dia_Semana'] = pd.to_datetime(df['Fecha'].astype(str)).dt.day_name()
        DIA_NOMBRE = {'Monday':'Lunes','Tuesday':'Martes','Wednesday':'Miercoles','Thursday':'Jueves','Friday':'Viernes','Saturday':'Sabado','Sunday':'Domingo'}
        res_gxh = []
        res_filt = []
        res_dias = []
        for i in range(1, len(df)):
            if df.iloc[i-1]['Fecha'] != df.iloc[i]['Fecha']:
                continue
            prev = df.iloc[i-1]
            act = df.iloc[i]
            num_real = act['Num_Int']
            dia = act['Dia_Semana']
            gxh_hit = self._eval_gxhora_hit(prev, act, num_real, trans_prob, trans_total, trans_h, total_h, df, top_k=top_k)
            candidatos = nums_por_dia.get(dia, set(range(38)))
            res_gxh.append(gxh_hit)
            res_filt.append(gxh_hit if num_real in candidatos else False)
            res_dias.append(dia)
        print(f"\n{'='*70}")
        print(f"  EVALUACION GxHora + FILTRO POR DIA (Top-{top_k})")
        print(f"  Basado en {len(res_gxh)} transiciones")
        print(f"{'='*70}")
        print(f"\n  {'Modelo':<25} {'% Acierto':<12} {'Candidatos':<12}")
        print(f"  {'-'*49}")
        print(f"  {'GxHora normal':<25} {np.mean(res_gxh)*100:<12.2f}% {38:<12}")
        prom_filt = np.mean(res_filt)
        prom_cands = np.mean([len(nums_por_dia.get(d, set(range(38)))) for d in res_dias])
        print(f"  {'GxHora + filtro dia':<25} {prom_filt*100:<12.2f}% {prom_cands:<12.0f}")
        print(f"\n  Por dia:")
        for dia_en in DIA_NOMBRE:
            d_res = [res_filt[j] for j in range(len(res_filt)) if res_dias[j] == dia_en]
            if not d_res:
                continue
            print(f"    {DIA_NOMBRE[dia_en]:<12} {np.mean(d_res)*100:.1f}% ({len(d_res)} muestras)")
        diff = prom_filt - np.mean(res_gxh)
        print(f"\n  Diferencia con GxHora normal: {diff*100:+.2f}%")
        print(f"  Candidatos promedio: {prom_cands:.0f}/38 ({100-prom_cands/38*100:.0f}% reduccion)")
        print(f"\n{'='*70}\n")
        return {'gxh': np.mean(res_gxh), 'filt': prom_filt}

    def prediccion_markov_hora_dia(self, datos, top_k=38):
        """Predice combinando Markov x Hora + dia de semana."""
        df = datos.copy()
        if len(df) < 10:
            print("Pocos datos")
            return
        trans_prob, trans_total = self._transiciones_markov(df)
        d_prep = self.preparar_datos_markov(df)
        _, _, trans_h_g, total_h_g = self.construir_matrices_markov(d_prep, incluir_trasnocho=False)
        ultimo = df.iloc[-1]
        dia = pd.to_datetime(ultimo['Fecha']).strftime('%A')
        DIA_NOMBRE = {'Monday':'Lunes','Tuesday':'Martes','Wednesday':'Miercoles','Thursday':'Jueves','Friday':'Viernes','Saturday':'Sabado','Sunday':'Domingo'}
        sub = df[pd.to_datetime(df['Fecha'].astype(str)).dt.strftime('%A') == dia]
        mh_scores = {}
        if len(sub) >= 5:
            sub_prep = self.preparar_datos_markov(sub)
            _, _, trans_h_d, total_h_d = self.construir_matrices_markov(sub_prep, incluir_trasnocho=False)
            hp = ultimo['Hora']
            hn = None
            for o, d in self.get_parejas_horarias():
                if o == ultimo['Solo_hora']:
                    hn = d
                    break
            if hn:
                pareja = (hp, hn)
                ul = int(ultimo['Num_Int'])
                if pareja in trans_h_d and ul in total_h_d.get(pareja, {}):
                    tot = total_h_d[pareja][ul]
                    if tot > 0:
                        for n2, cnt in trans_h_d[pareja][ul].items():
                            mh_scores[n2] = cnt / tot * 100
        print(f"\n{'='*70}")
        print(f"  PREDICCION MkHora + DIA")
        print(f"  Dia: {DIA_NOMBRE.get(dia, dia)} | Muestras del dia: {len(sub)}")
        print(f"  Ultimo: {ultimo['Solo_hora']} - {ultimo['Animal']} (#{ultimo['Num_Int']})")
        print(f"{'='*70}")
        if mh_scores:
            top = sorted(mh_scores, key=mh_scores.get, reverse=True)[:top_k]
            print(f"\n  {'#':<3} {'Num':<6} {'Animal':<16} {'Prob':<8}")
            print(f"  {'-'*35}")
            for i, n in enumerate(top, 1):
                nom = self.num_int_a_animal.get(n, '?')
                print(f"  {i:<3} {n:<6} {nom:<16} {mh_scores[n]:<8.2f}%")
        else:
            print(f"\n  Sin datos de MkHora para este dia. Usando MkHora global...")
            scores = {}
            hp = ultimo['Hora']
            hn = None
            for o, d in self.get_parejas_horarias():
                if o == ultimo['Solo_hora']:
                    hn = d
                    break
            if hn:
                pareja = (hp, hn)
                ul = int(ultimo['Num_Int'])
                if pareja in trans_h_g and ul in total_h_g.get(pareja, {}):
                    tot = total_h_g[pareja][ul]
                    if tot > 0:
                        for n2, cnt in trans_h_g[pareja][ul].items():
                            scores[n2] = cnt / tot * 100
                if len(scores) < top_k and ul in trans_total and trans_total[ul] > 0:
                    candidates = [(n2, trans_prob.get((ul, n2), 0)) for n2 in range(38)
                                  if n2 not in scores and trans_prob.get((ul, n2), 0) > 0]
                    candidates.sort(key=lambda x: x[1], reverse=True)
                    for n2, p in candidates:
                        scores[n2] = p
                        if len(scores) >= top_k:
                            break
                if len(scores) < top_k:
                    gf = df['Num_Int'].value_counts(normalize=True).mul(100)
                    for n2, pct in gf.items():
                        if n2 not in scores:
                            scores[n2] = pct
                            if len(scores) >= top_k:
                                break
                top = sorted(scores, key=scores.get, reverse=True)[:top_k]
                print(f"\n  {'#':<3} {'Num':<6} {'Animal':<16} {'Prob':<8}")
                print(f"  {'-'*35}")
                for i, n in enumerate(top, 1):
                    nom = self.num_int_a_animal.get(n, '?')
                    print(f"  {i:<3} {n:<6} {nom:<16} {scores[n]:<8.2f}%")
        print(f"\n{'='*70}\n")

    def evaluar_markov_hora_dia(self, datos, top_k=38):
        """Backtesting: compara MkHora normal vs MkHora+Dia."""
        df = datos.copy()
        if len(df) < 10:
            print("Pocos datos")
            return
        trans_prob, trans_total = self._transiciones_markov(df)
        d_prep = self.preparar_datos_markov(df)
        _, _, trans_h_g, total_h_g = self.construir_matrices_markov(d_prep, incluir_trasnocho=False)
        global_freq = df['Num_Int'].value_counts(normalize=True).mul(100)
        df['Dia_Semana'] = pd.to_datetime(df['Fecha'].astype(str)).dt.day_name()
        DIA_NOMBRE = {'Monday':'Lunes','Tuesday':'Martes','Wednesday':'Miercoles','Thursday':'Jueves','Friday':'Viernes','Saturday':'Sabado','Sunday':'Domingo'}
        matrices_dia = {}
        for dia in df['Dia_Semana'].unique():
            sub = df[df['Dia_Semana'] == dia]
            if len(sub) >= 5:
                sub_prep = self.preparar_datos_markov(sub)
                _, _, th, toh = self.construir_matrices_markov(sub_prep, incluir_trasnocho=False)
                matrices_dia[dia] = (th, toh)
        res_mkh = []
        res_mkhd = []
        res_dias = []
        for i in range(1, len(df)):
            if df.iloc[i-1]['Fecha'] != df.iloc[i]['Fecha']:
                continue
            prev = df.iloc[i-1]
            act = df.iloc[i]
            num_real = act['Num_Int']
            dia = act['Dia_Semana']
            hp = prev['Hora']
            hn = act['Hora']
            pareja = (hp, hn)
            ul = int(prev['Num_Int'])
            mkh_hit = self._add_markov_hora_hit(df, i, prev, act, num_real, trans_h_g, total_h_g, trans_prob, trans_total)
            res_mkh.append(mkh_hit)
            res_dias.append(dia)
            mkhd_hit = False
            if dia in matrices_dia:
                th_d, toh_d = matrices_dia[dia]
                scores = {}
                if pareja in th_d and ul in toh_d.get(pareja, {}):
                    tot = toh_d[pareja][ul]
                    if tot > 0:
                        for n2, cnt in th_d[pareja][ul].items():
                            scores[n2] = cnt / tot * 100
                if len(scores) < top_k and ul in trans_total and trans_total[ul] > 0:
                    candidates = [(n2, trans_prob.get((ul, n2), 0)) for n2 in range(38)
                                  if n2 not in scores and trans_prob.get((ul, n2), 0) > 0]
                    candidates.sort(key=lambda x: x[1], reverse=True)
                    for n2, p in candidates:
                        scores[n2] = p
                        if len(scores) >= top_k:
                            break
                if len(scores) < top_k:
                    for n2, pct in global_freq.items():
                        if n2 not in scores:
                            scores[n2] = pct
                            if len(scores) >= top_k:
                                break
                top_mkhd = sorted(scores, key=scores.get, reverse=True)[:top_k]
                mkhd_hit = num_real in top_mkhd
            res_mkhd.append(mkhd_hit)
        print(f"\n{'='*70}")
        print(f"  EVALUACION MkHora + DIA (Top-{top_k})")
        print(f"  Basado en {len(res_mkh)} transiciones")
        print(f"{'='*70}")
        print(f"\n  {'Modelo':<20} {'% Acierto':<12}")
        print(f"  {'-'*32}")
        print(f"  {'MkHora normal':<20} {np.mean(res_mkh)*100:<12.2f}%")
        print(f"  {'MkHora + Dia':<20} {np.mean(res_mkhd)*100:<12.2f}%")
        diff = np.mean(res_mkhd) - np.mean(res_mkh)
        print(f"  {'Diferencia':<20} {diff*100:<+12.2f}%")
        print(f"\n  Por dia:")
        for dia_en in DIA_NOMBRE:
            d_res_mkh = [res_mkh[j] for j in range(len(res_mkh)) if res_dias[j] == dia_en]
            d_res_mkhd = [res_mkhd[j] for j in range(len(res_mkhd)) if res_dias[j] == dia_en]
            if not d_res_mkh:
                continue
            print(f"    {DIA_NOMBRE[dia_en]:<12} MkHora={np.mean(d_res_mkh)*100:.1f}%  MkHora+Dia={np.mean(d_res_mkhd)*100:.1f}% ({len(d_res_mkh)} muestras)")
        print(f"\n{'='*70}\n")
        return {'mkh': np.mean(res_mkh), 'mkhd': np.mean(res_mkhd)}

    def _print_model_stats(self, hits, horas, dias, nombre, top_k):
        """Helper: imprime formato compacto de evaluacion con mejor/peor."""
        print(f"\n{'='*70}")
        print(f"  EVALUACION: {nombre} (Top-{top_k})")
        print(f"  Basado en {len(hits)} transiciones")
        print(f"{'='*70}")
        print(f"\n  {'Global:':<12} {np.mean(hits)*100:<.2f}%")
        DIA_NOMBRE = {'Monday':'Lunes','Tuesday':'Martes','Wednesday':'Miercoles','Thursday':'Jueves','Friday':'Viernes','Saturday':'Sabado','Sunday':'Domingo'}
        HORA_ORDER = ['08:00 AM','09:00 AM','10:00 AM','11:00 AM','12:00 PM','01:00 PM',
                      '02:00 PM','03:00 PM','04:00 PM','05:00 PM','06:00 PM','07:00 PM']
        print(f"\n  Por hora:")
        print(f"  {'Hora':<12} {'% Acierto':<12} {'Muestras':<8}")
        print(f"  {'-'*32}")
        pcts_h = {}
        for h in HORA_ORDER:
            sub = [hits[j] for j in range(len(hits)) if horas[j] == h]
            if not sub: continue
            pct = np.mean(sub) * 100
            pcts_h[h] = pct
            print(f"  {h:<12} {pct:<12.1f}% {len(sub):<8}")
        mejor_h = max(pcts_h, key=pcts_h.get) if pcts_h else ''
        peor_h = min(pcts_h, key=pcts_h.get) if pcts_h else ''
        print(f"\n  Mejor: {mejor_h} ({pcts_h.get(mejor_h, 0):.1f}%)")
        print(f"  Peor:  {peor_h} ({pcts_h.get(peor_h, 0):.1f}%)")
        print(f"\n  Por dia:")
        print(f"  {'Dia':<12} {'% Acierto':<12} {'Muestras':<8}")
        print(f"  {'-'*32}")
        pcts_d = {}
        for d in ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']:
            sub = [hits[j] for j in range(len(hits)) if dias[j] == d]
            if not sub: continue
            pct = np.mean(sub) * 100
            pcts_d[d] = pct
            print(f"  {DIA_NOMBRE[d]:<12} {pct:<12.1f}% {len(sub):<8}")
        mejor_d = max(pcts_d, key=pcts_d.get) if pcts_d else ''
        peor_d = min(pcts_d, key=pcts_d.get) if pcts_d else ''
        print(f"\n  Mejor: {DIA_NOMBRE.get(mejor_d, mejor_d)} ({pcts_d.get(mejor_d, 0):.1f}%)")
        print(f"  Peor:  {DIA_NOMBRE.get(peor_d, peor_d)} ({pcts_d.get(peor_d, 0):.1f}%)")
        riesgo_h = [f"{h}({pcts_h[h]:.1f}%)" for h in sorted(pcts_h, key=pcts_h.get) if pcts_h[h] < 75]
        riesgo_d = [f"{DIA_NOMBRE[d]}({pcts_d[d]:.1f}%)" for d in sorted(pcts_d, key=pcts_d.get) if pcts_d[d] < 75]
        if riesgo_h:
            print(f"\n  Horas de riesgo (< 75%): {'; '.join(riesgo_h)}")
        if riesgo_d:
            print(f"  Dias de riesgo (< 75%): {'; '.join(riesgo_d)}")
        print(f"\n{'='*70}\n")

    def evaluar_markov_global(self, datos, top_k=38):
        df = datos.copy()
        if len(df) < 10:
            print("Pocos datos")
            return
        hits, horas, dias = [], [], []
        for i in range(1, len(df)):
            if df.iloc[i - 1]['Fecha'] != df.iloc[i]['Fecha']:
                continue
            df_train = df.iloc[:i].copy()
            if len(df_train) < 2:
                continue
            trans_prob, trans_total = self._transiciones_markov(df_train)
            prev, act = df.iloc[i - 1], df.iloc[i]
            num_real = act['Num_Int']
            ul = int(prev['Num_Int'])
            scores = {}
            if ul in trans_total and trans_total[ul] > 0:
                for n in range(38):
                    p = trans_prob.get((ul, n), 0)
                    if p > 0:
                        scores[n] = p
            top = sorted(scores, key=scores.get, reverse=True)[:top_k]
            hits.append(num_real in top)
            horas.append(act['Solo_hora'])
            dias.append(pd.to_datetime(act['Fecha']).strftime('%A'))
        self._print_model_stats(hits, horas, dias, 'Markov Global', top_k)
        return hits

    def evaluar_frecuencia_hora(self, datos, top_k=38):
        df = datos.copy()
        if len(df) < 10:
            print("Pocos datos")
            return
        hits, horas, dias = [], [], []
        for i in range(1, len(df)):
            if df.iloc[i - 1]['Fecha'] != df.iloc[i]['Fecha']:
                continue
            df_train = df.iloc[:i].copy()
            if len(df_train) < 2:
                continue
            freq_hora = self._frecuencias_hora(df_train, 'Solo_hora')
            act = df.iloc[i]
            num_real = act['Num_Int']
            hora_real = act['Solo_hora']
            scores = {}
            if hora_real in freq_hora:
                for n, p in freq_hora[hora_real].items():
                    scores[n] = p
            top = sorted(scores, key=scores.get, reverse=True)[:top_k]
            hits.append(num_real in top)
            horas.append(hora_real)
            dias.append(pd.to_datetime(act['Fecha']).strftime('%A'))
        self._print_model_stats(hits, horas, dias, 'Frecuencia x Hora', top_k)
        return hits

    def evaluar_markov_hora(self, datos, top_k=38):
        df = datos.copy()
        if len(df) < 10:
            print("Pocos datos")
            return
        hits, horas, dias = [], [], []
        for i in range(1, len(df)):
            if df.iloc[i - 1]['Fecha'] != df.iloc[i]['Fecha']:
                continue
            df_train = df.iloc[:i].copy()
            if len(df_train) < 2:
                continue
            trans_prob, trans_total = self._transiciones_markov(df_train)
            d_prep = self.preparar_datos_markov(df_train)
            _, _, trans_h, total_h = self.construir_matrices_markov(d_prep, incluir_trasnocho=False)
            prev, act = df.iloc[i - 1], df.iloc[i]
            num_real = act['Num_Int']
            hit = self._add_markov_hora_hit(df_train, i, prev, act, num_real, trans_h, total_h, trans_prob, trans_total)
            hits.append(hit)
            horas.append(act['Solo_hora'])
            dias.append(pd.to_datetime(act['Fecha']).strftime('%A'))
        self._print_model_stats(hits, horas, dias, 'Markov x Hora (MkHora)', top_k)
        return hits

    def evaluar_gxhora(self, datos, top_k=38):
        df = datos.copy()
        if len(df) < 10:
            print("Pocos datos")
            return
        hits, horas, dias = [], [], []
        for i in range(1, len(df)):
            if df.iloc[i - 1]['Fecha'] != df.iloc[i]['Fecha']:
                continue
            df_train = df.iloc[:i].copy()
            if len(df_train) < 2:
                continue
            trans_prob, trans_total = self._transiciones_markov(df_train)
            d_prep = self.preparar_datos_markov(df_train)
            _, _, trans_h, total_h = self.construir_matrices_markov(d_prep, incluir_trasnocho=False)
            prev, act = df.iloc[i - 1], df.iloc[i]
            num_real = act['Num_Int']
            hit = self._eval_gxhora_hit(prev, act, num_real, trans_prob, trans_total, trans_h, total_h, df_train, top_k=top_k)
            hits.append(hit)
            horas.append(act['Solo_hora'])
            dias.append(pd.to_datetime(act['Fecha']).strftime('%A'))
        self._print_model_stats(hits, horas, dias, 'GxHora', top_k)
        return hits

    def evaluar_top5_completo(self, datos, top_k=38):
        """Tabla detallada con los 5 modelos (sin ML)."""
        df = datos.copy()
        if len(df) < 10: print("Pocos datos"); return
        trans_prob, trans_total = self._transiciones_markov(df)
        d_prep = self.preparar_datos_markov(df)
        _, _, trans_h, total_h = self.construir_matrices_markov(d_prep, incluir_trasnocho=False)
        freq_hora = self._frecuencias_hora(df, 'Solo_hora')
        matrices = self.get_matriz_markov_por_dia(df)
        DIA_NOMBRE = {'Monday':'Lunes','Tuesday':'Martes','Wednesday':'Miercoles','Thursday':'Jueves','Friday':'Viernes','Saturday':'Sabado','Sunday':'Domingo'}
        rows = []
        resumen = { 'M':[], 'MkH':[], 'GxH':[], 'H':[], 'MxD':[] }
        for i in range(1, len(df)):
            if df.iloc[i-1]['Fecha'] != df.iloc[i]['Fecha']: continue
            prev, act = df.iloc[i-1], df.iloc[i]
            num_real = int(act['Num_Int'])
            fecha, hora_r = act['Fecha'], act['Solo_hora']
            ul = int(prev['Num_Int'])
            dia = pd.to_datetime(fecha).strftime('%A')

            # Markov global ranks
            mk_scores = {}
            if ul in trans_total and trans_total[ul] > 0:
                for n in range(38):
                    p = trans_prob.get((ul, n), 0)
                    if p > 0: mk_scores[n] = p
            mk_full = sorted(mk_scores, key=mk_scores.get, reverse=True)
            mk_top = mk_full[:top_k]
            rk_m = (mk_top.index(num_real) + 1) if num_real in mk_top else '-'

            # Frecuencia x Hora
            h_scores = {}
            if hora_r in freq_hora:
                for n, p in freq_hora[hora_r].items():
                    h_scores[n] = p
            h_full = sorted(h_scores, key=h_scores.get, reverse=True)
            h_top = h_full[:top_k]
            rk_h = (h_top.index(num_real) + 1) if num_real in h_top else '-'

            # MkHora
            hp, hn = prev['Hora'], act['Hora']
            pareja_h = (hp, hn)
            mh_scores = {}
            if pareja_h in trans_h and ul in total_h.get(pareja_h, {}):
                tot = total_h[pareja_h][ul]
                if tot > 0:
                    for n2, cnt in trans_h[pareja_h][ul].items():
                        mh_scores[n2] = cnt / tot * 100
            if len(mh_scores) < top_k and ul in trans_total and trans_total[ul] > 0:
                candidates = [(n2, trans_prob.get((ul, n2), 0)) for n2 in range(38)
                              if n2 not in mh_scores and trans_prob.get((ul, n2), 0) > 0]
                candidates.sort(key=lambda x: x[1], reverse=True)
                for n2, p in candidates:
                    mh_scores[n2] = p
                    if len(mh_scores) >= top_k: break
            if len(mh_scores) < top_k:
                gf = df['Num_Int'].value_counts(normalize=True).mul(100)
                for n2, pct in gf.items():
                    if n2 not in mh_scores:
                        mh_scores[n2] = pct
                        if len(mh_scores) >= top_k: break
            mh_full = sorted(mh_scores, key=mh_scores.get, reverse=True)
            mh_top = mh_full[:top_k]
            rk_mkh = (mh_top.index(num_real) + 1) if num_real in mh_top else '-'

            # GxHora
            todos = set(mk_scores) | set(mh_scores)
            gxh_scores = {}
            m_hh = total_h.get(pareja_h, {}).get(ul, 0)
            w_hh = min(0.9, max(0.1, m_hh / 50))
            for n2 in todos:
                gxh_scores[n2] = mk_scores.get(n2, 0) * (1 - w_hh) + mh_scores.get(n2, 0) * w_hh
            gxh_full = sorted(gxh_scores, key=gxh_scores.get, reverse=True)
            gxh_top = gxh_full[:top_k]
            rk_gxh = (gxh_top.index(num_real) + 1) if num_real in gxh_top else '-'

            # Markov x Dia
            rk_mxd = '-'
            if dia in matrices:
                tp_d, tt_d = matrices[dia]
                d_scores = {}
                if ul in tt_d and tt_d[ul] > 0:
                    for n in range(38):
                        p = tp_d.get((ul, n), 0)
                        if p > 0: d_scores[n] = p
                d_full = sorted(d_scores, key=d_scores.get, reverse=True)
                d_top = d_full[:top_k]
                rk_mxd = (d_top.index(num_real) + 1) if num_real in d_top else '-'

            predicho = mk_top[0] if mk_top else '?'
            pred_str = f"{predicho}({self.num_int_a_animal.get(predicho, '?'):<12})" if isinstance(predicho, int) else f"{'?':>2}({'?':<12})"
            real_str = f"{num_real:>2}({self.num_int_a_animal.get(num_real, '?'):<12})"
            any_hit = (rk_m != '-' or rk_mkh != '-' or rk_gxh != '-' or rk_h != '-' or rk_mxd != '-')
            hit_str = "OK" if any_hit else "NO"
            rows.append((fecha, hora_r, pred_str, real_str, hit_str,
                        str(rk_m), str(rk_mkh), str(rk_gxh), str(rk_h), str(rk_mxd)))
            # Fill summary for each model
            resumen['M'].append(rk_m != '-')
            resumen['MkH'].append(rk_mkh != '-')
            resumen['GxH'].append(rk_gxh != '-')
            resumen['H'].append(rk_h != '-')
            resumen['MxD'].append(rk_mxd != '-')

        print(f"\n{'='*110}")
        print(f"  EVALUACION COMPLETA — 5 MODELOS (Top-{top_k})")
        print(f"  {len(rows)} transiciones analizadas")
        print(f"{'='*110}")
        header = f"{'Fecha':<12} {'Hora':<10} {'Predicho':<19} {'Real':<19} {'Hit':<5} {'Rk-M':<6} {'Rk-MkH':<8} {'Rk-GxH':<8} {'Rk-H':<6} {'Rk-MxD':<8}"
        print(f"\n{header}")
        print("-" * len(header))
        for r in rows:
            print(f"{r[0]:<12} {r[1]:<10} {r[2]:<19} {r[3]:<19} {r[4]:<5} {r[5]:<6} {r[6]:<8} {r[7]:<8} {r[8]:<6} {r[9]:<8}")
        print(f"\n{'='*110}")
        print(f"\n  PRECISION TOP-{top_k} por modelo:")
        print(f"  {'-'*40}")
        labels = [('Markov (M)', 'M'), ('Markov x Hora (MkH)', 'MkH'), ('GxHora (GxH)', 'GxH'),
                  ('Frec. Hora (H)', 'H'), ('Markov x Dia (MxD)', 'MxD')]
        for label, key in labels:
            total = len(resumen[key])
            aciertos = sum(resumen[key])
            if total > 0:
                print(f"  {label:<25} {aciertos:>4}/{total} = {aciertos/total*100:.1f}%")
        print(f"\n{'='*110}\n")
        return rows

    def analizar_aciertos_por_dia_semana(self, datos, top_k=38):
        df = datos.copy()
        if len(df) < 10:
            print("Pocos datos")
            return
        trans_prob, trans_total = self._transiciones_markov(df)
        d_prep = self.preparar_datos_markov(df)
        _, _, trans_h, total_h = self.construir_matrices_markov(d_prep, incluir_trasnocho=False)
        df['Dia_Semana'] = pd.to_datetime(df['Fecha'].astype(str)).dt.day_name()
        DIA_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        DIA_NOMBRE = {'Monday':'Lunes','Tuesday':'Martes','Wednesday':'Miercoles','Thursday':'Jueves','Friday':'Viernes','Saturday':'Sabado','Sunday':'Domingo'}
        resultados = []
        for i in range(1, len(df)):
            if df.iloc[i-1]['Fecha'] != df.iloc[i]['Fecha']:
                continue
            prev_state = df.iloc[i-1]
            actual = df.iloc[i]
            num_real = actual['Num_Int']
            hit = self._eval_gxhora_hit(prev_state, actual, num_real, trans_prob, trans_total, trans_h, total_h, df, top_k=top_k)
            resultados.append({'dia': df.iloc[i]['Dia_Semana'], 'gxh': hit})
        df_res = pd.DataFrame(resultados)
        if df_res.empty:
            print("No se generaron resultados")
            return
        print(f"\n{'='*60}")
        print(f"  ACIERTOS GxHora POR DIA DE LA SEMANA (Top-{top_k})")
        print(f"  Basado en {len(df_res)} sorteos analizados")
        print(f"{'='*60}")
        print(f"\n{'Dia':<12} {'% Acierto':<12} {'Sorteos':<8}")
        print(f"{'-'*32}")
        for dia_en in DIA_ORDER:
            sub = df_res[df_res['dia'] == dia_en]
            if len(sub) == 0:
                continue
            pct = sub['gxh'].mean() * 100
            print(f"{DIA_NOMBRE[dia_en]:<12} {pct:<12.1f}% {len(sub):<8}")
        print(f"\n  Global: {df_res['gxh'].mean()*100:.1f}%")
        best_dia = df_res.groupby('dia')['gxh'].mean().idxmax()
        best_val = df_res.groupby('dia')['gxh'].mean().max() * 100
        print(f"  Mejor dia: {DIA_NOMBRE[best_dia]} ({best_val:.1f}%)")
        print(f"\n{'='*60}\n")
        return df_res

    def analizar_aciertos_por_hora(self, datos, top_k=38):
        df = datos.copy()
        if len(df) < 10:
            print("Pocos datos")
            return
        trans_prob, trans_total = self._transiciones_markov(df)
        d_prep = self.preparar_datos_markov(df)
        _, _, trans_h, total_h = self.construir_matrices_markov(d_prep, incluir_trasnocho=False)
        HORA_ORDER = ['08:00 AM','09:00 AM','10:00 AM','11:00 AM','12:00 PM','01:00 PM',
                      '02:00 PM','03:00 PM','04:00 PM','05:00 PM','06:00 PM','07:00 PM']
        resultados = []
        for i in range(1, len(df)):
            if df.iloc[i-1]['Fecha'] != df.iloc[i]['Fecha']:
                continue
            prev_state = df.iloc[i-1]
            actual = df.iloc[i]
            num_real = actual['Num_Int']
            hora_real = actual['Solo_hora']
            hit = self._eval_gxhora_hit(prev_state, actual, num_real, trans_prob, trans_total, trans_h, total_h, df, top_k=top_k)
            resultados.append({'hora': hora_real, 'gxh': hit})
        df_res = pd.DataFrame(resultados)
        if df_res.empty:
            print("No se generaron resultados")
            return
        print(f"\n{'='*60}")
        print(f"  ACIERTOS GxHora POR HORA (Top-{top_k})")
        print(f"  Basado en {len(df_res)} sorteos analizados")
        print(f"{'='*60}")
        print(f"\n{'Hora':<12} {'% Acierto':<12} {'Sorteos':<8}")
        print(f"{'-'*32}")
        for h in HORA_ORDER:
            sub = df_res[df_res['hora'] == h]
            if len(sub) == 0:
                continue
            pct = sub['gxh'].mean() * 100
            print(f"{h:<12} {pct:<12.1f}% {len(sub):<8}")
        print(f"\n  Global: {df_res['gxh'].mean()*100:.1f}%")
        best_h = df_res.groupby('hora')['gxh'].mean().idxmax()
        best_val = df_res.groupby('hora')['gxh'].mean().max() * 100
        print(f"  Mejor hora: {best_h} ({best_val:.1f}%)")
        print(f"\n{'='*60}\n")
        return df_res

    def analizar_fallos_por_dia_semana(self, datos, top_k=38):
        df = datos.copy()
        if len(df) < 10:
            print("Pocos datos")
            return
        trans_prob, trans_total = self._transiciones_markov(df)
        d_prep = self.preparar_datos_markov(df)
        _, _, trans_h, total_h = self.construir_matrices_markov(d_prep, incluir_trasnocho=False)
        df['Dia_Semana'] = pd.to_datetime(df['Fecha'].astype(str)).dt.day_name()
        DIA_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        DIA_NOMBRE = {'Monday':'Lunes','Tuesday':'Martes','Wednesday':'Miercoles','Thursday':'Jueves','Friday':'Viernes','Saturday':'Sabado','Sunday':'Domingo'}
        resultados = []
        for i in range(1, len(df)):
            if df.iloc[i-1]['Fecha'] != df.iloc[i]['Fecha']:
                continue
            prev_state = df.iloc[i-1]
            actual = df.iloc[i]
            num_real = actual['Num_Int']
            fallo = not self._eval_gxhora_hit(prev_state, actual, num_real, trans_prob, trans_total, trans_h, total_h, df, top_k=top_k)
            resultados.append({'dia': df.iloc[i]['Dia_Semana'], 'gxh': fallo})
        df_res = pd.DataFrame(resultados)
        if df_res.empty:
            print("No se generaron resultados")
            return
        print(f"\n{'='*60}")
        print(f"  FALLOS GxHora POR DIA DE LA SEMANA (Top-{top_k})")
        print(f"  Basado en {len(df_res)} sorteos analizados")
        print(f"{'='*60}")
        print(f"\n{'Dia':<12} {'% Fallo':<12} {'Sorteos':<8}")
        print(f"{'-'*32}")
        for dia_en in DIA_ORDER:
            sub = df_res[df_res['dia'] == dia_en]
            if len(sub) == 0:
                continue
            pct = sub['gxh'].mean() * 100
            print(f"{DIA_NOMBRE[dia_en]:<12} {pct:<12.1f}% {len(sub):<8}")
        print(f"\n  Global: {df_res['gxh'].mean()*100:.1f}%")
        print(f"\n{'='*60}\n")
        return df_res

    def analizar_fallos_por_hora(self, datos, top_k=38):
        df = datos.copy()
        if len(df) < 10:
            print("Pocos datos")
            return
        trans_prob, trans_total = self._transiciones_markov(df)
        d_prep = self.preparar_datos_markov(df)
        _, _, trans_h, total_h = self.construir_matrices_markov(d_prep, incluir_trasnocho=False)
        HORA_ORDER = ['08:00 AM','09:00 AM','10:00 AM','11:00 AM','12:00 PM','01:00 PM',
                      '02:00 PM','03:00 PM','04:00 PM','05:00 PM','06:00 PM','07:00 PM']
        resultados = []
        for i in range(1, len(df)):
            if df.iloc[i-1]['Fecha'] != df.iloc[i]['Fecha']:
                continue
            prev_state = df.iloc[i-1]
            actual = df.iloc[i]
            num_real = actual['Num_Int']
            hora_real = actual['Solo_hora']
            fallo = not self._eval_gxhora_hit(prev_state, actual, num_real, trans_prob, trans_total, trans_h, total_h, df, top_k=top_k)
            resultados.append({'hora': hora_real, 'gxh': fallo})
        df_res = pd.DataFrame(resultados)
        if df_res.empty:
            print("No se generaron resultados")
            return
        print(f"\n{'='*60}")
        print(f"  FALLOS GxHora POR HORA (Top-{top_k})")
        print(f"  Basado en {len(df_res)} sorteos analizados")
        print(f"{'='*60}")
        print(f"\n{'Hora':<12} {'% Fallo':<12} {'Sorteos':<8}")
        print(f"{'-'*32}")
        for h in HORA_ORDER:
            sub = df_res[df_res['hora'] == h]
            if len(sub) == 0:
                continue
            pct = sub['gxh'].mean() * 100
            print(f"{h:<12} {pct:<12.1f}% {len(sub):<8}")
        print(f"\n  Global: {df_res['gxh'].mean()*100:.1f}%")
        print(f"\n{'='*60}\n")
        return df_res

    def matriz_fallos_gxhora_por_dia(self, datos, top_k=38):
        """Matriz de fallos GxHora por día de la semana y hora."""
        df = datos.copy()
        trans_prob, trans_total = self._transiciones_markov(df)
        d_prep = self.preparar_datos_markov(df)
        _, _, trans_h, total_h = self.construir_matrices_markov(d_prep, incluir_trasnocho=False)
        df['Dia_Semana'] = pd.to_datetime(df['Fecha'].astype(str)).dt.day_name()
        DIA_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        DIA_NOMBRE = {'Monday':'Lunes','Tuesday':'Martes','Wednesday':'Miercoles','Thursday':'Jueves','Friday':'Viernes','Saturday':'Sabado','Sunday':'Domingo'}
        HORA_ORDER = ['08:00 AM','09:00 AM','10:00 AM','11:00 AM','12:00 PM','01:00 PM',
                      '02:00 PM','03:00 PM','04:00 PM','05:00 PM','06:00 PM','07:00 PM']
        matriz = {}
        totales = {}
        for dia_en in DIA_ORDER:
            matriz[dia_en] = {h: 0 for h in HORA_ORDER}
            totales[dia_en] = {h: 0 for h in HORA_ORDER}
        for i in range(1, len(df)):
            if df.iloc[i-1]['Fecha'] != df.iloc[i]['Fecha']:
                continue
            prev_state = df.iloc[i-1]
            actual = df.iloc[i]
            num_real = actual['Num_Int']
            hora_real = actual['Solo_hora']
            dia = df.iloc[i]['Dia_Semana']
            fallo = not self._eval_gxhora_hit(prev_state, actual, num_real, trans_prob, trans_total, trans_h, total_h, df, top_k=top_k)
            matriz[dia][hora_real] += (1 if fallo else 0)
            totales[dia][hora_real] += 1
        print(f"\n{'='*80}")
        print(f"  MATRIZ DE FALLOS GxHora POR DIA Y HORA (Top-{top_k})")
        print(f"{'='*80}")
        header = f"{'Dia/Hora':<14}" + "".join(f"{h[-8:]:<9}" for h in HORA_ORDER) + f"{'Total':<9}{'Prom':<9}"
        print(f"\n{header}")
        print("-" * len(header))
        todas_tasas = []
        for dia_en in DIA_ORDER:
            nombre = DIA_NOMBRE.get(dia_en, dia_en)
            row = f"{nombre:<14}"
            total_f = 0
            total_c = 0
            for h in HORA_ORDER:
                c = totales[dia_en][h]
                f = matriz[dia_en][h]
                total_f += f
                total_c += c
                tasa = (f / c * 100) if c > 0 else 0
                todas_tasas.append(tasa)
                if tasa >= 15:
                    row += f"{tasa:6.1f}%** "
                else:
                    row += f"{tasa:<9.1f}%"
            prom = (total_f / total_c * 100) if total_c > 0 else 0
            row += f"{total_f:<9}{prom:<9.1f}%"
            print(row)
        prom_gral = np.mean(todas_tasas) if todas_tasas else 0
        print(f"\n  Promedio general de fallo: {prom_gral:.1f}%")
        print(f"  ** = tasa >= 15% (zona de riesgo)")
        print(f"\n{'='*80}\n")
        return matriz

    def analizar_patrones_sorteo(self, datos):
        from collections import Counter, defaultdict
        df = datos.copy()
        animales_validos = list(self.animales_carac.keys())
        print(f"\n{'='*70}")
        print(f"  PATRONES DEL SORTEO")
        print(f"{'='*70}")
        df['Grupo'] = df['Animal'].map(self.animal_a_grupo)
        print(f"\nPERFIL DEL DIA (categorias)")
        fechas_completas = df.groupby('Fecha').size()
        fechas_completas = fechas_completas[fechas_completas == 12].index
        df_full = df[df['Fecha'].isin(fechas_completas)]
        print(f"  Basado en {len(fechas_completas)} dias con 12 sorteos:")
        print(f"  {'Categoria':<12} {'% dias':<7} {'Promedio':<9} {'Rango':<10}")
        print(f"  {'-'*38}")
        for grupo in ["MAMIFERO","AVE","ACUATICO","REPTIL","INSECTO"]:
            gc = df_full[df_full['Grupo']==grupo].groupby('Fecha').size()
            pct = len(gc)/len(fechas_completas)*100
            media = gc.mean()
            rango = f"{gc.min()}-{gc.max()}"
            print(f"  {grupo:<12} {pct:<7.0f}% {media:<9.1f} {rango:<10}")
        print(f"\nTRANSICIONES ENTRE CATEGORIAS (A -> B)")
        trans_grupo = Counter()
        for i in range(1, len(df)):
            g_prev = df.iloc[i-1]['Grupo']
            g_curr = df.iloc[i]['Grupo']
            trans_grupo[(g_prev, g_curr)] += 1
        total_tg = sum(trans_grupo.values())
        print(f"{'De':<12} {'A':<12} {'Veces':<7} {'Prob':<7}")
        print(f"{'-'*38}")
        for (a, b), c in trans_grupo.most_common(10):
            print(f"{a:<12} {b:<12} {c:<7} {c/total_tg*100:.1f}%")
        misma_cat = sum(c for (a,b),c in trans_grupo.items() if a==b)
        print(f"\n  Misma categoria seguida: {misma_cat}/{total_tg} ({misma_cat/total_tg*100:.1f}%)")
        print(f"\nESTADO DEL DIA DE HOY")
        hoy = date.today()
        df_hoy = df[df['Fecha'] == hoy].sort_values('Hora')
        if not df_hoy.empty:
            grupos_hoy = set(df_hoy['Grupo'])
            print(f"  Grupos que han salido: {', '.join(sorted(grupos_hoy))}")
            faltan = set(self.config['grupos_animales'].keys()) - grupos_hoy
            if faltan:
                print(f"  Grupos que FALTAN por salir: {', '.join(sorted(faltan))}")
            else:
                print(f"  Ya salieron todos los grupos")
            print(f"  Ultimo sorteo: {df_hoy.iloc[-1]['Animal']} ({df_hoy.iloc[-1]['Grupo']})")
        else:
            print(f"  Aun no hay sorteos registrados hoy ({hoy})")
        print(f"\nNUMEROS MAS FRECUENTES POR HORA")
        for hora in sorted(df['Hora'].unique()):
            top3 = df[df['Hora'] == hora]['Num_Int'].value_counts().head(3)
            top3_str = ', '.join([f"{int(a):2d}({self.num_int_a_animal.get(int(a), '?')}) ({c})" for a, c in top3.items()])
            print(f"  {hora:<8} -> {top3_str}")
        ultimos_50 = df.tail(50)['Num_Int'].value_counts()
        frios = [n for n in range(38) if n not in ultimos_50.index]
        if frios:
            print(f"\nNUMEROS FRIOS (sin aparecer en ultimos 50 sorteos): {len(frios)}")
            frios_str = ', '.join([f"{n:2d}({self.num_int_a_animal.get(n, '?')})" for n in frios])
            print(f"  {frios_str}")
        else:
            print(f"\nNUMEROS FRIOS: Ninguno (todos han salido en ultimos 50)")
        ultimos_30 = df.tail(30)['Num_Int'].value_counts()
        esperado = 30 / 38
        calientes = ultimos_30[ultimos_30 > esperado * 1.5].head(10)
        if not calientes.empty:
            print(f"\nNUMEROS CALIENTES (ultimos 30 sorteos, +50% sobre esperado)")
            print(f"  Esperado: {esperado:.1f} apariciones por numero")
            for n, c in calientes.items():
                n = int(n)
                a = self.num_int_a_animal.get(n, "?")
                print(f"  {n:2d}({a:<10}) {c} apariciones ({c/esperado*100-100:.0f}% sobre lo esperado)")
        print(f"\nPARES DE NUMEROS QUE APARECEN EL MISMO DIA (TOP-10)")
        pares_dia = Counter()
        for fecha, grupo in df.groupby('Fecha'):
            nums_dia = sorted(grupo['Num_Int'].unique())
            for i in range(len(nums_dia)):
                for j in range(i+1, len(nums_dia)):
                    par = (int(nums_dia[i]), int(nums_dia[j]))
                    pares_dia[par] += 1
        for par, cnt in pares_dia.most_common(10):
            a1 = self.num_int_a_animal.get(par[0], "?")
            a2 = self.num_int_a_animal.get(par[1], "?")
            print(f"  {par[0]:2d}({a1:<10}) + {par[1]:2d}({a2:<10}) -> {cnt} dias")
        print(f"\n{'='*70}\n")

    def analizar_coocurrencias(self, datos, top_k=38):
        from collections import Counter
        from itertools import combinations
        df = datos.copy()
        print(f"\n{'='*70}")
        print(f"  CO-OCURRENCIAS DE NUMEROS EN EL MISMO DIA")
        print(f"{'='*70}")
        fechas_completas = df.groupby('Fecha').size()
        fechas_completas = fechas_completas[fechas_completas == 12]
        df_full = df[df['Fecha'].isin(fechas_completas.index)]
        n_dias = len(fechas_completas)
        print(f"  Basado en {n_dias} dias con 12 sorteos completos\n")

        pares_dia = Counter()
        tripletas_dia = Counter()
        for fecha, grupo in df_full.groupby('Fecha'):
            nums = sorted(grupo['Num_Int'].unique())
            for combo in combinations(nums, 2):
                pares_dia[combo] += 1
            for combo in combinations(nums, 3):
                tripletas_dia[combo] += 1

        print(f"  PARES MAS FRECUENTES (Top-{top_k})")
        print(f"  {'#':>3} {'Par':<20} {'Dias':>5} {'%':>6}")
        print(f"  {'-'*35}")
        for i, (par, cnt) in enumerate(pares_dia.most_common(top_k), 1):
            a1 = self.num_int_a_animal.get(int(par[0]), "?")
            a2 = self.num_int_a_animal.get(int(par[1]), "?")
            str_ = f"{int(par[0]):2d}({a1:.6s}) + {int(par[1]):2d}({a2:.6s})"
            print(f"  {i:3d} {str_:<20} {cnt:5d} {cnt/n_dias*100:5.1f}%")

        print(f"\n  TRIPLETAS MAS FRECUENTES (Top-{top_k})")
        print(f"  {'#':>3} {'Tripleta':<35} {'Dias':>5} {'%':>6}")
        print(f"  {'-'*46}")
        for i, (tri, cnt) in enumerate(tripletas_dia.most_common(top_k), 1):
            a1 = self.num_int_a_animal.get(int(tri[0]), "?")
            a2 = self.num_int_a_animal.get(int(tri[1]), "?")
            a3 = self.num_int_a_animal.get(int(tri[2]), "?")
            str_ = f"{int(tri[0]):2d}({a1:.6s}) + {int(tri[1]):2d}({a2:.6s}) + {int(tri[2]):2d}({a3:.6s})"
            print(f"  {i:3d} {str_:<35} {cnt:5d} {cnt/n_dias*100:5.1f}%")

        print(f"\n{'='*70}\n")

    def analizar_coocurrencias_por_rango(self, datos, top_k=38):
        from collections import Counter
        from itertools import combinations
        df = datos.copy()
        print(f"\n{'='*70}")
        print(f"  CO-OCURRENCIAS POR RANGO HORARIO")
        print(f"{'='*70}")

        def asignar_rango(hora):
            h = int(hora.split(':')[0])
            return 'MANANA' if h < 14 else 'TARDE'

        df['Rango'] = df['Hora'].apply(asignar_rango)
        fechas_completas = df.groupby('Fecha').size()
        fechas_completas = fechas_completas[fechas_completas == 12].index
        df_full = df[df['Fecha'].isin(fechas_completas)]
        n_dias = len(fechas_completas)
        print(f"  Basado en {n_dias} dias con 12 sorteos completos\n")

        for rango in ['MANANA', 'TARDE']:
            pares = Counter()
            for fecha, grupo in df_full[df_full['Rango'] == rango].groupby('Fecha'):
                nums = sorted(grupo['Num_Int'].unique())
                for combo in combinations(nums, 2):
                    pares[combo] += 1
            print(f"  --- {rango} (6 sorteos) ---")
            print(f"  {'#':>3} {'Par':<20} {'Dias':>5} {'%':>6}")
            print(f"  {'-'*35}")
            for i, (par, cnt) in enumerate(pares.most_common(top_k), 1):
                a1 = self.num_int_a_animal.get(int(par[0]), "?")
                a2 = self.num_int_a_animal.get(int(par[1]), "?")
                str_ = f"{int(par[0]):2d}({a1:.6s}) + {int(par[1]):2d}({a2:.6s})"
                print(f"  {i:3d} {str_:<20} {cnt:5d} {cnt/n_dias*100:5.1f}%")
            print()

        print(f"\n{'='*70}\n")

    def analizar_frecuencia_por_dia_semana(self, datos, top_k=15):
        from collections import Counter
        df = datos.copy()
        print(f"\n{'='*70}")
        print(f"  FRECUENCIA POR DIA DE LA SEMANA (Num_Int)")
        print(f"{'='*70}")
        df['DiaSemana'] = pd.to_datetime(df['Fecha']).dt.day_name()
        dias_es = {'Monday': 'LUNES', 'Tuesday': 'MARTES', 'Wednesday': 'MIERCOLES',
                   'Thursday': 'JUEVES', 'Friday': 'VIERNES', 'Saturday': 'SABADO',
                   'Sunday': 'DOMINGO'}
        df['DiaSemana'] = df['DiaSemana'].map(dias_es)
        total_global = Counter(df['Num_Int'])
        total_sorteos = len(df)
        prob_global = {n: c / total_sorteos for n, c in total_global.items()}
        for dia in ['LUNES', 'MARTES', 'MIERCOLES', 'JUEVES', 'VIERNES', 'SABADO', 'DOMINGO']:
            sub = df[df['DiaSemana'] == dia]
            if sub.empty:
                continue
            n_sorteos = len(sub)
            n_dias = sub['Fecha'].nunique()
            freq = sub['Num_Int'].value_counts().head(top_k)
            print(f"\n  --- {dia} ({n_dias} dias, {n_sorteos} sorteos) ---")
            print(f"  {'#':>3} {'Num':>4} {'Animal':<14} {'Veces':>5} {'% dia':>6} {'Lift':>7}")
            print(f"  {'-'*45}")
            for i, (n, cnt) in enumerate(freq.items(), 1):
                n = int(n)
                a = self.num_int_a_animal.get(n, "?")
                pct = cnt / n_sorteos * 100
                esperado = prob_global.get(n, 0) * n_sorteos
                lift = (cnt / esperado - 1) * 100 if esperado > 0 else 0
                lift_str = f"+{lift:.0f}%" if lift > 0 else f"{lift:.0f}%"
                print(f"  {i:3d} {n:4d} {a:<14} {cnt:5d} {pct:5.1f}% {lift_str:>7}")
        print(f"\n{'='*70}\n")

    def generar_matriz_probabilidad(self, datos):
        datos['Num_Int_Siguiente'] = datos['Num_Int'].shift(-1)
        datos['Solo_Fecha'] = datos['Timestamp'].dt.date
        datos['Es_Ultimo_Sorteo_del_Dia'] = datos.groupby('Solo_Fecha')['Timestamp'].transform('max') == datos['Timestamp']
        df_transiciones = datos[datos['Es_Ultimo_Sorteo_del_Dia'] == False].copy()
        matriz_conteo = pd.crosstab(df_transiciones['Num_Int'], df_transiciones['Num_Int_Siguiente'], normalize=False)
        matriz_probabilidad = matriz_conteo.div(matriz_conteo.sum(axis=1), axis=0) * 100
        return matriz_probabilidad.fillna(0)

    def matriz_probabilidad_transicion(self, datos):
        print("\nTOP-10 POR NUMERO (Matriz de Transicion Markov)")
        print("   Para cada Num_Int, los 10 mas probables que le siguen:\n")
        matriz = self.generar_matriz_probabilidad(datos.copy())
        for n in matriz.index:
            top10 = matriz.loc[n].sort_values(ascending=False).head(25)
            top10 = top10[top10 > 0]
            if top10.empty:
                continue
            animal_n = self.num_int_a_animal.get(int(n), "?")
            print(f"\n  {int(n):2d} ({animal_n:<14}) -> Top 10 siguientes:")
            for i, (n2, p) in enumerate(top10.items(), 1):
                a2 = self.num_int_a_animal.get(int(n2), "?")
                print(f"     {i:2d}. {int(n2):2d} ({a2:<14}) ({p:.1f}%)")

    def mejor_prediccion_siguiente(self, datos):
        print("\nPrediccion Siguiente en Tiempo Real (TOP-5 Markov)")
        try:
            entrada = input("Ingresa el animal o numero (0-37, ej: 27 o PERRO): ").strip()
            animal = self._resolver_animal(entrada)
            num_actual = self.animal_a_num_int.get(animal)
        except ValueError as e:
            print(f"Error: {e}")
            return
        matriz_probabilidad = self.generar_matriz_probabilidad(datos.copy())
        if num_actual not in matriz_probabilidad.index:
            print(f"Error: El numero '{num_actual}' no se encontro en el historial de transiciones.")
            return
        fila_prediccion = matriz_probabilidad.loc[num_actual].sort_values(ascending=False)
        top_5 = fila_prediccion.head(5)
        animal_n = self.num_int_a_animal.get(num_actual, "?")
        print(f"\nResultado de la Prediccion (TOP 5)")
        print(f"Si acaba de salir {num_actual:2d} ({animal_n}), los 5 mas probables son:")
        resultados = []
        for n2, prob in top_5.items():
            a2 = self.num_int_a_animal.get(int(n2), "?")
            resultados.append({'Num_Int': int(n2), 'Animal': a2, 'Probabilidad (%)': f"{prob:.2f}"})
        df_resultados = pd.DataFrame(resultados)
        print(df_resultados.to_string(index=False))
        mejor_num = int(top_5.index[0])
        mejor_animal = self.num_int_a_animal.get(mejor_num, "?")
        probabilidad_max = top_5.iloc[0]
        print(f"\nMaxima probabilidad individual: {mejor_num:2d} ({mejor_animal}) ({probabilidad_max:.2f}%)")

    def _norm_hora(self, h):
        """Normaliza formato de hora a 'H:MM AM/PM' (ej. '8:00 AM', '7:00 PM')."""
        try:
            t = pd.to_datetime(h, format='%I:%M %p', errors='coerce')
            if pd.isna(t):
                t = pd.to_datetime(h, format='%H:%M', errors='coerce')
            if pd.isna(t):
                return h
            return t.strftime('%I:%M %p').lstrip('0')
        except Exception:
            return h

    def probabilidad_maxima_por_hora(self, datos):
        df = datos.copy()
        if len(df) < 10:
            return {'top': [], 'por_hora': {}, 'ultimo': {}}

        # Helper para normalizar formato de hora
        def _norm_hora(h):
            try:
                t = pd.to_datetime(h, format='%I:%M %p', errors='coerce')
                if pd.isna(t):
                    t = pd.to_datetime(h, format='%H:%M', errors='coerce')
                if pd.isna(t):
                    return h
                return t.strftime('%I:%M %p').lstrip('0')
            except Exception:
                return h

        # Normalizar Solo_hora en el dataframe
        df['Solo_hora_norm'] = df['Solo_hora'].apply(_norm_hora)

        # Frecuencia histórica por hora (normalizada a %)
        frecuencia_completa = df.groupby('Solo_hora_norm')['Num_Int'].value_counts(normalize=True).mul(100).rename('Probabilidad').reset_index()
        total_sorteos_por_hora = df.groupby('Solo_hora_norm').size().reset_index(name='Total_Sorteos')

        # Último sorteo
        ultimo = df.iloc[-1]
        ultimo_num = int(ultimo['Num_Int'])
        ultimo_animal = self.num_int_a_animal.get(ultimo_num, '?')
        ultimo_hora = _norm_hora(ultimo['Solo_hora']) if 'Solo_hora' in ultimo else None
        ultimo_fecha = pd.to_datetime(ultimo['Fecha']).strftime('%d/%m/%Y') if 'Fecha' in ultimo else ''

        # 12 horas ordenadas (formato normalizado)
        horas_orden = ["8:00 AM", "9:00 AM", "10:00 AM", "11:00 AM",
                       "12:00 PM", "1:00 PM", "2:00 PM", "3:00 PM",
                       "4:00 PM", "5:00 PM", "6:00 PM", "7:00 PM"]

        por_hora = {}
        for hora in horas_orden:
            df_hora = frecuencia_completa[frecuencia_completa['Solo_hora_norm'] == hora].copy()
            if df_hora.empty:
                por_hora[hora] = []
                continue
            top_items = df_hora.sort_values(by='Probabilidad', ascending=False).head(38)
            items = []
            for i, (_, r) in enumerate(top_items.iterrows(), 1):
                n = int(r['Num_Int'])
                items.append({'rank': i, 'num': n, 'animal': self.num_int_a_animal.get(n, '?'), 'score': round(r['Probabilidad'], 2)})
            por_hora[hora] = items

        # top = ranking para la hora del último sorteo
        top_items = por_hora.get(ultimo_hora, [])

        return {
            'top': top_items,
            'por_hora': por_hora,
            'ultimo': {
                'fecha': ultimo_fecha,
                'hora': ultimo_hora,
                'num': ultimo_num,
                'animal': ultimo_animal
            }
        }

    def frecuencia_global(self, datos):
        """Retorna la frecuencia histórica global (marginal) de todos los animales.
        No condiciona a hora, día ni animal previo. Es la línea base (baseline)."""
        df = datos.copy()
        if len(df) < 10:
            return {'top': [], 'por_hora': {}, 'ultimo': {}}

        # Frecuencia global normalizada a porcentaje
        freq = df['Num_Int'].value_counts(normalize=True).mul(100).reset_index()
        freq.columns = ['Num_Int', 'Probabilidad']

        # Último sorteo (solo para referencia en UI)
        ultimo = df.iloc[-1]
        ultimo_num = int(ultimo['Num_Int'])
        ultimo_animal = self.num_int_a_animal.get(ultimo_num, '?')
        ultimo_hora = self._norm_hora(ultimo['Solo_hora']) if 'Solo_hora' in ultimo else None
        ultimo_fecha = pd.to_datetime(ultimo['Fecha']).strftime('%d/%m/%Y') if 'Fecha' in ultimo else ''

        # Construir top 38 ordenado por probabilidad descendente
        top_items = []
        for i, (_, r) in enumerate(freq.sort_values('Probabilidad', ascending=False).iterrows(), 1):
            n = int(r['Num_Int'])
            top_items.append({'rank': i, 'num': n, 'animal': self.num_int_a_animal.get(n, '?'), 'score': round(r['Probabilidad'], 2)})

        # por_hora: delegar a probabilidad_maxima_por_hora para mantener botón "Ver top por hora" funcional
        freq_hora_data = self.probabilidad_maxima_por_hora(datos)
        por_hora = freq_hora_data.get('por_hora', {})

        return {
            'top': top_items,
            'por_hora': por_hora,
            'ultimo': {
                'fecha': ultimo_fecha,
                'hora': ultimo_hora,
                'num': ultimo_num,
                'animal': ultimo_animal
            }
        }

    # ==================== MODELO HÍBRIDO CON BACKOFF ====================

    def _construir_modelo_hibrido(self, datos):
        """Construye las estructuras de conteo para el modelo híbrido.
        Retorna diccionario con las 4 tablas de frecuencias."""
        df = datos.copy()
        if len(df) < 20:
            return None

        # Normalizar hora
        df['Solo_hora_norm'] = df['Solo_hora'].apply(self._norm_hora)
        df['Dia_Semana'] = pd.to_datetime(df['Fecha'].astype(str)).dt.dayofweek  # 0=Lun ... 6=Dom

        # 1. Frecuencia global: {num: count}
        freq_global = df['Num_Int'].value_counts().to_dict()

        # 2. Frecuencia por hora: {hora: {num: count}}
        freq_hora = {}
        for hora, grupo in df.groupby('Solo_hora_norm'):
            freq_hora[hora] = grupo['Num_Int'].value_counts().to_dict()

        # 3. Frecuencia por día: {dia: {num: count}}
        freq_dia = {}
        for dia, grupo in df.groupby('Dia_Semana'):
            freq_dia[dia] = grupo['Num_Int'].value_counts().to_dict()

        # 4. Frecuencia previo + hora: {previo: {hora: {num: count}}}
        freq_prev_hora = {}
        for i in range(1, len(df)):
            if df.iloc[i-1]['Fecha'] == df.iloc[i]['Fecha']:
                previo = int(df.iloc[i-1]['Num_Int'])
                actual = int(df.iloc[i]['Num_Int'])
                hora = df.iloc[i]['Solo_hora_norm']
                if previo not in freq_prev_hora:
                    freq_prev_hora[previo] = {}
                if hora not in freq_prev_hora[previo]:
                    freq_prev_hora[previo][hora] = {}
                freq_prev_hora[previo][hora][actual] = freq_prev_hora[previo][hora].get(actual, 0) + 1

        # 5. Previo + hora + día: {previo: {hora: {dia: {num: count}}}}
        freq_prev_hora_dia = {}
        for i in range(1, len(df)):
            if df.iloc[i-1]['Fecha'] == df.iloc[i]['Fecha']:
                previo = int(df.iloc[i-1]['Num_Int'])
                actual = int(df.iloc[i]['Num_Int'])
                hora = df.iloc[i]['Solo_hora_norm']
                dia = int(df.iloc[i]['Dia_Semana'])
                if previo not in freq_prev_hora_dia:
                    freq_prev_hora_dia[previo] = {}
                if hora not in freq_prev_hora_dia[previo]:
                    freq_prev_hora_dia[previo][hora] = {}
                if dia not in freq_prev_hora_dia[previo][hora]:
                    freq_prev_hora_dia[previo][hora][dia] = {}
                freq_prev_hora_dia[previo][hora][dia][actual] = freq_prev_hora_dia[previo][hora][dia].get(actual, 0) + 1

        return {
            'global': freq_global,
            'hora': freq_hora,
            'dia': freq_dia,
            'prev_hora': freq_prev_hora,
            'prev_hora_dia': freq_prev_hora_dia,
            'total_sorteos': len(df)
        }

    def _guardar_modelo_hibrido(self, modelo, path):
        """Guarda el modelo híbrido en disco (pickle)."""
        import pickle
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(modelo, f)
        self.logger.info(f"Modelo híbrido guardado en {path}")

    def _cargar_modelo_hibrido(self, path):
        """Carga el modelo híbrido desde disco (pickle)."""
        import pickle
        if not os.path.exists(path):
            return None
        with open(path, 'rb') as f:
            modelo = pickle.load(f)
        self.logger.info(f"Modelo híbrido cargado desde {path}")
        return modelo

    def predecir_hibrido(self, datos, top_k=25, animal_previo=None, hora=None, dia=None, modelo_guardado=None, pesos=None):
        """
        Predicción híbrida con backoff jerárquico.
        
        Niveles de backoff (orden de prioridad):
        1. previo + hora + día (máximo contexto)
        2. previo + hora
        3. hora + día
        4. hora
        5. día
        5. global (baseline)
        
        Args:
            datos: DataFrame histórico
            top_k: número de predicciones a retornar
            animal_previo: animal/número previo (si None, usa último sorteo)
            hora: hora objetivo (ej. '7:00 PM') (si None, usa hora último sorteo)
            dia: día de semana 0-6 (si None, usa día último sorteo)
            modelo_guardado: path a modelo pickle (si None, construye on-the-fly)
            pesos: dict con pesos para cada nivel (ej. {'prev_hora_dia': 1.0, 'prev_hora': 0.8, ...})
        
        Returns:
            dict estándar {'top': [...], 'por_hora': {...}, 'ultimo': {...}}
        """
        # Pesos por defecto (ajustables)
        if pesos is None:
            pesos = {
                'prev_hora_dia': 1.0,
                'prev_hora': 0.85,
                'hora_dia': 0.7,
                'hora': 0.55,
                'dia': 0.4,
                'global': 0.25
            }

        # Cargar o construir modelo
        if modelo_guardado and os.path.exists(modelo_guardado):
            modelo = self._cargar_modelo_hibrido(modelo_guardado)
            if modelo is None:
                modelo = self._construir_modelo_hibrido(datos)
        else:
            modelo = self._construir_modelo_hibrido(datos)
        
        if modelo is None:
            return {'top': [], 'por_hora': {}, 'ultimo': {}}

        # Determinar contexto del último sorteo si no se provee
        ultimo = datos.iloc[-1]
        if animal_previo is None:
            animal_previo = int(ultimo['Num_Int'])
        if hora is None:
            hora = self._norm_hora(ultimo['Solo_hora']) if 'Solo_hora' in ultimo else None
        if dia is None:
            dia = int(pd.to_datetime(ultimo['Fecha']).dayofweek) if 'Fecha' in ultimo else None

        # Extraer tablas
        global_counts = modelo.get('global', {})
        hora_counts = modelo.get('hora', {})
        dia_counts = modelo.get('dia', {})
        prev_hora_counts = modelo.get('prev_hora', {})
        prev_hora_dia_counts = modelo.get('prev_hora_dia', {})

        # Acumulador de scores ponderados
        scores = {}

        def _add_scores(source_dict, weight, level_name):
            """Añade scores ponderados de una tabla al acumulador."""
            for num, count in source_dict.items():
                if num not in scores:
                    scores[num] = 0.0
                # Normalizar: count / total * 100 * weight
                total = sum(source_dict.values())
                if total > 0:
                    scores[num] += (count / total * 100) * weight

        # Nivel 1: previo + hora + día (máximo contexto)
        if animal_previo in prev_hora_dia_counts and hora in prev_hora_dia_counts[animal_previo] and dia in prev_hora_dia_counts[animal_previo][hora]:
            _add_scores(prev_hora_dia_counts[animal_previo][hora][dia], pesos['prev_hora_dia'], 'prev_hora_dia')

        # Nivel 2: previo + hora
        if animal_previo in prev_hora_counts and hora in prev_hora_counts[animal_previo]:
            _add_scores(prev_hora_counts[animal_previo][hora], pesos['prev_hora'], 'prev_hora')

        # Nivel 3: hora + día
        if hora in modelo.get('hora_dia', {}) and dia in modelo['hora_dia'][hora]:
            _add_scores(modelo['hora_dia'][hora][dia], pesos['hora_dia'], 'hora_dia')

        # Nivel 4: hora
        if hora in hora_counts:
            _add_scores(hora_counts[hora], pesos['hora'], 'hora')

        # Nivel 5: día
        if dia is not None and dia in modelo.get('dia', {}):
            _add_scores(modelo['dia'][dia], pesos['dia'], 'dia')

        # Nivel 6: global (baseline)
        if global_counts:
            _add_scores(global_counts, pesos['global'], 'global')

        # Ordenar y tomar top_k
        top_sorted = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        
        # Construir top items
        top_items = []
        for i, (num, score) in enumerate(top_sorted, 1):
            top_items.append({
                'rank': i,
                'num': int(num),
                'animal': self.num_int_a_animal.get(int(num), '?'),
                'score': round(score, 2)
            })

        # por_hora: para cada hora, calcular scores usando backoff (sin previo)
        horas_orden = ["8:00 AM", "9:00 AM", "10:00 AM", "11:00 AM",
                       "12:00 PM", "1:00 PM", "2:00 PM", "3:00 PM",
                       "4:00 PM", "5:00 PM", "6:00 PM", "7:00 PM"]
        
        por_hora = {}
        for h in horas_orden:
            h_scores = {}
            # Nivel: hora + día (para ese día de la semana)
            if h in modelo.get('hora_dia', {}) and dia in modelo.get('hora_dia', {}).get(h, {}):
                for num, count in modelo['hora_dia'][h][dia].items():
                    total = sum(modelo['hora_dia'][h][dia].values())
                    if total > 0:
                        h_scores[num] = h_scores.get(num, 0) + (count / total * 100) * 0.7
            # Nivel: hora
            if h in hora_counts:
                total = sum(hora_counts[h].values())
                for num, count in hora_counts[h].items():
                    h_scores[num] = h_scores.get(num, 0) + (count / total * 100) * 0.55
            # Nivel: día
            if dia is not None and dia in modelo.get('dia', {}):
                total = sum(modelo['dia'][dia].values())
                for num, count in modelo['dia'][dia].items():
                    h_scores[num] = h_scores.get(num, 0) + (count / total * 100) * 0.4
            # Nivel: global
            total_global = sum(global_counts.values()) if global_counts else 1
            for num, count in global_counts.items():
                h_scores[num] = h_scores.get(num, 0) + (count / total_global * 100) * 0.25

            h_sorted = sorted(h_scores.items(), key=lambda x: -x[1])[:38]
            por_hora[h] = [
                {'rank': i, 'num': int(n), 'animal': self.num_int_a_animal.get(int(n), '?'), 'score': round(s, 2)}
                for i, (n, s) in enumerate(h_sorted, 1)
            ]

        # Info último sorteo
        ultimo = datos.iloc[-1]
        ultimo_num = int(ultimo['Num_Int'])
        ultimo_animal = self.num_int_a_animal.get(ultimo_num, '?')
        ultimo_hora = self._norm_hora(ultimo['Solo_hora']) if 'Solo_hora' in ultimo else None
        ultimo_fecha = pd.to_datetime(ultimo['Fecha']).strftime('%d/%m/%Y') if 'Fecha' in ultimo else ''

        return {
            'top': top_items,
            'por_hora': por_hora,
            'ultimo': {
                'fecha': pd.to_datetime(datos.iloc[-1]['Fecha']).strftime('%d/%m/%Y') if 'Fecha' in datos.iloc[-1] else '',
                'hora': self._norm_hora(datos.iloc[-1]['Solo_hora']) if 'Solo_hora' in datos.iloc[-1] else '',
                'num': int(datos.iloc[-1]['Num_Int']),
                'animal': self.num_int_a_animal.get(int(datos.iloc[-1]['Num_Int']), '?')
            }
        }

    def prediccion_markov_hora(self, datos):
        # Return structured prediction data (no printing) so callers can render as needed.
        return self.generar_prediccion_markov(datos)

    def validar_modelo_markov(self, datos, porcentaje_entrenamiento=0.8, top_k=5):
        print(f"\nValidacion Cruzada del Modelo de Markov (TOP-{top_k})")
        total_sorteos = len(datos)
        corte = int(total_sorteos * porcentaje_entrenamiento)
        df_entrenamiento = datos.iloc[:corte].copy()
        df_prueba = datos.iloc[corte:].copy()
        print(f"Total de sorteos: {total_sorteos}")
        print(f"Sorteos de Entrenamiento ({porcentaje_entrenamiento*100:.0f}%): {len(df_entrenamiento)}")
        print(f"Sorteos de Prueba ({100-porcentaje_entrenamiento*100:.0f}%): {len(df_prueba)}")
        if len(df_prueba) < 2:
            print("Error: No hay suficientes datos para la prueba.")
            return
        print("\nEntrenando la Matriz con los datos historicos...")
        matriz_entrenada = self.generar_matriz_probabilidad(df_entrenamiento)
        aciertos_top_k = 0
        predicciones_totales = 0
        for i in range(len(df_prueba) - 1):
            if df_prueba.iloc[i]['Fecha'] != df_prueba.iloc[i + 1]['Fecha']:
                continue
            num_actual = df_prueba.iloc[i]['Num_Int']
            num_siguiente_real = df_prueba.iloc[i + 1]['Num_Int']
            if num_actual in matriz_entrenada.index:
                predicciones_totales += 1
                fila_prediccion = matriz_entrenada.loc[num_actual].sort_values(ascending=False)
                top_k_predichos = fila_prediccion.head(top_k).index.tolist()
                if num_siguiente_real in top_k_predichos:
                    aciertos_top_k += 1
        if predicciones_totales > 0:
            precision_top_k = (aciertos_top_k / predicciones_totales) * 100
            num_clases = len(matriz_entrenada.columns)
            probabilidad_azar = (top_k / num_clases) * 100
            print("\nResultados de la Precision (Validacion)")
            print(f"Predicciones realizadas: {predicciones_totales}")
            print(f"Aciertos del Modelo (Top-{top_k}): {aciertos_top_k}")
            print(f"Precision TOP-{top_k} del Modelo: {precision_top_k:.2f}%")
            print(f"\nNota: La precision esperada al azar ({top_k}/{num_clases}) es de {probabilidad_azar:.2f}%")
            if precision_top_k > probabilidad_azar + 5:
                print("Resultado: El modelo es significativamente mejor que el azar para el TOP-5!")
            elif precision_top_k > probabilidad_azar:
                print("Resultado: El modelo tiene un rendimiento ligeramente superior al azar para el TOP-5.")
            else:
                print("Resultado: El rendimiento esta cerca o por debajo del azar.")
        else:
            print("No se pudieron realizar predicciones validas en el conjunto de prueba.")

    def generar_prediccion_markov(self, datos, top_k=25):
        """Genera la predicción Markov+Hora en estructura de datos.

        Retorna un dict con claves:
          - 'top': lista de items {rank,num,animal,score,markov,hora_pct}
          - 'por_hora': OrderedDict hora->lista de {num,animal,score}
          - 'ultimo': {num,animal,hora}
        """
        df = datos.copy()
        trans_prob, trans_total = self._transiciones_markov(df)
        hora_freq = self._frecuencias_hora(df, 'Solo_hora')
        ultimo = df.iloc[-1]
        ultimo_num = int(ultimo['Num_Int']) if 'Num_Int' in ultimo else None
        ultimo_animal = self.num_int_a_animal.get(ultimo_num, "?")
        ultimo_hora = ultimo['Solo_hora'] if 'Solo_hora' in ultimo else None

        # Determinar hora objetivo: siguiente hora programada
        proxima_hora = self._proxima_hora_programada(ultimo_hora) if ultimo_hora else "8:00 AM"

        # prepare scored list
        scored = []
        for (prev_n, n), mp in trans_prob.items():
            if prev_n == ultimo_num:
                hp = hora_freq.get(proxima_hora, {}).get(n, 0)
                scored.append((mp + hp, mp, hp, n))
        scored.sort(reverse=True)

        top = []
        for i, (sc, mp, hp, n) in enumerate(scored[:top_k], 1):
            a = self.num_int_a_animal.get(n, "?")
            top.append({
                'rank': i,
                'num': n,
                'animal': a,
                'score': round(sc, 1),
                'markov': round(mp, 1),
                'hora_pct': round(hp, 1),
            })

        # hours of interest (08:00 AM .. 07:00 PM)
        horas = ["8:00 AM", "9:00 AM", "10:00 AM", "11:00 AM",
                 "12:00 PM", "1:00 PM", "2:00 PM", "3:00 PM",
                 "4:00 PM", "5:00 PM", "6:00 PM", "7:00 PM"]

        por_hora = {}

        for hora in horas:
            h_scored = []
            for n in range(38):
                mp = trans_prob.get((ultimo_num, n), 0)
                hp = hora_freq.get(hora, {}).get(n, 0)
                h_scored.append((mp + hp, n))
            h_scored.sort(reverse=True)
            lista = []
            for s, n in h_scored[:top_k]:
                lista.append({'num': n, 'animal': self.num_int_a_animal.get(n, '?'), 'score': round(s, 1)})
            por_hora[hora] = lista

        return {'top': top, 'por_hora': por_hora, 'ultimo': {'fecha': pd.to_datetime(ultimo['Fecha']).strftime('%d/%m/%Y') if 'Fecha' in ultimo else '', 'num': ultimo_num, 'animal': ultimo_animal, 'hora': ultimo_hora}}

    def _proxima_hora_programada(self, ultima_hora_str):
        """Devuelve la siguiente hora programada después de la dada.
        Horarios: 8:00 AM → 7:00 PM. Si es 7:00 PM, retorna 8:00 AM (día siguiente)."""
        horas = ["8:00 AM", "9:00 AM", "10:00 AM", "11:00 AM",
                 "12:00 PM", "1:00 PM", "2:00 PM", "3:00 PM",
                 "4:00 PM", "5:00 PM", "6:00 PM", "7:00 PM"]
        ultima = self._norm_hora(ultima_hora_str)
        try:
            idx = horas.index(ultima)
            return horas[(idx + 1) % len(horas)]
        except ValueError:
            return horas[0]

    def get_matriz_markov_por_hora(self, datos):
        """
        Retorna dict {hora: { (prev, next): prob }} con 12 matrices.
        Cada matriz: P(animal_en_hora | animal_anterior) donde el animal anterior 
        puede ser de cualquier hora anterior en el mismo día.
        Optimizado: single pass through data + caching.
        """
        # Check cache
        cache_key = id(datos)  # Simple cache key based on object identity
        if self._matriz_hora_cache is not None and self._matriz_hora_cache_key == cache_key:
            return self._matriz_hora_cache

        df = datos.copy()
        df['Solo_hora_norm'] = df['Solo_hora'].apply(self._norm_hora)
        df = df.sort_values('Timestamp')

        horas_orden = ["8:00 AM", "9:00 AM", "10:00 AM", "11:00 AM",
                       "12:00 PM", "1:00 PM", "2:00 PM", "3:00 PM",
                       "4:00 PM", "5:00 PM", "6:00 PM", "7:00 PM"]
        hora_to_idx = {h: i for i, h in enumerate(horas_orden)}

        # Initialize counters for each hour
        trans_counts = {h: {} for h in horas_orden}
        trans_totals = {h: {} for h in horas_orden}

        # Single pass through all days
        for fecha, grupo_dia in df.groupby('Fecha'):
            grupo_dia = grupo_dia.sort_values('Timestamp')
            # Get hour index for each row
            horas_dia = [hora_to_idx.get(h, -1) for h in grupo_dia['Solo_hora_norm']]
            
            for i in range(1, len(grupo_dia)):
                h_curr = horas_dia[i]
                h_prev = horas_dia[i-1]
                
                if h_curr == -1 or h_prev == -1:
                    continue
                if h_curr <= h_prev:
                    continue  # Only forward transitions in time
                
                hora_actual = horas_orden[h_curr]
                prev = int(grupo_dia.iloc[i-1]['Num_Int'])
                nxt = int(grupo_dia.iloc[i]['Num_Int'])
                
                trans_counts[hora_actual][(prev, nxt)] = trans_counts[hora_actual].get((prev, nxt), 0) + 1
                trans_totals[hora_actual][prev] = trans_totals[hora_actual].get(prev, 0) + 1

        # Build matrices
        matrices = {}
        for hora in horas_orden:
            trans_prob = {}
            for (p, n), cnt in trans_counts[hora].items():
                trans_prob[(p, n)] = cnt / trans_totals[hora][p] * 100
            matrices[hora] = (trans_prob, trans_totals[hora])

        # Store in cache
        self._matriz_hora_cache = matrices
        self._matriz_hora_cache_key = cache_key
        return matrices

    def generar_prediccion_markov_hora(self, datos, top_k=25, hora_objetivo=None):
        """
        Markov × Hora REAL: usa matriz de transición de la hora objetivo.
        
        Retorna dict con 'top', 'por_hora', 'ultimo'.
        """
        df = datos.copy()
        df['Solo_hora_norm'] = df['Solo_hora'].apply(self._norm_hora)
        df = df.sort_values('Timestamp')  # IMPORTANT: sort by timestamp first

        # Obtener matrices por hora (con cache)
        matrices = self.get_matriz_markov_por_hora(datos)

        # Precompute global matrix once for fallback
        trans_prob_global, trans_total_global = self._transiciones_markov(datos)

        # Determinar hora objetivo (próxima programada por defecto)
        if hora_objetivo is None:
            ultimo = df.iloc[-1]
            ultima_hora = self._norm_hora(ultimo['Solo_hora']) if 'Solo_hora' in ultimo else None
            hora_objetivo = self._proxima_hora_programada(ultima_hora) if ultima_hora else "8:00 AM"

        # Obtener matriz de la hora objetivo
        trans_prob, trans_total = matrices.get(hora_objetivo, ({}, {}))

        # Último sorteo
        ultimo = df.iloc[-1]
        ultimo_num = int(ultimo['Num_Int'])
        ultimo_animal = self.num_int_a_animal.get(ultimo_num, '?')
        ultimo_fecha = pd.to_datetime(ultimo['Fecha']).strftime('%d/%m/%Y') if 'Fecha' in ultimo else ''

        # Scores basados SOLO en transiciones de esa hora
        scores = {}
        if ultimo_num in trans_total and trans_total[ultimo_num] > 0:
            for n in range(38):
                p = trans_prob.get((ultimo_num, n), 0)
                if p > 0:
                    scores[n] = p

        # Si no hay datos en esa hora, backoff a matriz global
        if not scores and ultimo_num in trans_total_global and trans_total_global[ultimo_num] > 0:
            for n in range(38):
                p = trans_prob_global.get((ultimo_num, n), 0)
                if p > 0:
                    scores[n] = p

        # Top items
        top_items = []
        for i, (n, score) in enumerate(sorted(scores.items(), key=lambda x: -x[1])[:top_k], 1):
            top_items.append({'rank': i, 'num': n, 'animal': self.num_int_a_animal.get(n, '?'), 'score': round(score, 2)})

        # por_hora: para cada hora, calcular top usando su matriz
        horas_orden = ["8:00 AM", "9:00 AM", "10:00 AM", "11:00 AM",
                       "12:00 PM", "1:00 PM", "2:00 PM", "3:00 PM",
                       "4:00 PM", "5:00 PM", "6:00 PM", "7:00 PM"]

        por_hora = {}
        for h in horas_orden:
            t_prob, t_total = matrices.get(h, ({}, {}))
            h_scores = {}
            if ultimo_num in t_total and t_total[ultimo_num] > 0:
                for n in range(38):
                    p = t_prob.get((ultimo_num, n), 0)
                    if p > 0:
                        h_scores[n] = p
            # Backoff a global si vacío (usar matriz global precomputada)
            if not h_scores and ultimo_num in trans_total_global and trans_total_global[ultimo_num] > 0:
                for n in range(38):
                    p = trans_prob_global.get((ultimo_num, n), 0)
                    if p > 0:
                        h_scores[n] = p

            h_sorted = sorted(h_scores.items(), key=lambda x: -x[1])[:38]
            por_hora[h] = [
                {'rank': i, 'num': n, 'animal': self.num_int_a_animal.get(n, '?'), 'score': round(s, 2)}
                for i, (n, s) in enumerate(h_sorted, 1)
            ]

        return {
            'top': top_items,
            'por_hora': por_hora,
            'ultimo': {
                'fecha': pd.to_datetime(datos.iloc[-1]['Fecha']).strftime('%d/%m/%Y'),
                'hora': self._norm_hora(datos.iloc[-1]['Solo_hora']),
                'num': int(datos.iloc[-1]['Num_Int']),
                'animal': self.num_int_a_animal.get(int(datos.iloc[-1]['Num_Int']), '?')
            }
        }

    def _get_accuracy_top_k(self, datos, top_k=25, counts=None, totals=None):
        """Calcula accuracy de Markov Top-K en todo el dataset.
        Si se pasan counts/totals precomputados, los reusa (más rápido para permutaciones)."""
        if len(datos) < 10:
            return 0.0
        if counts is None or totals is None:
            trans_prob, trans_total = self._transiciones_markov(datos)
        else:
            trans_prob = {}
            for prev, followers in counts.items():
                for cur, cnt in followers.items():
                    trans_prob[(prev, cur)] = cnt / totals[prev] * 100
            trans_total = totals
        hits = 0
        total = 0
        for i in range(1, len(datos)):
            if datos.iloc[i-1]['Fecha'] == datos.iloc[i]['Fecha']:
                prev_num = int(datos.iloc[i-1]['Num_Int'])
                real_num = int(datos.iloc[i]['Num_Int'])
                if prev_num in trans_total:
                    scores = [(n, trans_prob.get((prev_num, n), 0)) for n in range(38)]
                    scores.sort(key=lambda x: -x[1])
                    top_k_nums = [n for n, _ in scores[:top_k]]
                    if real_num in top_k_nums:
                        hits += 1
                    total += 1
        return hits / total if total > 0 else 0.0

    def prediccion_por_hora_especifica(self, datos):
        print("\nPrediccion Historica por Hora Especifica")
        while True:
            hora_str = input("Ingresa la hora del sorteo (ej: 11:00 AM o 14:00): ").strip()
            try:
                hora_dt = pd.to_datetime(hora_str, format='%H:%M', errors='coerce')
                if pd.isna(hora_dt):
                    hora_dt = pd.to_datetime(hora_str, format='%I:%M %p', errors='coerce')
                if pd.isna(hora_dt):
                    raise ValueError
                solo_hora_buscada = hora_dt.strftime('%I:%M %p')
                break
            except ValueError:
                print("Error: Formato de hora invalido.")
        df_filtrado = datos[datos['Solo_hora'] == solo_hora_buscada].copy()
        if df_filtrado.empty:
            print(f"\nNo se encontraron datos historicos para la hora: {solo_hora_buscada}.")
            return
        frecuencia_num = df_filtrado['Num_Int'].value_counts().reset_index()
        frecuencia_num.columns = ['Num_Int', 'Conteo']
        total_sorteos_hora = len(df_filtrado)
        frecuencia_num['Probabilidad'] = (frecuencia_num['Conteo'] / total_sorteos_hora) * 100
        prediccion_maxima = frecuencia_num.iloc[0]
        mejor_animal = self.num_int_a_animal.get(int(prediccion_maxima['Num_Int']), "?")
        print(f"\nResultados para la hora: {solo_hora_buscada} (Historico)")
        print(f"Total de sorteos historicos analizados: {total_sorteos_hora}")
        print("-" * 50)
        print(f"Numero con mayor probabilidad: {int(prediccion_maxima['Num_Int']):2d} ({mejor_animal})")
        print(f"   Probabilidad: {prediccion_maxima['Probabilidad']:.2f}%")
        print(f"   Veces que salio: {prediccion_maxima['Conteo']}")
        print("-" * 50)
        print("\nTop 10 numeros en esta hora:")
        for _, r in frecuencia_num.head(25).iterrows():
            a = self.num_int_a_animal.get(int(r['Num_Int']), "?")
            print(f"   {int(r['Num_Int']):2d} ({a:<12}) - {r['Probabilidad']:.2f}%")

    def agregar_datos_al_excel(self, datos_df):
        nombre_archivo = self.config['excel_file']
        print("\nIngreso de Nuevo Sorteo")
        while True:
            hora_str = input("Ingresa la hora del sorteo (ej: 09:00 AM o 14:00): ").strip()
            try:
                hora_dt = pd.to_datetime(hora_str, format='%H:%M', errors='coerce')
                if pd.isna(hora_dt):
                    hora_dt = pd.to_datetime(hora_str, format='%I:%M %p', errors='coerce')
                if pd.isna(hora_dt):
                    raise ValueError
                hora_final = hora_dt.strftime('%H:%M')
                solo_hora_final = hora_dt.strftime('%I:%M %p')
                break
            except ValueError:
                print("Formato de hora invalido.")
        while True:
            try:
                num_str = input("Ingresa el Num_Int (0-37, ej: 27): ").strip()
                num_int = int(num_str)
                if num_int not in range(38):
                    raise ValueError
                animal = self.num_int_a_animal.get(num_int, "")
                if not animal:
                    print("Numero sin animal asignado")
                    continue
                numero_ext = int(datos_df[datos_df['Num_Int']==num_int]['Numero'].iloc[0]) if num_int in datos_df['Num_Int'].values else num_int
                break
            except ValueError:
                print("Numero invalido (0-37).")
        fecha_hoy = date.today()
        timestamp = pd.to_datetime(f"{fecha_hoy} {hora_final}")
        nueva_fila = pd.DataFrame([{
            'Fecha': fecha_hoy,
            'Hora': hora_final,
            'Animal': animal,
            'Numero': numero_ext,
            'Num_Int': num_int,
            'Timestamp': timestamp,
            'Solo_hora': solo_hora_final
        }])
        datos_df = pd.concat([datos_df, nueva_fila], ignore_index=True)
        try:
            datos_df[['Fecha', 'Hora', 'Animal', 'Numero']].to_excel(nombre_archivo, index=False)
            print(f"\nSorteo agregado: Num_Int={num_int} ({animal}), Hora={solo_hora_final}")
            return datos_df
        except Exception as e:
            print(f"\nError al guardar: {e}")
            return datos_df

    def evaluacion_estrategia_solo_manana(self, datos, hora_corte='13:00:00'):
        print(f"\nEVALUACION ESTRATEGIA SOLO MANANA (Hasta {hora_corte})")
        horas_manana = ['08:00:00', '09:00:00', '10:00:00', '11:00:00', '12:00:00', '13:00:00']
        datos_manana = datos[datos['Hora'].isin(horas_manana)].copy()
        frecuencia_manana = datos_manana.groupby('Hora')['Num_Int'].value_counts(normalize=True).mul(100).rename('Probabilidad').reset_index()
        top_10_map_manana = {}
        for hora_24h in frecuencia_manana['Hora'].unique():
            top_10_lista = frecuencia_manana[frecuencia_manana['Hora'] == hora_24h].head(25)['Num_Int'].tolist()
            top_10_map_manana[hora_24h] = top_10_lista
        print(f"Matriz de frecuencia generada para {len(top_10_map_manana)} horas de manana")
        APUESTA_POR_HORA = 500.0
        GANANCIA_POR_ACIERTO = 150.0
        horas_a_jugar = [h for h in horas_manana if h <= hora_corte]
        total_horas = len(horas_a_jugar)
        GASTO_DIARIO = total_horas * APUESTA_POR_HORA
        datos['Fecha'] = pd.to_datetime(datos['Timestamp']).dt.date
        resultados_simulacion = []
        for fecha, df_dia in datos.groupby('Fecha'):
            aciertos_totales = 0
            gasto_dia = 0
            ganancia_bruta_dia = 0
            df_manana_jugar = df_dia[df_dia['Hora'].isin(horas_a_jugar)].copy()
            for _, row in df_manana_jugar.iterrows():
                hora_filtro = row['Hora']
                num_salio = row['Num_Int']
                if hora_filtro in top_10_map_manana and num_salio in top_10_map_manana[hora_filtro]:
                    aciertos_totales += 1
            gasto_dia = GASTO_DIARIO
            ganancia_bruta_dia = aciertos_totales * GANANCIA_POR_ACIERTO
            resultados_simulacion.append({
                'Fecha': fecha,
                'Horas_Jugadas': total_horas,
                'Aciertos_Manana': aciertos_totales,
                'Gasto': gasto_dia,
                'Ganancia_Bruta': ganancia_bruta_dia,
                'Ganancia_Neta': ganancia_bruta_dia - gasto_dia
            })
        df_resultados = pd.DataFrame(resultados_simulacion)
        dias_completos = df_resultados[df_resultados['Aciertos_Manana'].notna()]
        total_dias = len(dias_completos)
        gasto_total = df_resultados['Gasto'].sum()
        ganancia_bruta_total = df_resultados['Ganancia_Bruta'].sum()
        ganancia_neta_total = df_resultados['Ganancia_Neta'].sum()
        aciertos_promedio = df_resultados['Aciertos_Manana'].mean()
        print("\n" + "="*70)
        print(f"     RESUMEN ESTRATEGIA SOLO MANANA (Hasta {hora_corte})")
        print("="*70)
        print(f"Dias Analizados: {total_dias}")
        print(f"Horas jugadas por dia: {total_horas} ({', '.join(horas_a_jugar)})")
        print(f"Aciertos promedio por dia: {aciertos_promedio:.2f}")
        print("-" * 70)
        print(f"Gasto Total: {gasto_total:,.2f} Bs")
        print(f"Ganancia Bruta Total: {ganancia_bruta_total:,.2f} Bs")
        print(f"GANANCIA/PERDIDA NETA TOTAL: {ganancia_neta_total:,.2f} Bs")
        print("-" * 70)
        if gasto_total > 0:
            roi = (ganancia_neta_total / gasto_total) * 100
            print(f"Retorno de la Inversion (ROI): {roi:,.2f}%")
        if ganancia_neta_total > 0:
            print(f"\nLa estrategia SOLO MANANA genero ganancias!")
            print(f"Ganancia promedio por dia: {ganancia_neta_total/total_dias:,.2f} Bs")
        elif ganancia_neta_total < 0:
            print(f"\nLa estrategia genero perdidas.")
            print(f"Perdida promedio por dia: {ganancia_neta_total/total_dias:,.2f} Bs")
        else:
            print("\nResultado: Punto de Equilibrio.")
        print(f"\nDISTRIBUCION DE ACIERTOS POR DIA:")
        distribucion = df_resultados['Aciertos_Manana'].value_counts().sort_index()
        for aciertos, conteo in distribucion.items():
            porcentaje = (conteo / total_dias) * 100
            print(f"   * {aciertos} aciertos: {conteo} dias ({porcentaje:.1f}%)")
        return df_resultados

    def evaluacion_estrategia_filtrada(self, datos, filtro_ganancia=True):
        print("\nEvaluacion Estrategia DINAMICA FILTRADA")
        print("DEBUG - Columnas en datos de entrada:", list(datos.columns))
        print("DEBUG - Primeras filas:")
        print(datos[['Timestamp', 'Hora', 'Num_Int']].head(3) if 'Timestamp' in datos.columns else "No hay Timestamp")
        try:
            frecuencia_completa = datos.groupby('Hora')['Num_Int'].value_counts(normalize=True).mul(100).rename('Probabilidad').reset_index()
            print(f"Matriz de frecuencia calculada: {len(frecuencia_completa)} registros")
        except Exception as e:
            print(f"Error calculando frecuencia: {e}")
            return None
        top_10_map = {}
        horas_con_datos = frecuencia_completa['Hora'].unique()
        print(f"Horas con datos: {sorted(horas_con_datos)}")
        for hora_24h in horas_con_datos:
            top_10_lista = frecuencia_completa[frecuencia_completa['Hora'] == hora_24h].head(25)['Num_Int'].tolist()
            top_10_map[hora_24h] = top_10_lista
        print(f"Top-25 map creado: {len(top_10_map)} horas")
        HORAS_MANANA = ['08:00:00', '09:00:00', '10:00:00', '11:00:00', '12:00:00', '13:00:00']
        HORAS_TARDE = ['14:00:00', '15:00:00', '16:00:00', '17:00:00', '18:00:00', '19:00:00']
        GASTO_TARDE = 3000.0
        GANANCIA_POR_ACIERTO = 1500.0
        if 'Fecha' not in datos.columns:
            if 'Timestamp' in datos.columns:
                datos['Fecha'] = pd.to_datetime(datos['Timestamp']).dt.date
                print("Columna Fecha creada desde Timestamp")
            else:
                print("ERROR: No hay columna Timestamp ni Fecha")
                return None
        fechas_unicas = datos['Fecha'].nunique()
        print(f"Fechas unicas encontradas: {fechas_unicas}")
        resultados_simulacion = []
        dias_procesados = 0
        for fecha, df_dia in datos.groupby('Fecha'):
            dias_procesados += 1
            print(f"Procesando dia {dias_procesados}: {fecha} - {len(df_dia)} registros")
            aciertos_manana = 0
            df_manana = df_dia[df_dia['Hora'].isin(HORAS_MANANA)].copy()
            print(f"   - Registros en manana: {len(df_manana)}")
            for _, row in df_manana.iterrows():
                hora_filtro = row['Hora']
                num_salio = row['Num_Int']
                if hora_filtro in top_10_map and num_salio in top_10_map[hora_filtro]:
                    aciertos_manana += 1
            print(f"   - Aciertos en manana: {aciertos_manana}")
            jugar_tarde = (aciertos_manana <= 1)
            aciertos_tarde = 0
            ganancia_bruta_tarde = 0
            gasto_tarde = 0
            df_tarde = df_dia[df_dia['Hora'].isin(HORAS_TARDE)].copy()
            print(f"   - Registros en tarde: {len(df_tarde)}")
            if jugar_tarde:
                gasto_tarde = GASTO_TARDE
                for _, row in df_tarde.iterrows():
                    hora_filtro = row['Hora']
                    num_salio = row['Num_Int']
                    if hora_filtro in top_10_map and num_salio in top_10_map[hora_filtro]:
                        aciertos_tarde += 1
                ganancia_bruta_tarde = aciertos_tarde * GANANCIA_POR_ACIERTO
                print(f"   - Aciertos en tarde: {aciertos_tarde}")
            ganancia_neta = ganancia_bruta_tarde - gasto_tarde
            resultados_simulacion.append({
                'Fecha': fecha,
                'Aciertos_Manana': aciertos_manana,
                'Jugar_Tarde': 'SI' if jugar_tarde else 'NO',
                'Aciertos_Tarde': aciertos_tarde,
                'Gasto': gasto_tarde,
                'Ganancia_Bruta': ganancia_bruta_tarde,
                'Ganancia_Neta': ganancia_neta
            })
        print(f"Dias procesados: {dias_procesados}")
        print(f"Resultados en simulacion: {len(resultados_simulacion)}")
        if len(resultados_simulacion) == 0:
            print("ERROR: No se crearon resultados. Posibles causas:")
            print("   - No hay datos en las horas especificadas")
            print("   - Problema con las columnas Hora o Fecha")
            return None
        df_resultados = pd.DataFrame(resultados_simulacion)
        print("Columnas creadas en resultados:", list(df_resultados.columns))
        print("Primeras filas de resultados:")
        print(df_resultados.head(3))
        if filtro_ganancia:
            if 'Jugar_Tarde' not in df_resultados.columns or 'Ganancia_Neta' not in df_resultados.columns:
                print("ERROR: Columnas necesarias no se crearon correctamente")
                print("Columnas disponibles:", list(df_resultados.columns))
                return None
            df_filtrado = df_resultados[
                (df_resultados['Jugar_Tarde'] == 'SI') &
                (df_resultados['Ganancia_Neta'] > 0)
            ].copy()
            print(f"FILTRO APLICADO: Solo dias con GANANCIA NETA POSITIVA")
            print(f"   - Dias antes del filtro: {len(df_resultados)}")
            print(f"   - Dias despues del filtro: {len(df_filtrado)}")
        else:
            if 'Jugar_Tarde' not in df_resultados.columns:
                print("ERROR: Columna 'Jugar_Tarde' no encontrada")
                return None
            df_filtrado = df_resultados[df_resultados['Jugar_Tarde'] == 'SI'].copy()
        if len(df_filtrado) == 0:
            print("No hay dias que cumplan los criterios de filtrado")
            return None
        total_dias_jugados = len(df_filtrado)
        gasto_total = df_filtrado['Gasto'].sum()
        ganancia_bruta_total = df_filtrado['Ganancia_Bruta'].sum()
        ganancia_neta_total = df_filtrado['Ganancia_Neta'].sum()
        print("\n" + "="*70)
        print("        RESUMEN ESTRATEGIA FILTRADA")
        print("="*70)
        print(f"Dias Completos Analizados: {len(df_resultados)}")
        print(f"Dias Jugados (con regla 0 o 1 acierto manana): {len(df_resultados[df_resultados['Jugar_Tarde'] == 'SI'])}")
        print(f"Dias FILTRADOS con Ganancia: {total_dias_jugados}")
        print("-" * 70)
        print(f"Gasto Total: {gasto_total:,.2f} Bs")
        print(f"Ganancia Bruta Total: {ganancia_bruta_total:,.2f} Bs")
        print(f"GANANCIA NETA TOTAL: {ganancia_neta_total:,.2f} Bs")
        print("-" * 70)
        if gasto_total > 0:
            roi = (ganancia_neta_total / gasto_total) * 100
            print(f"Retorno de la Inversion (ROI): {roi:,.2f}%")
        if total_dias_jugados > 0:
            print(f"\nDISTRIBUCION DE RESULTADOS:")
            distribucion = df_filtrado['Ganancia_Neta'].value_counts().sort_index(ascending=False)
            for ganancia, conteo in distribucion.items():
                porcentaje = (conteo / total_dias_jugados) * 100
                print(f"   * {ganancia:+,.0f} Bs: {conteo} dias ({porcentaje:.1f}%)")
        dias_con_perdida = len(df_resultados[
            (df_resultados['Jugar_Tarde'] == 'SI') &
            (df_resultados['Ganancia_Neta'] < 0)
        ])
        print(f"\nDias eliminados con perdida: {dias_con_perdida}")
        if len(df_filtrado) > 0:
            print(f"\nTOP 5 MEJORES DIAS (con filtro):")
            top_5 = df_filtrado.nlargest(5, 'Ganancia_Neta')[['Fecha', 'Aciertos_Manana', 'Aciertos_Tarde', 'Ganancia_Neta']]
            print(top_5.to_string(index=False))
        return df_filtrado

    def analisis_estadistico_avanzado(self, datos):
        print("\nANALISIS ESTADISTICO AVANZADO")
        print("DIAGNOSTICO COMPLETO:")
        print(f"   * Total de registros en datos: {len(datos)}")
        print(f"   * Columnas disponibles: {list(datos.columns)}")
        if len(datos) == 0:
            print("ERROR: El DataFrame esta completamente vacio")
            return None
        columnas_criticas = ['Timestamp', 'Hora', 'Num_Int']
        for col in columnas_criticas:
            if col not in datos.columns:
                print(f"ERROR: Columna critica '{col}' no encontrada")
                return None
        print(f"Valores en columnas criticas:")
        print(f"   * Timestamp: {datos['Timestamp'].notna().sum()} valores no nulos")
        print(f"   * Hora: {datos['Hora'].notna().sum()} valores no nulos")
        print(f"   * Num_Int: {datos['Num_Int'].notna().sum()} valores no nulos")
        print(f"Primeras 3 filas REALES:")
        print(datos[['Timestamp', 'Hora', 'Num_Int']].head(3))
        print(f"Valores unicos en Hora: {sorted(datos['Hora'].unique())[:10]}")
        try:
            frecuencia_completa = datos.groupby('Hora')['Num_Int'].value_counts(normalize=True).mul(100).rename('Probabilidad').reset_index()
            print(f"Matriz de frecuencia: {len(frecuencia_completa)} registros")
            if len(frecuencia_completa) == 0:
                print("La matriz de frecuencia esta vacia - revisar formato de Hora y Num_Int")
                return None
            top_10_map = {}
            horas_con_datos = frecuencia_completa['Hora'].unique()
            print(f"Horas con datos en frecuencia: {sorted(horas_con_datos)}")
            for hora_24h in horas_con_datos:
                top_10_lista = frecuencia_completa[frecuencia_completa['Hora'] == hora_24h].head(25)['Num_Int'].tolist()
                top_10_map[hora_24h] = top_10_lista
            HORAS_MANANA = ['08:00:00', '09:00:00', '10:00:00', '11:00:00', '12:00:00', '13:00:00']
            HORAS_TARDE = ['14:00:00', '15:00:00', '16:00:00', '17:00:00', '18:00:00', '19:00:00']
            GASTO_TARDE = 1200.0
            GANANCIA_POR_ACIERTO = 600.0
            datos['Fecha'] = pd.to_datetime(datos['Timestamp']).dt.date
            datos['Dia_Semana'] = datos['Timestamp'].dt.day_name()
            datos['Mes'] = datos['Timestamp'].dt.month
            datos['Dia_Mes'] = datos['Timestamp'].dt.day
            print(f"Fechas unicas despues de procesar: {datos['Fecha'].nunique()}")
            resultados = []
            dias_procesados = 0
            for fecha, df_dia in datos.groupby('Fecha'):
                dias_procesados += 1
                aciertos_manana = 0
                df_manana = df_dia[df_dia['Hora'].isin(HORAS_MANANA)]
                for _, row in df_manana.iterrows():
                    hora_filtro = row['Hora']
                    num_salio = int(row['Num_Int'])
                    if hora_filtro in top_10_map and num_salio in top_10_map[hora_filtro]:
                        aciertos_manana += 1
                jugar_tarde = (aciertos_manana <= 1)
                aciertos_tarde = 0
                if jugar_tarde:
                    df_tarde = df_dia[df_dia['Hora'].isin(HORAS_TARDE)]
                    for _, row in df_tarde.iterrows():
                        hora_filtro = row['Hora']
                        num_salio = int(row['Num_Int'])
                        if hora_filtro in top_10_map and num_salio in top_10_map[hora_filtro]:
                            aciertos_tarde += 1
                ganancia_neta = (aciertos_tarde * GANANCIA_POR_ACIERTO) - (GASTO_TARDE if jugar_tarde else 0)
                resultados.append({
                    'Fecha': fecha,
                    'Dia_Semana': df_dia['Dia_Semana'].iloc[0],
                    'Mes': df_dia['Mes'].iloc[0],
                    'Dia_Mes': df_dia['Dia_Mes'].iloc[0],
                    'Aciertos_Manana': aciertos_manana,
                    'Jugar_Tarde': jugar_tarde,
                    'Aciertos_Tarde': aciertos_tarde,
                    'Ganancia_Neta': ganancia_neta
                })
            print(f"Dias procesados: {dias_procesados}")
            print(f"Resultados creados: {len(resultados)}")
            if len(resultados) == 0:
                print("No se crearon resultados - posiblemente no hay datos")
                return None
            df_analisis = pd.DataFrame(resultados)
            print("Analisis completado - Columnas creadas:", list(df_analisis.columns))
            df_jugados = df_analisis[df_analisis['Jugar_Tarde'] == True]
            print(f"\nRESUMEN GENERAL:")
            print(f"   * Total dias analizados: {len(df_analisis)}")
            print(f"   * Dias que cumplen regla (0-1 aciertos manana): {len(df_jugados)}")
            if len(df_jugados) > 0:
                print("ANALISIS POR DIA DE LA SEMANA:")
                analisis_dia_semana = df_jugados.groupby('Dia_Semana').agg({
                    'Ganancia_Neta': ['count', 'sum', 'mean'],
                    'Aciertos_Tarde': 'mean'
                }).round(2)
                print(analisis_dia_semana)
            else:
                print("No hay dias que cumplan la condicion para jugar en la tarde")
            return df_analisis
        except Exception as e:
            print(f"Error en analisis estadistico: {e}")
            import traceback
            traceback.print_exc()
            return None

    def patrones_dias_rentables(self, datos):
        print("\nANALISIS DE PATRONES PARA DIAS RENTABLES")
        frecuencia_completa = datos.groupby('Hora')['Num_Int'].value_counts(normalize=True).mul(100).rename('Probabilidad').reset_index()
        top_10_map = {}
        for hora_24h in frecuencia_completa['Hora'].unique():
            top_10_lista = frecuencia_completa[frecuencia_completa['Hora'] == hora_24h].head(25)['Num_Int'].tolist()
            top_10_map[hora_24h] = top_10_lista
        HORAS_MANANA = ['08:00:00', '09:00:00', '10:00:00', '11:00:00', '12:00:00', '13:00:00']
        HORAS_TARDE = ['14:00:00', '15:00:00', '16:00:00', '17:00:00', '18:00:00', '19:00:00']
        GASTO_TARDE = 3000.0
        GANANCIA_POR_ACIERTO = 1500.0
        datos['Fecha'] = pd.to_datetime(datos['Timestamp']).dt.date
        datos['Dia_Semana'] = datos['Timestamp'].dt.day_name()
        datos['Mes'] = datos['Timestamp'].dt.month
        datos['Dia_Mes'] = datos['Timestamp'].dt.day
        resultados_detallados = []
        for fecha, df_dia in datos.groupby('Fecha'):
            aciertos_por_hora_manana = {}
            animales_por_hora_manana = {}
            for hora in HORAS_MANANA:
                df_hora = df_dia[df_dia['Hora'] == hora]
                if not df_hora.empty:
                    num_salio = int(df_hora['Num_Int'].iloc[0])
                    acierto = 1 if (hora in top_10_map and num_salio in top_10_map[hora]) else 0
                    aciertos_por_hora_manana[hora] = acierto
                    animales_por_hora_manana[hora] = num_salio
            aciertos_manana = sum(aciertos_por_hora_manana.values())
            jugar_tarde = (aciertos_manana <= 1)
            aciertos_tarde = 0
            if jugar_tarde:
                for _, row in df_dia[df_dia['Hora'].isin(HORAS_TARDE)].iterrows():
                    if row['Hora'] in top_10_map and row['Num_Int'] in top_10_map[row['Hora']]:
                        aciertos_tarde += 1
            ganancia_neta = (aciertos_tarde * GANANCIA_POR_ACIERTO) - (GASTO_TARDE if jugar_tarde else 0)
            resultados_detallados.append({
                'Fecha': fecha,
                'Dia_Semana': df_dia['Dia_Semana'].iloc[0],
                'Mes': df_dia['Mes'].iloc[0],
                'Dia_Mes': df_dia['Dia_Mes'].iloc[0],
                'Aciertos_Manana': aciertos_manana,
                'Aciertos_Tarde': aciertos_tarde,
                'Ganancia_Neta': ganancia_neta,
                'Jugar_Tarde': jugar_tarde,
                'Acierto_8am': aciertos_por_hora_manana.get('08:00:00', 0),
                'Acierto_9am': aciertos_por_hora_manana.get('09:00:00', 0),
                'Acierto_10am': aciertos_por_hora_manana.get('10:00:00', 0),
                'Acierto_11am': aciertos_por_hora_manana.get('11:00:00', 0),
                'Acierto_12pm': aciertos_por_hora_manana.get('12:00:00', 0),
                'Acierto_1pm': aciertos_por_hora_manana.get('13:00:00', 0),
                'Num_8am': animales_por_hora_manana.get('08:00:00', -1),
                'Num_9am': animales_por_hora_manana.get('09:00:00', -1),
                'Num_10am': animales_por_hora_manana.get('10:00:00', -1),
                'Num_11am': animales_por_hora_manana.get('11:00:00', -1),
                'Num_12pm': animales_por_hora_manana.get('12:00:00', -1),
                'Num_1pm': animales_por_hora_manana.get('13:00:00', -1)
            })
        df_analisis = pd.DataFrame(resultados_detallados)
        df_jugados = df_analisis[df_analisis['Jugar_Tarde'] == True]
        print("PATRONES ENCONTRADOS:")
        print("="*60)
        print("\n1. RENTABILIDAD POR DIA DE LA SEMANA:")
        analisis_dias = df_jugados.groupby('Dia_Semana').agg({
            'Ganancia_Neta': ['count', 'sum', 'mean'],
            'Aciertos_Tarde': 'mean'
        }).round(2)
        print(analisis_dias)
        print("\n2. PATRONES POR COMPORTAMIENTO EN MANANA:")
        print("Combinaciones que PREDICEN EXITO en la tarde:")
        combinaciones_exitosas = df_jugados[df_jugados['Ganancia_Neta'] > 0]
        if len(combinaciones_exitosas) > 0:
            patron_exito = combinaciones_exitosas[['Acierto_8am', 'Acierto_9am', 'Acierto_10am',
                                                  'Acierto_11am', 'Acierto_12pm', 'Acierto_1pm']].mean()
            print("Aciertos promedio por hora en dias GANADORES:")
            for hora, prob in patron_exito.items():
                print(f"   {hora}: {prob:.2%}")
        print("\nCombinaciones que PREDICEN FRACASO en la tarde:")
        combinaciones_fracaso = df_jugados[df_jugados['Ganancia_Neta'] < 0]
        if len(combinaciones_fracaso) > 0:
            patron_fracaso = combinaciones_fracaso[['Acierto_8am', 'Acierto_9am', 'Acierto_10am',
                                                   'Acierto_11am', 'Acierto_12pm', 'Acierto_1pm']].mean()
            print("Aciertos promedio por hora en dias PERDEDORES:")
            for hora, prob in patron_fracaso.items():
                print(f"   {hora}: {prob:.2%}")
        print("\n3. REGLAS DE DECISION (CUANDO APOSTAR):")
        dias_recomendados = df_jugados.groupby('Dia_Semana')['Ganancia_Neta'].mean()
        dias_recomendados = dias_recomendados[dias_recomendados > 0].index.tolist()
        if dias_recomendados:
            print(f"   PRIORIZAR estos dias: {', '.join(dias_recomendados)}")
        print("\n4. SISTEMA DE ALERTA EN TIEMPO REAL:")
        print("   (Basado en tus datos historicos)")
        print(f"   * Dias totales analizados: {len(df_jugados)}")
        print(f"   * Dias con ganancia: {len(df_jugados[df_jugados['Ganancia_Neta'] > 0])}")
        print(f"   * Dias con perdida: {len(df_jugados[df_jugados['Ganancia_Neta'] < 0])}")
        prob_ganar = len(df_jugados[df_jugados['Ganancia_Neta'] > 0]) / len(df_jugados) if len(df_jugados) > 0 else 0
        print(f"   * Probabilidad de ganar: {prob_ganar:.1%}")
        return df_analisis

    def predictor_dia_actual(self, datos):
        print("\nPREDICCION PARA HOY")
        df_analisis = self.patrones_dias_rentables(datos)
        from datetime import datetime
        hoy = datetime.now().date()
        dia_semana_hoy = hoy.strftime("%A")
        print(f"\nHOY ES: {hoy} ({dia_semana_hoy})")
        df_mismo_dia = df_analisis[df_analisis['Dia_Semana'] == dia_semana_hoy]
        df_mismo_dia_jugado = df_mismo_dia[df_mismo_dia['Jugar_Tarde'] == True]
        if len(df_mismo_dia_jugado) == 0:
            print("No hay suficientes datos historicos para este dia")
            return
        total_dias = len(df_mismo_dia_jugado)
        dias_ganadores = len(df_mismo_dia_jugado[df_mismo_dia_jugado['Ganancia_Neta'] > 0])
        dias_perdedores = len(df_mismo_dia_jugado[df_mismo_dia_jugado['Ganancia_Neta'] < 0])
        probabilidad_ganar = dias_ganadores / total_dias if total_dias > 0 else 0
        ganancia_promedio = df_mismo_dia_jugado['Ganancia_Neta'].mean()
        print(f"ESTADISTICAS PARA LOS {dia_semana_hoy}s:")
        print(f"   * Dias jugados historicamente: {total_dias}")
        print(f"   * Dias con ganancia: {dias_ganadores} ({probabilidad_ganar:.1%})")
        print(f"   * Dias con perdida: {dias_perdedores}")
        print(f"   * Ganancia promedio: {ganancia_promedio:,.0f} Bs")
        print(f"\nRECOMENDACION PARA HOY:")
        if probabilidad_ganar >= 0.6 and ganancia_promedio > 500:
            print("   CONFIANZA ALTA! Es un buen dia para apostar en la tarde")
            print(f"   Probabilidad historica de ganar: {probabilidad_ganar:.1%}")
            print(f"   Ganancia promedio esperada: {ganancia_promedio:,.0f} Bs")
        elif probabilidad_ganar >= 0.4:
            print("   CONFIANZA MEDIA - Considera apostar moderadamente")
            print(f"   Probabilidad historica: {probabilidad_ganar:.1%}")
        else:
            print("   CONFIANZA BAJA - Mejor no apostar hoy")
            print(f"   Probabilidad historica: {probabilidad_ganar:.1%}")
        print(f"\nPATRONES ESPECIFICOS A OBSERVAR HOY:")
        if len(df_mismo_dia_jugado) > 0:
            dias_exitosos = df_mismo_dia_jugado[df_mismo_dia_jugado['Ganancia_Neta'] > 0]
            if len(dias_exitosos) > 0:
                print("   En dias EXITOSOS de este dia, los patrones fueron:")
                for col in ['Acierto_8am', 'Acierto_9am', 'Acierto_10am', 'Acierto_11am', 'Acierto_12pm', 'Acierto_1pm']:
                    if col in dias_exitosos.columns:
                        prob = dias_exitosos[col].mean()
                        print(f"     * {col}: {prob:.0%} de aciertos")
        return probabilidad_ganar, ganancia_promedio

    def ver_ultimos_registros_y_faltantes(self, datos):
        print("\nULTIMOS REGISTROS Y ANALISIS DEL DIA")
        if len(datos) == 0:
            print("No hay registros en la base de datos")
            return
        datos_ordenados = datos.sort_values('Timestamp', ascending=False)
        print("\nULTIMOS 10 REGISTROS (mas recientes primero):")
        print("="*60)
        columnas_mostrar = ['Fecha', 'Hora', 'Num_Int', 'Animal', 'Numero']
        ultimos_10 = datos_ordenados[columnas_mostrar].head(10)
        print(ultimos_10.to_string(index=False))
        fecha_mas_reciente = datos_ordenados['Fecha'].iloc[0]
        print(f"\nFECHA MAS RECIENTE EN DATOS: {fecha_mas_reciente}")
        from datetime import date
        hoy = date.today()
        datos_hoy = datos[datos['Fecha'] == hoy]
        if len(datos_hoy) > 0:
            print(f"\nREGISTROS DE HOY ({hoy}):")
            print("="*40)
            registros_hoy = datos_hoy[['Hora', 'Num_Int', 'Animal', 'Numero']].sort_values('Hora')
            print(registros_hoy.to_string(index=False))
            horas_posibles = ['08:00:00', '09:00:00', '10:00:00', '11:00:00', '12:00:00',
                             '13:00:00', '14:00:00', '15:00:00', '16:00:00', '17:00:00',
                             '18:00:00', '19:00:00']
            horas_registradas_hoy = datos_hoy['Hora'].unique()
            horas_faltantes = [h for h in horas_posibles if h not in horas_registradas_hoy]
            if horas_faltantes:
                print(f"\nHORAS FALTANTES POR AGREGAR HOY:")
                for hora in horas_faltantes:
                    print(f"   * {hora}")
            else:
                print(f"\nTODAS LAS HORAS DE HOY ESTAN COMPLETAS!")
        else:
            print(f"\nHOY NO HAY REGISTROS ({hoy})")
            print("   Usa la Opcion 1 para agregar el primer sorteo del dia")
        print(f"\nANALISIS DE NUMEROS RECIENTES:")
        print("="*40)
        ultimos_20 = datos_ordenados.head(20)
        numeros_recientes = ultimos_20['Num_Int'].unique()
        print(f"Numeros en ultimos 20 sorteos ({len(numeros_recientes)} unicos):")
        for i, n in enumerate(numeros_recientes, 1):
            n = int(n)
            a = self.num_int_a_animal.get(n, "?")
            print(f"   {i:2d}. {n:2d} ({a})")
        ultimos_84 = datos_ordenados.head(84)
        frecuencia_reciente = ultimos_84['Num_Int'].value_counts().head(25)
        print(f"\nTOP 25 NUMEROS MAS FRECUENTES (ultimos 84 sorteos):")
        for i, (n, conteo) in enumerate(frecuencia_reciente.items(), 1):
            n = int(n)
            a = self.num_int_a_animal.get(n, "?")
            porcentaje = (conteo / len(ultimos_84)) * 100
            print(f"   {i:2d}. {n:2d}({a:<10}) {conteo:>2} veces ({porcentaje:>5.1f}%)")
        return datos_ordenados.head(25)

    def ver_estado_actual_dia(self, datos):
        from datetime import date
        hoy = date.today()
        print(f"\nESTADO ACTUAL - {hoy}")
        datos_hoy = datos[datos['Fecha'] == hoy]
        if len(datos_hoy) == 0:
            print("No hay registros para hoy")
            print("   Usa la Opcion 1 para agregar sorteos")
            return
        registros_hoy = datos_hoy[['Hora', 'Num_Int', 'Animal', 'Numero']].sort_values('Hora')
        print(f"\nSORTEOS REGISTRADOS HOY ({len(registros_hoy)}):")
        print(registros_hoy.to_string(index=False))
        horas_manana = ['08:00:00', '09:00:00', '10:00:00', '11:00:00', '12:00:00', '13:00:00']
        horas_tarde = ['14:00:00', '15:00:00', '16:00:00', '17:00:00', '18:00:00', '19:00:00']
        horas_registradas = datos_hoy['Hora'].tolist()
        manana_registradas = [h for h in horas_registradas if h in horas_manana]
        tarde_registradas = [h for h in horas_registradas if h in horas_tarde]
        print(f"\nRESUMEN HORARIO:")
        print(f"   * Manana (8am-1pm): {len(manana_registradas)}/{len(horas_manana)} horas")
        print(f"   * Tarde (2pm-7pm): {len(tarde_registradas)}/{len(horas_tarde)} horas")
        todas_horas = horas_manana + horas_tarde
        horas_faltantes = [h for h in todas_horas if h not in horas_registradas]
        if horas_faltantes:
            print(f"\nHORAS FALTANTES:")
            for hora in horas_faltantes:
                print(f"   * {hora}")
        else:
            print(f"\nDIA COMPLETO! Todas las horas registradas")

    def analizar_rachas_tempranas(self, datos, horas_evaluacion=3, umbral_aciertos=3):
        print(f"\nANALISIS DE RACHAS TEMPRANAS")
        print(f"Buscando: {umbral_aciertos}+ aciertos en primeras {horas_evaluacion} horas")
        if horas_evaluacion == 2:
            horas_a_evaluar = ['08:00:00', '09:00:00']
        elif horas_evaluacion == 3:
            horas_a_evaluar = ['08:00:00', '09:00:00', '10:00:00']
        elif horas_evaluacion == 4:
            horas_a_evaluar = ['08:00:00', '09:00:00', '10:00:00', '11:00:00']
        frecuencia_completa = datos.groupby('Hora')['Num_Int'].value_counts(normalize=True).mul(100).rename('Probabilidad').reset_index()
        top_10_map = {}
        for hora_24h in frecuencia_completa['Hora'].unique():
            top_10_lista = frecuencia_completa[frecuencia_completa['Hora'] == hora_24h].head(25)['Num_Int'].tolist()
            top_10_map[hora_24h] = top_10_lista
        resultados = []
        for fecha, df_dia in datos.groupby('Fecha'):
            aciertos_tempranos = 0
            df_temprano = df_dia[df_dia['Hora'].isin(horas_a_evaluar)]
            for _, row in df_temprano.iterrows():
                hora_filtro = row['Hora']
                num_salio = int(row['Num_Int'])
                if hora_filtro in top_10_map and num_salio in top_10_map[hora_filtro]:
                    aciertos_tempranos += 1
            aciertos_manana = 0
            aciertos_tarde = 0
            horas_manana = ['08:00:00', '09:00:00', '10:00:00', '11:00:00', '12:00:00', '13:00:00']
            horas_tarde = ['14:00:00', '15:00:00', '16:00:00', '17:00:00', '18:00:00', '19:00:00']
            for _, row in df_dia.iterrows():
                hora_filtro = row['Hora']
                num_salio = int(row['Num_Int'])
                if hora_filtro in top_10_map and num_salio in top_10_map[hora_filtro]:
                    if hora_filtro in horas_manana:
                        aciertos_manana += 1
                    elif hora_filtro in horas_tarde:
                        aciertos_tarde += 1
            resultados.append({
                'Fecha': fecha,
                'Aciertos_Tempranos': aciertos_tempranos,
                'Aciertos_Manana_Total': aciertos_manana,
                'Aciertos_Tarde_Total': aciertos_tarde,
                'Aciertos_Dia_Completo': aciertos_manana + aciertos_tarde,
                'Tiene_Racha_Temprana': aciertos_tempranos >= umbral_aciertos
            })
        df_analisis = pd.DataFrame(resultados)
        print(f"\nRESULTADOS PARA {umbral_aciertos}+ ACIERTOS EN {horas_evaluacion} HORAS:")
        dias_con_racha = df_analisis[df_analisis['Tiene_Racha_Temprana'] == True]
        dias_sin_racha = df_analisis[df_analisis['Tiene_Racha_Temprana'] == False]
        if len(dias_con_racha) > 0:
            print(f"DIAS CON RACHA TEMPRANA ({len(dias_con_racha)} dias):")
            print(f"   * Aciertos manana promedio: {dias_con_racha['Aciertos_Manana_Total'].mean():.2f}")
            print(f"   * Aciertos tarde promedio: {dias_con_racha['Aciertos_Tarde_Total'].mean():.2f}")
            print(f"   * Aciertos dia completo: {dias_con_racha['Aciertos_Dia_Completo'].mean():.2f}")
            ganancia_promedio_racha = (dias_con_racha['Aciertos_Dia_Completo'].mean() * 580) - (12 * 20)
            print(f"   * Ganancia neta estimada: {ganancia_promedio_racha:+.0f} Bs")
        if len(dias_sin_racha) > 0:
            print(f"\nDIAS SIN RACHA TEMPRANA ({len(dias_sin_racha)} dias):")
            print(f"   * Aciertos manana promedio: {dias_sin_racha['Aciertos_Manana_Total'].mean():.2f}")
            print(f"   * Aciertos tarde promedio: {dias_sin_racha['Aciertos_Tarde_Total'].mean():.2f}")
            print(f"   * Aciertos dia completo: {dias_sin_racha['Aciertos_Dia_Completo'].mean():.2f}")
            ganancia_promedio_sin_racha = (dias_sin_racha['Aciertos_Dia_Completo'].mean() * 580) - (12 * 20)
            print(f"   * Ganancia neta estimada: {ganancia_promedio_sin_racha:+.0f} Bs")
        return df_analisis

    def probar_umbrales_rachas(self, datos):
        print("\nOPTIMIZACION DE UMBRALES DE RACHA")
        combinaciones = [
            (2, 2), (2, 3), (2, 4),
            (3, 2), (3, 3), (3, 4),
            (4, 2), (4, 3), (4, 4)
        ]
        resultados_umbrales = []
        for horas, umbral in combinaciones:
            df_temp = self.analizar_rachas_tempranas(datos, horas_evaluacion=horas, umbral_aciertos=umbral)
            dias_con_racha = df_temp[df_temp['Tiene_Racha_Temprana'] == True]
            if len(dias_con_racha) > 0:
                efectividad = dias_con_racha['Aciertos_Dia_Completo'].mean()
                resultados_umbrales.append({
                    'Horas_Evaluacion': horas,
                    'Umbral_Aciertos': umbral,
                    'Dias_Con_Racha': len(dias_con_racha),
                    'Aciertos_Promedio_Dia': efectividad,
                    'Ganancia_Estimada': (efectividad * 580) - (12 * 20)
                })
        df_umbrales = pd.DataFrame(resultados_umbrales)
        print(f"\nMEJORES COMBINACIONES:")
        mejores = df_umbrales.nlargest(3, 'Ganancia_Estimada')
        print(mejores[['Horas_Evaluacion', 'Umbral_Aciertos', 'Dias_Con_Racha', 'Ganancia_Estimada']].to_string(index=False))
        return df_umbrales

    def prediccion_dia_completo(self, datos):
        df = datos.copy()
        if len(df) < 5:
            print("Pocos datos")
            return
        hoy = df.iloc[-1]['Fecha']
        if isinstance(hoy, datetime):
            hoy = hoy.date()
        df_ayer = df[pd.to_datetime(df['Fecha']).dt.date < hoy]
        if df_ayer.empty:
            print("No hay datos del dia anterior")
            return
        ultimo_ayer = df_ayer.iloc[-1]
        ultimo_num = int(ultimo_ayer['Num_Int'])
        ultimo_animal = self.num_int_a_animal.get(ultimo_num, "?")
        print(f"\n{'='*80}")
        print(f"  PREDICCION DEL DIA COMPLETO ({hoy})")
        print(f"  Basada en el ultimo numero del dia anterior: {ultimo_num:2d} ({ultimo_animal}) a las {ultimo_ayer['Solo_hora']}")
        print(f"{'='*80}")
        trans_prob, trans_total = self._transiciones_markov(df)
        hora_freq = self._frecuencias_hora(df, 'Solo_hora')
        horas = ['08:00 AM','09:00 AM','10:00 AM','11:00 AM','12:00 PM','01:00 PM',
                 '02:00 PM','03:00 PM','04:00 PM','05:00 PM','06:00 PM','07:00 PM']
        for hora in horas:
            m_scores = {}
            for n in range(38):
                p = trans_prob.get((ultimo_num, n), 0)
                if p > 0:
                    m_scores[n] = p
            h_scores = hora_freq.get(hora, {})
            mh = []
            for n in m_scores:
                hp = h_scores.get(n, 0)
                a = self.num_int_a_animal.get(n, "?")
                mh.append((m_scores[n] + hp, m_scores[n], hp, n, a))
            mh.sort(reverse=True)
            print(f"\n  HORA: {hora}")
            print(f"  {'#':<3} {'Num':<4} {'Animal':<12} {'Markov':<7} {'Hora':<7} {'M+H':<7}")
            print(f"  {'-'*40}")
            for i, (sc, mp, hp, n, a) in enumerate(mh[:5], 1):
                print(f"  {i:<3} {n:<4} {a:<12} {mp:<5.1f}% {hp:<5.2f}% {sc:<6.2f}%")

    def top_25_general(self, datos):
        df = datos.copy()
        if len(df) < 5:
            print("Pocos datos")
            return
        freq = df['Num_Int'].value_counts(normalize=True).mul(100)
        print(f"\n{'='*70}")
        print(f"  TOP-25 GENERAL (frecuencia global por Num_Int)")
        print(f"  Basado en {len(df)} sorteos")
        print(f"{'='*70}")
        print(f"  {'#':<3} {'Num':<4} {'Animal':<12} {'Frecuencia':<10} {'#Sorteos':<8}")
        print(f"  {'-'*37}")
        for i, (n, p) in enumerate(freq.head(25).items(), 1):
            n = int(n)
            a = self.num_int_a_animal.get(n, "?")
            cnt = int(p * len(df) / 100)
            print(f"  {i:<3} {n:<4} {a:<12} {p:<7.2f}%  {cnt:<8}")

    # -----------------------------------------------------------
    # MATRICES DE MARKOV: GLOBAL y POR HORA
    # -----------------------------------------------------------

    def get_parejas_horarias(self):
        """Devuelve las 11 transiciones horarias del dia."""
        return [
            ('08:00:00', '09:00:00'), ('09:00:00', '10:00:00'),
            ('10:00:00', '11:00:00'), ('11:00:00', '12:00:00'),
            ('12:00:00', '13:00:00'), ('13:00:00', '14:00:00'),
            ('14:00:00', '15:00:00'), ('15:00:00', '16:00:00'),
            ('16:00:00', '17:00:00'), ('17:00:00', '18:00:00'),
            ('18:00:00', '19:00:00'),
        ]

    def _markov_cache_key(self, datos, incluir_trasnocho):
        return (len(datos), datos['Num_Int'].sum(), datos['Fecha'].nunique(), incluir_trasnocho)

    def construir_matrices_markov(self, datos, incluir_trasnocho=False):
        """Construye y retorna (trans_count_global, total_global, trans_count_hora, total_hora).
        Descubre pares horarios sobre la marcha (un solo pase sobre datos).
        Las matrices se cachean mientras los datos no cambien."""
        key = self._markov_cache_key(datos, incluir_trasnocho)
        cached = self._cache_markov.get(key)
        if cached is not None:
            return cached

        from collections import defaultdict
        trans_g = defaultdict(lambda: defaultdict(int))
        total_g = defaultdict(int)
        trans_h = {}
        total_h = {}

        for fecha, df in datos.groupby('Fecha'):
            df = df.sort_values('Hora')
            for i in range(1, len(df)):
                a, b = df.iloc[i-1]['Num_Int'], df.iloc[i]['Num_Int']
                hp, hn = df.iloc[i-1]['Hora'], df.iloc[i]['Hora']
                trans_g[a][b] += 1
                total_g[a] += 1
                th = trans_h.get((hp, hn))
                if th is None:
                    trans_h[(hp, hn)] = defaultdict(lambda: defaultdict(int))
                    total_h[(hp, hn)] = defaultdict(int)
                    th = trans_h[(hp, hn)]
                th[a][b] += 1
                total_h[(hp, hn)][a] += 1

        if incluir_trasnocho:
            trasnocho_key = ('19:00:00', '08:00:00')
            if trasnocho_key not in trans_h:
                trans_h[trasnocho_key] = defaultdict(lambda: defaultdict(int))
                total_h[trasnocho_key] = defaultdict(int)
            fechas = sorted(datos['Fecha'].unique())
            for f_hoy, f_man in zip(fechas, fechas[1:]):
                hoy = datos[datos['Fecha'] == f_hoy].sort_values('Hora')
                man = datos[datos['Fecha'] == f_man].sort_values('Hora')
                if hoy.empty or man.empty:
                    continue
                ultimo, primero = hoy.iloc[-1], man.iloc[0]
                if ultimo['Hora'] == '19:00:00' and primero['Hora'] == '08:00:00':
                    a, b = ultimo['Num_Int'], primero['Num_Int']
                    trans_g[a][b] += 1
                    total_g[a] += 1
                    trans_h[trasnocho_key][a][b] += 1
                    total_h[trasnocho_key][a] += 1

        self._cache_markov[key] = (trans_g, total_g, trans_h, total_h)
        return trans_g, total_g, trans_h, total_h

    def preparar_datos_markov(self, datos):
        """Asegura que datos tenga las columnas necesarias para construir matrices de Markov."""
        df = datos.copy()
        if 'Num_Int' not in df.columns:
            raise ValueError("Datos deben tener columna 'Num_Int'")
        if 'Fecha' not in df.columns:
            if 'Timestamp' in df.columns:
                df['Fecha'] = pd.to_datetime(df['Timestamp']).dt.date
            else:
                raise ValueError("Datos deben tener columna 'Fecha' o 'Timestamp'")
        if 'Hora' not in df.columns:
            if 'Timestamp' in df.columns:
                df['Hora'] = df['Timestamp'].dt.strftime('%H:%M:%S')
            else:
                raise ValueError("Datos deben tener columna 'Hora' o 'Timestamp'")
        if df['Num_Int'].dtype not in ('int64', 'int32', int, float):
            df['Num_Int'] = df['Num_Int'].astype(int)
        df['Hora'] = df['Hora'].astype(str).str.strip().str.zfill(8)
        return df

    def get_matriz_global(self, datos, top_k=38, incluir_trasnocho=False):
        """
        Retorna dict[numero_int] = [(siguiente_num, prob %, muestras), ...] top_k de la matriz global.
        """
        datos = self.preparar_datos_markov(datos)
        trans_g, total_g, _, _ = self.construir_matrices_markov(datos, incluir_trasnocho=incluir_trasnocho)
        resultado = {}
        for n in range(38):
            if n not in total_g or total_g[n] == 0:
                resultado[n] = []
                continue
            total = total_g[n]
            scores = [(a2, cnt / total * 100, cnt) for a2, cnt in trans_g[n].items()]
            scores.sort(key=lambda x: -x[1])
            resultado[n] = scores[:top_k]
        return resultado

    def get_matriz_global_por_animal(self, datos, top_k=38, incluir_trasnocho=False):
        """Compat: wrappea get_matriz_global con claves de animal."""
        m = self.get_matriz_global(datos, top_k=top_k, incluir_trasnocho=incluir_trasnocho)
        return {self.num_int_a_animal.get(k, str(k)): v for k, v in m.items()}

    def get_matriz_hora(self, datos, hora_origen, hora_destino, top_k=38, incluir_trasnocho=False):
        """
        Retorna dict[numero_int] = [(siguiente_num, prob %, muestras), ...] para una transicion horaria.
        """
        _, _, trans_h, total_h = self.construir_matrices_markov(datos, incluir_trasnocho=incluir_trasnocho)
        pareja = (hora_origen, hora_destino)
        resultado = {}
        for n in range(38):
            if n not in total_h.get(pareja, {}) or total_h[pareja][n] == 0:
                resultado[n] = []
                continue
            total = total_h[pareja][n]
            scores = [(a2, cnt / total * 100, cnt) for a2, cnt in trans_h[pareja][n].items()]
            scores.sort(key=lambda x: -x[1])
            resultado[n] = scores[:top_k]
        return resultado

    def get_matriz_hora_por_animal(self, datos, hora_origen, hora_destino, top_k=38, incluir_trasnocho=False):
        """Compat: wrappea get_matriz_hora con claves de animal."""
        m = self.get_matriz_hora(datos, hora_origen, hora_destino, top_k=top_k, incluir_trasnocho=incluir_trasnocho)
        return {self.num_int_a_animal.get(k, str(k)): v for k, v in m.items()}

    def get_prediccion_combinada(self, datos, num_origen, hora_origen, hora_destino, top_k=10, incluir_trasnocho=False):
        """
        Combina 4 fuentes para predecir el siguiente Num_Int:
          1. Markov global
          2. Markov x hora
          3. Frecuencia historica por hora (Num_Int)
          4. Co-ocurrencia en el mismo dia (Num_Int)
        Retorna [(siguiente_num, score_combinado, muestras), ...] top_k.
        Construye las matrices de Markov una sola vez.
        """
        from collections import defaultdict
        d = self.preparar_datos_markov(datos)
        trans_g, total_g, trans_h, total_h = self.construir_matrices_markov(d, incluir_trasnocho=incluir_trasnocho)

        # --- 1. Markov global ---
        g_items = []
        if num_origen in total_g and total_g[num_origen]:
            tot = total_g[num_origen]
            g_items = [(a2, cnt / tot * 100, cnt) for a2, cnt in trans_g[num_origen].items()]
            g_items.sort(key=lambda x: -x[1])
        g_scores = {n: p for n, p, _ in g_items}

        # --- 2. Markov x hora ---
        pareja = (hora_origen, hora_destino)
        h_items = []
        th = total_h.get(pareja, {})
        if num_origen in th and th[num_origen]:
            tot = th[num_origen]
            h_items = [(a2, cnt / tot * 100, cnt) for a2, cnt in trans_h[pareja][num_origen].items()]
            h_items.sort(key=lambda x: -x[1])
        h_scores = {n: p for n, p, _ in h_items}

        # --- 3. Frecuencia historica por hora ---
        hora_12 = pd.to_datetime(hora_origen, format='%H:%M:%S').strftime('%I:%M %p')
        sub = d[d['Solo_hora'] == hora_12] if 'Solo_hora' in d.columns else d
        freq_hora = sub['Num_Int'].value_counts(normalize=True).mul(100).to_dict()

        # --- 4. Co-ocurrencia en el mismo dia ---
        cooc = defaultdict(int)
        cooc_total = 0
        for _, grupo in d.groupby('Fecha'):
            nums = set(grupo['Num_Int'].unique())
            if num_origen in nums:
                cooc_total += 1
                for n2 in nums:
                    if n2 != num_origen:
                        cooc[n2] += 1
        cooc_scores = {n: c / cooc_total * 100 for n, c in cooc.items()} if cooc_total else {}

        # --- Combinacion ponderada ---
        todos = set(g_scores.keys()) | set(h_scores.keys()) | set(freq_hora.keys()) | set(cooc_scores.keys())

        muestras_h = sum(c for _, _, c in h_items)
        w_h = min(0.9, max(0.1, muestras_h / 50))
        w_g = 0.40 - w_h * 0.5
        w_f = 0.20
        w_c = 0.40 - w_h * 0.5

        combinado = {}
        for n2 in todos:
            pg = g_scores.get(n2, 0)
            ph = h_scores.get(n2, 0)
            pf = freq_hora.get(n2, 0)
            pc = cooc_scores.get(n2, 0)
            score = pg * w_g + ph * w_h + pf * w_f + pc * w_c
            muestras = sum([
                1 if n2 in g_scores else 0,
                1 if n2 in h_scores else 0,
                1 if n2 in freq_hora else 0,
                1 if n2 in cooc_scores else 0,
            ])
            combinado[n2] = (score, muestras)

        sorted_items = sorted(combinado.items(), key=lambda x: -x[1][0])
        return [(n, s, m) for n, (s, m) in sorted_items[:top_k]]

    def analizar_secuencias_aciertos_fallos(self, datos, top_k=38, train_pct=0.7):
        from collections import defaultdict
        d = datos.copy()
        print(f"\n{'='*70}")
        print(f"  RACHAS DE ACIERTOS Y FALLOS (Markov x Hora, Top-{top_k})")
        print(f"{'='*70}")
        fechas_completas = d.groupby('Fecha').size()
        fechas_completas = fechas_completas[fechas_completas == 12].index
        d = d[d['Fecha'].isin(fechas_completas)]
        fechas_ordenadas = sorted(fechas_completas)
        split_idx = int(len(fechas_ordenadas) * train_pct)
        fechas_train = set(fechas_ordenadas[:split_idx])
        fechas_test = fechas_ordenadas[split_idx:]
        n_dias = len(fechas_test)
        print(f"  Train: {len(fechas_train)} dias, Test: {n_dias} dias\n")

        d_train = d[d['Fecha'].isin(fechas_train)]
        dp_train = self.preparar_datos_markov(d_train)
        _, _, trans_h, total_h = self.construir_matrices_markov(dp_train, incluir_trasnocho=False)

        racha_acierto = defaultdict(list)
        racha_fallo = defaultdict(list)
        hora_stats = defaultdict(lambda: {'total': 0, 'aciertos': 0, 'tras_acierto': 0, 'tras_fallo': 0, 'prev_acierto': 0, 'prev_fallo': 0})

        for fecha, grupo in d[d['Fecha'].isin(fechas_test)].groupby('Fecha'):
            grupo = grupo.sort_values('Hora')
            aciertos_dia = []
            for i in range(1, len(grupo)):
                ant = int(grupo.iloc[i-1]['Num_Int'])
                sig = int(grupo.iloc[i]['Num_Int'])
                hp = grupo.iloc[i-1]['Hora']
                hn = grupo.iloc[i]['Hora']
                par = (hp, hn)
                hora_dict = trans_h.get(par, {})
                ant_dict = hora_dict.get(ant, {})
                top = sorted(ant_dict, key=lambda n: -ant_dict[n])[:top_k] if ant_dict else []
                acierto = sig in top
                aciertos_dia.append((par, acierto))
                hora_stats[par]['total'] += 1
                if acierto:
                    hora_stats[par]['aciertos'] += 1

            for i in range(1, len(aciertos_dia)):
                par_curr, curr_ac = aciertos_dia[i]
                _, prev_ac = aciertos_dia[i - 1]
                if prev_ac:
                    hora_stats[par_curr]['prev_acierto'] += 1
                    if curr_ac:
                        hora_stats[par_curr]['tras_acierto'] += 1
                else:
                    hora_stats[par_curr]['prev_fallo'] += 1
                    if curr_ac:
                        hora_stats[par_curr]['tras_fallo'] += 1

            i = 0
            while i < len(aciertos_dia):
                _, ac = aciertos_dia[i]
                if ac:
                    start = i
                    while i < len(aciertos_dia) and aciertos_dia[i][1]:
                        i += 1
                    largo = i - start
                    for n in range(1, largo):
                        racha_acierto[n].append(True)
                    if i < len(aciertos_dia):
                        racha_acierto[largo].append(False)
                else:
                    start = i
                    while i < len(aciertos_dia) and not aciertos_dia[i][1]:
                        i += 1
                    largo = i - start
                    for n in range(1, largo + 1):
                        if n < largo:
                            racha_fallo[n].append(True)
                        elif i < len(aciertos_dia):
                            racha_fallo[n].append(False)

        print(f"\n  RACHAS DE ACIERTOS (Top-{top_k})")
        print(f"  {'# Aciertos seg':<16} {'Sigue acertando':>16} {'%':>6}")
        print(f"  {'-'*40}")
        for n in sorted(racha_acierto.keys()):
            vals = racha_acierto[n]
            if vals:
                pct = sum(vals) / len(vals) * 100
                print(f"  {n} acierto(s) seguido(s)   {sum(vals):>4}/{len(vals):<4} {pct:>5.1f}%")

        print(f"\n  RACHAS DE FALLOS (Top-{top_k})")
        print(f"  {'# Fallos seg':<16} {'Sigue fallando':>16} {'%':>6}")
        print(f"  {'-'*40}")
        for n in sorted(racha_fallo.keys()):
            vals = racha_fallo[n]
            pct = sum(vals) / len(vals) * 100
            print(f"  {n} fallo(s) seguido(s)     {sum(vals):>4}/{len(vals):<4} {pct:>5.1f}%")

        print(f"\n\n  POR HORA")
        print(f"  {'Hora':<14} {'%Acierto':>10} {'Tras acierto':>14} {'Tras fallo':>12}")
        print(f"  {'-'*52}")
        for (hp, hn), st in sorted(hora_stats.items()):
            if st['total'] == 0:
                continue
            pct_ac = st['aciertos'] / st['total'] * 100
            tr_ac = st['tras_acierto'] / max(st['prev_acierto'], 1) * 100
            tr_fa = st['tras_fallo'] / max(st['prev_fallo'], 1) * 100
            h12 = pd.to_datetime(hp, format='%H:%M:%S').strftime('%I:%M %p')
            print(f"  {h12:<14} {pct_ac:>8.1f}%  {tr_ac:>10.1f}%  {tr_fa:>10.1f}%")
        print(f"\n{'='*70}\n")

    def comparar_estrategias(self, datos, top_k=38, train_pct=0.7):
        from collections import defaultdict
        d = datos.copy()
        print(f"\n{'='*80}")
        print(f"  COMPARACION DE ESTRATEGIAS (Top-{top_k})")
        print(f"{'='*80}")
        fechas_completas = set(d.groupby('Fecha').size()
                               [d.groupby('Fecha').size() == 12].index)
        d = d[d['Fecha'].isin(fechas_completas)]
        fechas_ordenadas = sorted(fechas_completas)
        split_idx = int(len(fechas_ordenadas) * train_pct)
        fechas_train = set(fechas_ordenadas[:split_idx])
        fechas_test = fechas_ordenadas[split_idx:]
        print(f"  Train: {len(fechas_train)} dias, Test: {len(fechas_test)} dias\n")

        d_train = d[d['Fecha'].isin(fechas_train)]
        dp_train = self.preparar_datos_markov(d_train)
        trans_g, total_g, trans_h, total_h = self.construir_matrices_markov(dp_train, incluir_trasnocho=False)

        freq_por_hora = {}
        for hora in d_train['Solo_hora'].unique():
            sub = d_train[d_train['Solo_hora'] == hora]
            freq_por_hora[hora] = sub['Num_Int'].value_counts(normalize=True).mul(100)

        cooc_global = defaultdict(lambda: defaultdict(int))
        cooc_total_global = defaultdict(int)
        for _, g in d_train.groupby('Fecha'):
            nums = set(g['Num_Int'].unique())
            for n in nums:
                cooc_total_global[n] += 1
                for n2 in nums:
                    if n2 != n:
                        cooc_global[n][n2] += 1

        resultados = defaultdict(lambda: {'total': 0, 'g': 0, 'h': 0, 'f': 0, 'c': 0, 'gxh': 0, 'full': 0})
        solo_stats = defaultdict(lambda: {'g': 0, 'h': 0, 'f': 0, 'c': 0})
        por_hora = defaultdict(lambda: {'total': 0, 'g': 0, 'h': 0, 'gxh': 0, 'full': 0})

        for fecha, grupo in d[d['Fecha'].isin(fechas_test)].groupby('Fecha'):
            grupo = grupo.sort_values('Hora')
            for i in range(1, len(grupo)):
                ant = int(grupo.iloc[i-1]['Num_Int'])
                sig = int(grupo.iloc[i]['Num_Int'])
                hp = grupo.iloc[i-1]['Hora']
                hn = grupo.iloc[i]['Hora']
                par = (hp, hn)

                g_dict = {}
                if ant in total_g and total_g[ant] > 0:
                    t = total_g[ant]
                    g_dict = {n: c / t * 100 for n, c in trans_g[ant].items()}
                g_top = set(sorted(g_dict, key=g_dict.get, reverse=True)[:top_k])

                h_dict = {}
                if ant in total_h.get(par, {}) and total_h[par][ant] > 0:
                    t = total_h[par][ant]
                    h_dict = {n: c / t * 100 for n, c in trans_h[par][ant].items()}
                h_top = set(sorted(h_dict, key=h_dict.get, reverse=True)[:top_k])

                h12 = pd.to_datetime(hp, format='%H:%M:%S').strftime('%I:%M %p')
                f_series = freq_por_hora.get(h12, pd.Series(dtype=float))
                f_top = set(f_series.head(top_k).index)

                c_dict = {n: c / cooc_total_global[ant] * 100 for n, c in cooc_global[ant].items()} if cooc_total_global[ant] > 0 else {}
                c_top = set(sorted(c_dict, key=c_dict.get, reverse=True)[:top_k])

                gxh_scores = {}
                for n in range(38):
                    pg = g_dict.get(n, 0)
                    ph = h_dict.get(n, 0)
                    if pg > 0 or ph > 0:
                        gxh_scores[n] = pg + ph
                gxh_top = set(sorted(gxh_scores, key=gxh_scores.get, reverse=True)[:top_k])

                w_h = min(0.9, max(0.1, total_h.get(par, {}).get(ant, 0) / 50))
                w_g = 0.40 - w_h * 0.5
                w_f = 0.20
                w_c = 0.40 - w_h * 0.5
                full_scores = {}
                for n in range(38):
                    pg = g_dict.get(n, 0)
                    ph = h_dict.get(n, 0)
                    pf = f_series.get(n, 0)
                    pc = c_dict.get(n, 0)
                    full_scores[n] = pg * w_g + ph * w_h + pf * w_f + pc * w_c
                full_top = set(sorted(full_scores, key=full_scores.get, reverse=True)[:top_k])

                resultados[par]['total'] += 1
                if sig in g_top: resultados[par]['g'] += 1
                if sig in h_top: resultados[par]['h'] += 1
                if sig in f_top: resultados[par]['f'] += 1
                if sig in c_top: resultados[par]['c'] += 1
                if sig in gxh_top: resultados[par]['gxh'] += 1
                if sig in full_top: resultados[par]['full'] += 1

                hits = {'g': sig in g_top, 'h': sig in h_top, 'f': sig in f_top, 'c': sig in c_top}
                solo_count = sum(hits.values())
                if solo_count == 1:
                    for k, v in hits.items():
                        if v:
                            solo_stats[k][k] += 1

                por_hora[hp]['total'] += 1
                if sig in g_top: por_hora[hp]['g'] += 1
                if sig in h_top: por_hora[hp]['h'] += 1
                if sig in gxh_top: por_hora[hp]['gxh'] += 1
                if sig in full_top: por_hora[hp]['full'] += 1

        totals = {'total': sum(r['total'] for r in resultados.values())}
        for key in ['g', 'h', 'f', 'c', 'gxh', 'full']:
            totals[key] = sum(r[key] for r in resultados.values())

        print(f"\n  GLOBAL (todas las transiciones)")
        print(f"  {'Estrategia':<20} {'Aciertos':>10} {'Total':>8} {'%':>6}")
        print(f"  {'-'*46}")
        labels = {'g': 'G (Markov global)', 'h': 'H (Markov x hora)', 'f': 'F (Frec. hora)',
                  'c': 'C (Co-ocurrencia)', 'gxh': 'GxH (Global x Hora)', 'full': 'Full (4 fuentes)'}
        for key in ['g', 'h', 'f', 'c', 'gxh', 'full']:
            pct = totals[key] / totals['total'] * 100 if totals['total'] else 0
            print(f"  {labels[key]:<20} {totals[key]:>10} {totals['total']:>8} {pct:>5.1f}%")

        print(f"\n  ACIERTOS SOLITARIOS (solo una estrategia acerto)")
        print(f"  {'Estrategia':<20} {'Casos':>8}")
        print(f"  {'-'*30}")
        for k in ['g', 'h', 'f', 'c']:
            print(f"  {labels[k]:<20} {solo_stats[k][k]:>8}")

        print(f"\n  TOP-3 HORAS MEJORES (Full)")
        horas_sorted = sorted(por_hora.items(), key=lambda x: x[1]['full']/max(x[1]['total'],1), reverse=True)
        for o, st in horas_sorted[:3]:
            h12 = pd.to_datetime(o, format='%H:%M:%S').strftime('%I:%M %p')
            pct_g = st['g']/st['total']*100
            pct_h = st['h']/st['total']*100
            pct_gxh = st['gxh']/st['total']*100
            pct_full = st['full']/st['total']*100
            print(f"  {h12:<10} G:{pct_g:.0f}% H:{pct_h:.0f}% GxH:{pct_gxh:.0f}% Full:{pct_full:.0f}%")

        print(f"\n  TOP-3 HORAS PEORES (Full)")
        for o, st in horas_sorted[-3:]:
            h12 = pd.to_datetime(o, format='%H:%M:%S').strftime('%I:%M %p')
            pct_g = st['g']/st['total']*100
            pct_h = st['h']/st['total']*100
            pct_gxh = st['gxh']/st['total']*100
            pct_full = st['full']/st['total']*100
            print(f"  {h12:<10} G:{pct_g:.0f}% H:{pct_h:.0f}% GxH:{pct_gxh:.0f}% Full:{pct_full:.0f}%")

        full_win = sum(1 for st in resultados.values() if st['full'] > st['gxh'])
        gxh_win = sum(1 for st in resultados.values() if st['gxh'] > st['full'])
        print(f"\n  Full GANA a GxH en {full_win} transiciones")
        print(f"  GxH GANA a Full en {gxh_win} transiciones")
        print(f"\n{'='*80}\n")

    def main_menu(self, datos):
        opciones = [
            "Ingresar Sorteo del Dia (Actualizar Excel)",
            "Validacion Cruzada de Precision del Modelo (Markov)",
            "Mostrar Matriz de Probabilidad de Transicion",
            "Prediccion Siguiente (Basado en Ultimo Numero - Markov)",
            "Probabilidad Maxima Historica por Hora (Tabla Completa - TOP-10)",
            "Prediccion Historica por Hora Especifica (TOP-10)",
            "Evaluar Estrategia Solo Manana (Hasta Hora Especifica)",
            "Evaluar Estrategia Dinamica Filtrada (Ganancia Neta Positiva)",
            "Analisis Estadistico Avanzado (Dias Ganadores vs Perdedores)",
            "Analisis de Patrones para Dias Rentables vs No Rentables",
            "Prediccion para Hoy (Es un dia seguro para apostar?)",
            "Ver Ultimos Registros y Analisis del Dia",
            "Ver Estado Rapido del Dia Actual",
            "Analisis de Rachas Tempranas y su Impacto en el Dia Completo",
            "Web Scraper - Actualizar Datos desde loteriadehoy.com",
            "Salir del Programa"
        ]

        while True:
            opcion_elegida = mostrar_menu("Programa de Prediccion - Menu Principal", opciones)

            if opcion_elegida == 1:
                datos = self.agregar_datos_al_excel(datos)
                datos = self.agregar_caracteristicas_avanzadas(datos.copy())
                self.logger.info("Nuevo sorteo ingresado y caracteristicas actualizadas")
            elif opcion_elegida == 2:
                self.validar_modelo_markov(datos.copy())
            elif opcion_elegida == 3:
                self.matriz_probabilidad_transicion(datos.copy())
            elif opcion_elegida == 4:
                self.mejor_prediccion_siguiente(datos.copy())
            elif opcion_elegida == 5:
                self.probabilidad_maxima_por_hora(datos.copy())
            elif opcion_elegida == 6:
                self.prediccion_por_hora_especifica(datos.copy())
            elif opcion_elegida == 12:
                print("\nESTRATEGIA SOLO MANANA")
                print("1. Jugar hasta las 12:00 (4 horas)")
                print("2. Jugar hasta las 13:00 (5 horas)")
                sub_opcion = input("Selecciona horario: ").strip()
                if sub_opcion == '1':
                    self.evaluacion_estrategia_solo_manana(datos.copy(), '12:00:00')
                elif sub_opcion == '2':
                    self.evaluacion_estrategia_solo_manana(datos.copy(), '13:00:00')
            elif opcion_elegida == 13:
                self.evaluacion_estrategia_filtrada(datos.copy(), filtro_ganancia=True)
            elif opcion_elegida == 14:
                self.analisis_estadistico_avanzado(datos.copy())
            elif opcion_elegida == 15:
                self.patrones_dias_rentables(datos.copy())
            elif opcion_elegida == 16:
                self.predictor_dia_actual(datos.copy())
            elif opcion_elegida == 17:
                self.ver_ultimos_registros_y_faltantes(datos.copy())
            elif opcion_elegida == 18:
                self.ver_estado_actual_dia(datos.copy())
            elif opcion_elegida == 19:
                print("\nOPCIONES DE ANALISIS DE RACHAS:")
                print("1. Analisis con 3+ aciertos en primeras 3 horas")
                print("2. Probar diferentes umbrales")
                sub_opcion = input("Selecciona: ").strip()
                if sub_opcion == '1':
                    self.analizar_rachas_tempranas(datos.copy(), horas_evaluacion=3, umbral_aciertos=3)
                elif sub_opcion == '2':
                    self.probar_umbrales_rachas(datos.copy())
            elif opcion_elegida == 20:
                scraper_map = {
                    "Lotto Activo": "scraper_lotto",
                    "La Granjita": "scraper_la_granjita",
                    "Selva Plus": "scraper_selva_plus",
                }
                scraper_mod = scraper_map.get(self.config['nombre'], "scraper_lotto")
                print(f"\nWEB SCRAPER - {self.config['nombre']}")
                print("1. Scrapear dia especifico")
                print("2. Scrapear rango de fechas")
                print("3. Buscar fechas faltantes y scrapear")
                sub_opcion = input("Selecciona: ").strip()
                if sub_opcion == '1':
                    fecha = input("Fecha (YYYY-MM-DD): ").strip()
                    mod = __import__(scraper_mod)
                    records = mod.scrape_date(fecha)
                    if records:
                        df = pd.DataFrame(records)
                        combined = mod.save_to_excel(df, self.config['excel_file'])
                        datos = combined
                        datos = self.agregar_caracteristicas_avanzadas(datos.copy())
                        print(f"{len(records)} registros agregados de {fecha}")
                    else:
                        print("No se encontraron registros para esa fecha")
                elif sub_opcion == '2':
                    inicio = input("Fecha inicio (YYYY-MM-DD): ").strip()
                    fin = input("Fecha fin (YYYY-MM-DD): ").strip()
                    mod = __import__(scraper_mod)
                    df = mod.scrape_range(inicio, fin)
                    if not df.empty:
                        combined = mod.save_to_excel(df, self.config['excel_file'])
                        datos = combined
                        datos = self.agregar_caracteristicas_avanzadas(datos.copy())
                        print(f"{len(df)} registros agregados")
                    else:
                        print("No se encontraron registros")
                elif sub_opcion == '3':
                    import datetime
                    inicio = input("Fecha inicio (YYYY-MM-DD): ").strip()
                    fin = input("Fecha fin (YYYY-MM-DD): ").strip()
                    import pandas as pd
                    mod = __import__(scraper_mod)
                    existing = pd.read_excel(self.config['excel_file'])
                    existing['Fecha'] = pd.to_datetime(existing['Fecha']).dt.strftime("%Y-%m-%d")
                    existing_dates = set(existing['Fecha'].unique())
                    all_dates = set()
                    current = datetime.strptime(inicio, "%Y-%m-%d")
                    end_dt = datetime.strptime(fin, "%Y-%m-%d")
                    while current <= end_dt:
                        all_dates.add(current.strftime("%Y-%m-%d"))
                        current += timedelta(days=1)
                    missing = sorted(all_dates - existing_dates)
                    print(f"Fechas faltantes: {len(missing)} de {len(all_dates)}")
                    if not missing:
                        print("No hay fechas faltantes!")
                    else:
                        all_records = []
                        for i, date_str in enumerate(missing):
                            records = mod.scrape_date(date_str)
                            all_records.extend(records)
                            if (i + 1) % 10 == 0:
                                print(f"Progreso: {i+1}/{len(missing)} dias")
                            import time
                            time.sleep(1.5)
                        if all_records:
                            df = pd.DataFrame(all_records)
                            combined = mod.save_to_excel(df, self.config['excel_file'])
                            datos = combined
                            datos = self.agregar_caracteristicas_avanzadas(datos.copy())
                            print(f"{len(df)} nuevos registros agregados")
                        else:
                            print("No se encontraron nuevos registros")
            elif opcion_elegida == 16:
                print("\nGracias por usar el programa de prediccion! Saliendo...")
                break

            if opcion_elegida != 1:
                input("\nPresiona Enter para volver al menu...")
