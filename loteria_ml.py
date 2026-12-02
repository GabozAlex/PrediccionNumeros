"""
Machine Learning utilities for lottery prediction.

Contiene:
- MODEL_REGISTRY: catálogo de modelos entrenables (nombre -> constructor).
- MLModelHandler: features, pipeline, entrenamiento, evaluación temporal y guardado.

Regla de diseño: `SAFE_*_FEATURES` solo incluye columnas que dependen de sorteos
ANTERIORES. Cualquier feature derivada del propio resultado (Dif_Ciclica_N,
Repite_Num, Prob_Trans_Markov, etc.) queda fuera: es fuga de datos y no se puede
calcular al predecir el siguiente sorteo.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from datetime import datetime


# ---------------------------------------------------------------------------
# Features seguras (causales: solo usan información previa al sorteo)
# ---------------------------------------------------------------------------

SAFE_NUMERIC_FEATURES = [
    'Num_Int_Prev',
    'Lag_2_Num', 'Lag_12_Num', 'Lag_24_Num', 'Dif_Num_2',
    'Media_5_N', 'Std_5_N',
    'Dif_Ciclica_N_Prev',
]

SAFE_CATEGORICAL_FEATURES = [
    'Color_Previo', 'Paridad_Previo', 'Grupo_Ruleta_Previo',
]

# Conjunto reducido tras la ablación de la Etapa B (ver RUTA_MEJORAS_ML.md).
# Se midió en walk-forward sobre La Granjita (3 folds, Top-25):
#   - 29 features originales .......... RF 69,62 % · ET 70,11 %
#   - 11 features (este conjunto) ...... RF 69,92 % · ET 70,11 %
#   - 48 features (con las nuevas) ..... RF 68,33 % · ET 68,19 %   ← peor
# Columnas retiradas y motivo:
#   - Calendario (Hora_Num, Dia_Semana, Mes, Es_Fin_Semana y los 6 sin/cos):
#     quitarlo sube el Top-25 (ET 68,58 → 70,11) y volver a ponerlo lo baja (67,97).
#     En un sorteo justo la hora o el mes no pueden influir: era ruido.
#   - Mismo_Num_3_Prev: 0 en el 100 % de las filas.
#   - Racha_Num_Prev: 1 en el 99,1 % de las filas.
#   - Repite_Num_Prev / Repite_Animal_Prev / Mismo_Animal_3_Sorteos_Prev: < 1 % de casos.
#   - Media_Movil_5 / Std_Movil_5: correlación 0,86 con Media_5_N / Std_5_N.
#   - Posicion_Previo: duplica Num_Int_Prev (Numero == Num_Int en el 97,6 %).
#   - Lags 3/6/36/84, ventanas 10/20/50, diversidad, rachas y stats lag-1:
#     ningún grupo superó la base limpia; se descartaron.


# ---------------------------------------------------------------------------
# Registry de modelos
# ---------------------------------------------------------------------------

def _build_random_forest():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)


def _build_extra_trees():
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(n_estimators=300, max_depth=18, random_state=42, n_jobs=-1)


def _build_hist_gradient_boosting():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.1, max_depth=6,
                                          early_stopping=False, random_state=42)


def _build_xgboost():
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                         random_state=42, eval_metric='mlogloss', n_jobs=-1)


def _build_lightgbm():
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=200, num_leaves=31, max_depth=5,
                              learning_rate=0.1, random_state=42, n_jobs=-1, verbose=-1)


def _build_logistic_regression():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=500, C=1.0)


def _build_knn():
    from sklearn.neighbors import KNeighborsClassifier
    return KNeighborsClassifier(n_neighbors=25, weights='uniform', n_jobs=-1)


MODEL_REGISTRY = {
    'random_forest': {'label': 'Random Forest', 'builder': _build_random_forest, 'requires': 'sklearn'},
    'extra_trees': {'label': 'Extra Trees', 'builder': _build_extra_trees, 'requires': 'sklearn'},
    'xgboost': {'label': 'XGBoost', 'builder': _build_xgboost, 'requires': 'xgboost'},
    'lightgbm': {'label': 'LightGBM', 'builder': _build_lightgbm, 'requires': 'lightgbm'},
    'hist_gradient_boosting': {'label': 'HistGradientBoosting', 'builder': _build_hist_gradient_boosting, 'requires': 'sklearn'},
    'logistic_regression': {'label': 'Regresión Logística', 'builder': _build_logistic_regression, 'requires': 'sklearn'},
    'knn': {'label': 'KNN', 'builder': _build_knn, 'requires': 'sklearn'},
}

# CatBoost se retiró del registry (2026-12-01): 67,55 % de Top-25 ≈ azar y obligaba a
# mantener un venv aparte. Ver RUTA_MEJORAS_ML.md, Etapa E.5. El código quedó en el
# historial de git por si se quiere recuperar.


def modelos_disponibles():
    """Devuelve {slug: label} solo de los modelos cuyas dependencias están instaladas."""
    disponibles = {}
    for slug, info in MODEL_REGISTRY.items():
        try:
            info['builder']()
            disponibles[slug] = info['label']
        except Exception:
            continue
    return disponibles


def construir_modelo(slug):
    """Instancia el modelo del registry. Lanza KeyError/ImportError si no está disponible."""
    if slug not in MODEL_REGISTRY:
        raise KeyError(f"Modelo no registrado: {slug}")
    return MODEL_REGISTRY[slug]['builder']()


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

class MLModelHandler:
    """Features, pipelines, entrenamiento, evaluación temporal y persistencia."""

    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        self.numeric_features = list(SAFE_NUMERIC_FEATURES)
        self.categorical_features = list(SAFE_CATEGORICAL_FEATURES)

    # -- Preprocesamiento ---------------------------------------------------

    def _preprocesador(self, numeric_features, categorical_features):
        """ColumnTransformer válido: num passthrough + OneHotEncoder real."""
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder

        return ColumnTransformer(
            transformers=[
                ('num', 'passthrough', list(numeric_features)),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), list(categorical_features)),
            ],
            remainder='drop',
            sparse_threshold=0,
        )

    def crear_pipeline_ml(self, modelo, numeric_features=None, categorical_features=None):
        """Crea el pipeline (preprocesador + modelo)."""
        from sklearn.pipeline import Pipeline

        if numeric_features is None:
            numeric_features = self.numeric_features
        if categorical_features is None:
            categorical_features = self.categorical_features

        return Pipeline([
            ('preprocessor', self._preprocesador(numeric_features, categorical_features)),
            ('model', modelo),
        ])

    def preparar_datos_ml_completo(self, datos):
        """Devuelve X, Y, le_y, numeric_features, categorical_features, available_features."""
        X, y = self._preparar_datos_para_ml(datos)
        from sklearn.preprocessing import LabelEncoder
        le_y = LabelEncoder()
        Y = le_y.fit_transform(y.astype(int))
        available_features = self.numeric_features + self.categorical_features
        return X, Y, le_y, list(self.numeric_features), list(self.categorical_features), available_features

    def _preparar_datos_para_ml(self, datos):
        """X/y ordenados por fecha (sin shuffle) y sin NaN en features."""
        df = datos.copy()
        if 'Fecha' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['Fecha']):
            df['Fecha'] = pd.to_datetime(df['Fecha'])
        df = df.sort_values('Fecha').reset_index(drop=True)
        feat_cols = self.numeric_features + self.categorical_features
        missing = [c for c in feat_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"Faltan features para ML: {missing}. "
                "Ejecuta loteria.agregar_caracteristicas_avanzadas(datos) antes de entrenar."
            )
        df_ml = df.dropna(subset=feat_cols + ['Num_Int']).copy()
        X = df_ml[feat_cols]
        y = df_ml['Num_Int']
        return X, y

    # -- Métricas -----------------------------------------------------------

    def _metricas_topk(self, y_true, proba, classes):
        """Top-k accuracy + logloss. `y_true` contiene valores de clase (no índices)."""
        classes = np.asarray(classes)
        n = len(y_true)
        if n == 0:
            return {'n': 0}
        col = {int(c): i for i, c in enumerate(classes)}
        idx = np.array([col.get(int(v), -1) for v in y_true])
        valid = idx >= 0
        out = {'n': int(n), 'n_clases': int(len(classes))}
        if valid.sum() == 0:
            return out

        proba = np.asarray(proba)
        p_true = proba[np.arange(n), idx]
        out['logloss'] = float(-np.mean(np.log(np.clip(p_true[valid], 1e-12, 1.0))))

        # rank 0-based = cuántas clases tienen probabilidad estrictamente mayor
        order = np.argsort(-proba, axis=1)
        ranks = np.empty(n, dtype=int)
        for i in range(n):
            ranks[i] = int(np.where(order[i] == idx[i])[0][0]) if valid[i] else 10 ** 9

        for k in (5, 10, 15, 25, 38):
            out[f'top{k}'] = float((ranks < k).mean())
        out['baseline_top25'] = float(min(25, len(classes)) / len(classes))
        return out

    def calcular_precision_top_k(self, y_real, y_proba, k=3):
        """Compatibilidad: precisión Top-K sobre índices ya codificados."""
        top_k_indices = np.argsort(y_proba, axis=1)[:, -k:]
        aciertos = sum(1 for i, real in enumerate(y_real) if real in top_k_indices[i])
        return aciertos / len(y_real) if len(y_real) else 0.0

    # -- Entrenamiento ------------------------------------------------------

    def dividir_temporal(self, X, Y, frac_train=0.75):
        """Split temporal posicional: el test siempre es posterior al train."""
        corte = int(len(X) * frac_train)
        if corte <= 0 or corte >= len(X):
            raise ValueError(f"Datos insuficientes para split temporal (n={len(X)})")
        return X.iloc[:corte], Y[:corte], X.iloc[corte:], Y[corte:]

    def entrenar_modelo_ml(self, X, Y, modelo, modelo_nombre,
                           numeric_features=None, categorical_features=None, frac_train=0.75):
        """Entrena, evalúa en holdout temporal y reentrena con todo.

        Devuelve (pipeline_final, metricas). Las métricas SIEMPRE son del holdout,
        nunca in-sample.
        """
        if numeric_features is None:
            numeric_features = self.numeric_features
        if categorical_features is None:
            categorical_features = self.categorical_features

        X_train, Y_train, X_test, Y_test = self.dividir_temporal(X, Y, frac_train)

        pipe_eval = self.crear_pipeline_ml(modelo, numeric_features, categorical_features)
        pipe_eval.fit(X_train, Y_train)

        proba = pipe_eval.predict_proba(X_test)
        classes = np.asarray(pipe_eval.classes_)
        metricas = self._metricas_topk(np.asarray(Y_test), proba, classes)
        metricas.update({
            'modelo': modelo_nombre,
            'n_train': int(len(X_train)),
            'n_test': int(len(X_test)),
            'frac_train': frac_train,
            'timestamp': datetime.now().isoformat(),
        })

        self.logger.info(
            f"{modelo_nombre}: Train={metricas['n_train']} Test={metricas['n_test']} | "
            f"Top-5={metricas.get('top5', 0):.2%} Top-10={metricas.get('top10', 0):.2%} "
            f"Top-25={metricas.get('top25', 0):.2%} (baseline {metricas.get('baseline_top25', 0):.2%})"
        )

        # Reentrenar con todo el histórico para el modelo que se guarda/predice
        pipeline = self.crear_pipeline_ml(modelo, numeric_features, categorical_features)
        pipeline.fit(X, Y)
        return pipeline, metricas

    def entrenar_y_evaluar(self, nombre_modelo, datos):
        """Entrena cualquier modelo del registry con evaluación honesta y lo guarda."""
        if nombre_modelo not in MODEL_REGISTRY:
            raise KeyError(f"Modelo no registrado: {nombre_modelo}")

        X, y = self._preparar_datos_para_ml(datos)
        from sklearn.preprocessing import LabelEncoder
        le_y = LabelEncoder()
        Y = le_y.fit_transform(y.astype(int))

        modelo = construir_modelo(nombre_modelo)
        pipeline, metricas = self.entrenar_modelo_ml(
            X, Y, modelo, nombre_modelo,
            self.numeric_features, self.categorical_features
        )
        metricas['features'] = self.numeric_features + self.categorical_features
        metricas['clases'] = [int(c) for c in le_y.classes_]

        hasta = None
        for columna in ('Timestamp', 'Fecha'):
            if columna in datos.columns:
                hasta = pd.to_datetime(datos[columna], errors='coerce').max()
                break

        self.guardar_modelo(pipeline, le_y, metricas, nombre_modelo,
                            features=self.numeric_features + self.categorical_features,
                            entrenado_hasta=hasta)
        return pipeline, metricas

    # -- Compatibilidad: métodos por modelo ---------------------------------

    def _entrenar_por_registry(self, slug, datos):
        try:
            pipeline, _ = self.entrenar_y_evaluar(slug, datos)
            return pipeline
        except Exception as e:
            self.logger.error(f"{slug} no disponible: {e}")
            return None

    def random_forest_optimizado(self, datos):
        return self._entrenar_por_registry('random_forest', datos)

    def extra_trees_optimizado(self, datos):
        return self._entrenar_por_registry('extra_trees', datos)

    def xgboost_optimizado(self, datos):
        return self._entrenar_por_registry('xgboost', datos)

    def lightgbm_optimizado(self, datos):
        return self._entrenar_por_registry('lightgbm', datos)

    def hist_gradient_boosting_optimizado(self, datos):
        return self._entrenar_por_registry('hist_gradient_boosting', datos)

    def logistic_regression_optimizado(self, datos):
        return self._entrenar_por_registry('logistic_regression', datos)

    def knn_optimizado(self, datos):
        return self._entrenar_por_registry('knn', datos)

    def entrenar_modelo_con_optimizacion(self, X, Y, tipo_modelo, numeric_features=None, categorical_features=None):
        """Compatibilidad: entrena con búsqueda de hiperparámetros (RF/XGB)."""
        if tipo_modelo == 'rf':
            modelo_opt = self.optimizar_hiperparametros_rf(X, Y, numeric_features, categorical_features)
        elif tipo_modelo == 'xgb':
            modelo_opt = self.optimizar_hiperparametros_xgb(X, Y, numeric_features, categorical_features)
        else:
            raise ValueError(f"Modelo no soportado: {tipo_modelo}")

        X_train, Y_train, X_test, Y_test = self.dividir_temporal(X, Y)
        proba = modelo_opt.predict_proba(X_test)
        proba_train = modelo_opt.predict_proba(X_train)
        clases = np.asarray(modelo_opt.classes_)
        metricas = self._metricas_topk(np.asarray(Y_test), proba, clases)
        metricas.update({
            'modelo': tipo_modelo,
            'n_train': int(len(X_train)),
            'n_test': int(len(X_test)),
            'top25_in_sample': float(
                self._media_hits_rank(np.asarray(Y_train), proba_train, clases, k=25)
            ),
            'timestamp': datetime.now().isoformat(),
        })
        return modelo_opt, metricas

    @staticmethod
    def _media_hits_rank(y_true, proba, classes, k=25):
        col = {int(c): i for i, c in enumerate(np.asarray(classes))}
        idx = np.array([col.get(int(v), -1) for v in y_true])
        order = np.argsort(-proba, axis=1)
        hits = 0
        for i in range(len(y_true)):
            if idx[i] < 0:
                continue
            rank = int(np.where(order[i] == idx[i])[0][0])
            hits += int(rank < k)
        return hits / len(y_true) if len(y_true) else 0.0

    def optimizar_hiperparametros_rf(self, X, Y, numeric_features=None, categorical_features=None, cv=3):
        """Búsqueda de hiperparámetros para Random Forest (TimeSeriesSplit)."""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
        from sklearn.pipeline import Pipeline

        if numeric_features is None:
            numeric_features = self.numeric_features
        if categorical_features is None:
            categorical_features = self.categorical_features

        pipeline = Pipeline([
            ('preprocessor', self._preprocesador(numeric_features, categorical_features)),
            ('model', RandomForestClassifier(random_state=42, n_jobs=-1)),
        ])
        param_grid = {
            'model__n_estimators': [100, 200, 500],
            'model__max_depth': [None, 10, 20, 30],
            'model__min_samples_split': [2, 5, 10],
            'model__min_samples_leaf': [1, 2, 4],
        }
        grid_search = RandomizedSearchCV(
            pipeline, param_grid, cv=TimeSeriesSplit(n_splits=cv),
            n_jobs=-1, verbose=1, scoring='accuracy', n_iter=20, random_state=42,
        )
        grid_search.fit(X, Y)
        self.logger.info(f"Mejor RF: {grid_search.best_params_}")
        return grid_search.best_estimator_

    def optimizar_hiperparametros_xgb(self, X, Y, numeric_features=None, categorical_features=None, cv=3):
        """Búsqueda de hiperparámetros para XGBoost (TimeSeriesSplit)."""
        from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
        from sklearn.pipeline import Pipeline
        from xgboost import XGBClassifier

        if numeric_features is None:
            numeric_features = self.numeric_features
        if categorical_features is None:
            categorical_features = self.categorical_features

        pipeline = Pipeline([
            ('preprocessor', self._preprocesador(numeric_features, categorical_features)),
            ('model', XGBClassifier(random_state=42, eval_metric='mlogloss', n_jobs=-1)),
        ])
        param_grid = {
            'model__n_estimators': [100, 200, 500],
            'model__learning_rate': [0.01, 0.05, 0.1],
            'model__max_depth': [3, 6, 9],
            'model__min_child_weight': [1, 3, 5],
            'model__subsample': [0.8, 0.9, 1.0],
            'model__colsample_bytree': [0.8, 0.9, 1.0],
        }
        grid_search = RandomizedSearchCV(
            pipeline, param_grid, cv=TimeSeriesSplit(n_splits=cv),
            n_jobs=-1, verbose=1, scoring='accuracy', n_iter=20, random_state=42,
        )
        grid_search.fit(X, Y)
        self.logger.info(f"Mejor XGB: {grid_search.best_params_}")
        return grid_search.best_estimator_

    # -- Persistencia -------------------------------------------------------

    def _modelo_dir(self, modelo_dir=None):
        if modelo_dir is None:
            modelo_dir = self.config.get('modelos_dir') or \
                f"modelos/{self.config.get('nombre_modelo', 'default')}"
        return modelo_dir

    def _puntero_path(self, modelo_dir, nombre_modelo):
        return os.path.join(modelo_dir, f"_ultimo_{nombre_modelo}.json")

    def guardar_modelo(self, modelo, le_y, metricas, nombre_modelo, modelo_dir=None,
                       features=None, entrenado_hasta=None):
        """Guarda modelo + metadatos con nombre versionado por timestamp."""
        modelo_dir = self._modelo_dir(modelo_dir)
        os.makedirs(modelo_dir, exist_ok=True)

        version = datetime.now().strftime('%Y%m%d_%H%M%S')
        base = f"{nombre_modelo}_{version}"

        modelo_path = os.path.join(modelo_dir, f"{base}.pkl")
        joblib.dump(modelo, modelo_path)

        metadatos = {
            'modelo': nombre_modelo,
            'version': version,
            'metricas': metricas,
            'le_y': le_y,
            'features': list(features) if features is not None
                        else (self.numeric_features + self.categorical_features),
            'entrenado_hasta': str(entrenado_hasta) if entrenado_hasta is not None else None,
            'config': self.config,
            'timestamp': datetime.now().isoformat(),
        }
        meta_path = os.path.join(modelo_dir, f"{base}_meta.pkl")
        joblib.dump(metadatos, meta_path)

        with open(self._puntero_path(modelo_dir, nombre_modelo), 'w', encoding='utf-8') as fh:
            json.dump({'version': version, 'modelo': nombre_modelo}, fh)

        self.logger.info(f"Modelo guardado: {modelo_path}")
        return modelo_path

    def cargar_modelo(self, modelo_path):
        return joblib.load(modelo_path)

    def cargar_modelo_entrenado(self, nombre_modelo):
        """Carga (pipeline, metadatos) usando el puntero; None si no existe.

        Si el modelo guardado se entrenó con otro conjunto de features (por ejemplo,
        antes de una limpieza), se ignora: predecir con él daría un error de forma.
        El llamador lo trata como "no entrenado" y puede reentrenarlo.
        """
        modelo_dir = self._modelo_dir()
        puntero = self._puntero_path(modelo_dir, nombre_modelo)
        features_actuales = list(self.numeric_features) + list(self.categorical_features)

        versiones = []
        if os.path.exists(puntero):
            try:
                with open(puntero, encoding='utf-8') as fh:
                    versiones.append(json.load(fh).get('version'))
            except Exception:
                pass

        # Fallback: la versión más reciente por timestamp en el nombre
        import glob
        for ruta in sorted(glob.glob(os.path.join(modelo_dir, f"{nombre_modelo}_*.pkl")), reverse=True):
            if ruta.endswith('_meta.pkl'):
                continue
            v = os.path.basename(ruta)[len(nombre_modelo) + 1:-4]
            if v not in versiones:
                versiones.append(v)

        for version in versiones:
            if not version:
                continue
            modelo_path = os.path.join(modelo_dir, f"{nombre_modelo}_{version}.pkl")
            meta_path = os.path.join(modelo_dir, f"{nombre_modelo}_{version}_meta.pkl")
            if not os.path.exists(modelo_path):
                continue
            try:
                meta = joblib.load(meta_path) if os.path.exists(meta_path) else {}
                guardadas = meta.get('features')
                if guardadas and list(guardadas) != features_actuales:
                    self.logger.warning(
                        f"Modelo {nombre_modelo} ({version}) desactualizado: "
                        f"{len(guardadas)} features guardadas vs {len(features_actuales)} actuales. "
                        "Se ignora; hay que reentrenar."
                    )
                    continue
                pipeline = joblib.load(modelo_path)
                return pipeline, meta
            except Exception as e:
                self.logger.error(f"Error cargando {modelo_path}: {e}")
        return None

    def info_modelo(self, nombre_modelo):
        """Metadatos del modelo vigente sin cargar el pipeline; None si no hay o está viejo."""
        modelo_dir = self._modelo_dir()
        puntero = self._puntero_path(modelo_dir, nombre_modelo)
        if not os.path.exists(puntero):
            return None
        try:
            with open(puntero, encoding='utf-8') as fh:
                version = json.load(fh).get('version')
            meta_path = os.path.join(modelo_dir, f"{nombre_modelo}_{version}_meta.pkl")
            if not os.path.exists(meta_path):
                return None
            meta = joblib.load(meta_path)
            guardadas = meta.get('features')
            actuales = list(self.numeric_features) + list(self.categorical_features)
            if guardadas and list(guardadas) != actuales:
                return None
            return meta
        except Exception as e:
            self.logger.error(f"Error leyendo metadatos de {nombre_modelo}: {e}")
            return None

    def cargar_ultimo_modelo(self, tipo_modelo):
        """Compatibilidad: devuelve solo el pipeline."""
        cargado = self.cargar_modelo_entrenado(tipo_modelo)
        return cargado[0] if cargado else None

    # -- Predicción ---------------------------------------------------------

    def predecir_proba(self, pipeline, X):
        return pipeline.predict_proba(X)

    def top_k_desde_proba(self, proba, le_y, k=25):
        """Convierte un vector de probabilidades en [(num, prob), ...] ordenado."""
        proba = np.asarray(proba).ravel()
        clases = le_y.classes_ if le_y is not None else np.arange(len(proba))
        indices = np.argsort(-proba)[:k]
        return [(int(clases[i]), float(proba[i])) for i in indices]

    def predecir_top_k_por_hora(self, pipeline, le_y, df_ml, k=25):
        """Compatibilidad: Top-K para cada fila de df_ml."""
        probabilidades = pipeline.predict_proba(df_ml)
        predicciones = []
        for i in range(len(probabilidades)):
            indices_top_k = np.argsort(probabilidades[i])[-k:][::-1]
            for idx in indices_top_k:
                pred_num = le_y.classes_[idx]
                prob = probabilidades[i][idx]
                predicciones.append((pred_num, prob))
        return predicciones

    def simular_estrategia(self, datos, top_10_map):
        """Compatibilidad: simula aciertos a partir de un mapa por hora."""
        aciertos = 0
        total_apuestas = 0
        for i in range(1, len(datos)):
            hora_actual = datos.iloc[i]['Hora']
            if hora_actual in top_10_map:
                numero_predicho = top_10_map[hora_actual][0]
                numero_real = datos.iloc[i]['Num_Int']
                if numero_predicho == numero_real:
                    aciertos += 1
                total_apuestas += 1
        if total_apuestas > 0:
            return {
                'aciertos': aciertos,
                'total_apuestas': total_apuestas,
                'precision': aciertos / total_apuestas,
            }
        return {'aciertos': 0, 'total_apuestas': 0, 'precision': 0}
