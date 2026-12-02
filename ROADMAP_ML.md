# Roadmap ML — estado de ejecución

> Ejecutado sobre `main`. **Fases 0, 1, 2, 3 y 4 completadas.**
>
> **Este documento es histórico.** Lo que falta está en [`RUTA_MEJORAS_ML.md`](RUTA_MEJORAS_ML.md):
> problemas detectados tras cerrar las fases, orden de ataque y regla de decisión.

## Diagnóstico que motivó el trabajo

| Hallazgo | Evidencia / corrección |
|---|---|
| El pipeline ML **no funcionaba** | `'onehot'` no es un transformer válido → `TypeError` en `ColumnTransformer`. Corregido con `OneHotEncoder(handle_unknown='ignore')`. |
| **Fuga de datos** en las features | `Dif_Ciclica_N`, `Repite_Num`, `Mismo_Num_3`, `Racha_Num`, `Prob_Trans_Markov`, `Prob_Hist_*`, `Frecuencia_10`, `Gap_Num`… se calculan con el resultado del propio sorteo. Sustituidas por un set causal + versiones `_Prev`. |
| Métrica **in-sample** | `fit(X)` + `predict_proba(X)` sobre los mismos datos. Ahora holdout temporal + reentrenamiento final. |
| El modelo se guardaba **sin `le_y`** | Ahora se guardan clases, features, métricas y versión. |
| La **UI no exponía** ML | `combo_metodo` ahora incluye `ML: <modelo>` y ofrece entrenar si falta. |
| `train_all.py` roto | `config['analizador']` no existía; reescrito con `argparse`. |

## Fases

### Fase 0 — Evaluación honesta ✅

- [x] Baseline formal `k / n_clases` (Top-25 de 38 ≈ 65,8 %).
- [x] `ml_eval.py`: walk-forward por fecha, folds expansivos, sin shuffle.
- [x] Métricas: Top-5/10/15/25/38 + logloss, por fold y agregadas.
- [x] Referencias causales: Markov (1.er orden) y frecuencia acumulada.
- [x] `entrenar_modelo_ml()` ya no reporta precisión in-sample.
- [x] `le_y` y metadatos completos en `guardar_modelo()`.
- [x] Test de sanidad: predictor uniforme ≈ `k/n` y Markov sobre datos barajados ≈ azar.

> **Hallazgo importante:** el primer cálculo de Markov daba 77 % en Top-25, pero con datos
> barajados daba 74,9 %. La causa era que el rank se calculaba solo sobre los sucesores observados
> (conjunto de clases más pequeño que 37). Corregido con empates al promedio sobre las 37 clases:
> datos barajados vuelven a ≈ azar y la señal real desaparece (ver tabla final).

### Fase 1 — Infraestructura ✅

- [x] `MODEL_REGISTRY` (`nombre -> constructor`) en `loteria_ml.py`.
- [x] `entrenar_y_evaluar()` único para todos los modelos.
- [x] Versionado `modelos/<lotería>/<modelo>_<timestamp>.pkl` + `_meta.pkl` + puntero `_ultimo_<modelo>.json`.
- [x] `train_all.py` con `--modelos`, `--loteria`, `--listar` y menú interactivo.
- [x] `modelos_disponibles()` oculta modelos con dependencias ausentes.

### Fase 2 — Modelos nuevos ✅ (CatBoost pendiente de instalar)

- [x] `random_forest`
- [x] `extra_trees`
- [x] `hist_gradient_boosting`
- [x] `logistic_regression`
- [x] `knn`
- [x] `xgboost`
- [x] `lightgbm`
- [x] `catboost` — instalado en `.venv` (`catboost 1.2.10`); con `python3` del sistema se omite solo.
- [ ] `MLP`/`LSTM` — descartado por ahora: sin señal real no se justifica.

### Fase 3 — Integración en la UI ✅

- [x] Desplegable con `ML: Random Forest`, `ML: Extra Trees`, `ML: XGBoost`, `ML: LightGBM`,
      `ML: HistGradientBoosting`, `ML: Regresión Logística`, `ML: KNN`.
- [x] Si el modelo no está entrenado: diálogo de confirmación + entrenamiento en segundo plano
      (`ui/dialogs/progress.py`, ahora con callback `on_done`).
- [x] Columna **Score** (probabilidad %) en la tabla de resultados.
- [x] Info del método adaptada a ML (explica el baseline y el walk-forward).
- [x] Predicción causal del próximo sorteo (`construir_features_siguiente`).

## Resultados de la evaluación

`python ml_eval.py --loteria la_granjita --splits 3` · 10.128 sorteos · test 7.584 · 37 clases.
CatBoost se evaluó sobre las últimas 6.000 filas por tiempo de cómputo.

| Modelo | Top-5 | Top-10 | Top-25 | LogLoss | vs azar |
|---|---|---|---|---|---|
| Baseline (azar) | 13,51 % | 27,03 % | 67,57 % | 3,611 | — |
| **Markov (1.er orden)** | 14,25 % | 28,36 % | **70,66 %** | — | **+3,09 %** |
| Frecuencia acumulada | 13,34 % | 25,96 % | 67,83 % | — | +0,26 % |
| Random Forest | 14,65 % | 28,78 % | 69,62 % | 3,728 | +2,05 % |
| RF + Markov (α=0,7) | 14,60 % | 29,18 % | 70,64 % | 3,667 | +3,07 % |
| Extra Trees | 14,58 % | 28,12 % | 70,11 % | 4,311 | +2,54 % |
| **ET + Markov (α=0,5)** | 14,56 % | 28,65 % | **71,02 %** | 3,736 | **+3,45 %** |
| Regresión Logística | 14,16 % | 28,26 % | 69,32 % | 3,783 | +1,75 % |
| LogReg + Markov (α=0,5) | 14,44 % | 28,81 % | 70,81 % | 3,670 | +3,24 % |
| CatBoost (6.000 filas) | 13,14 % | 27,06 % | 67,55 % | 3,790 | −0,02 % |
| CatBoost + Markov (α=0,5) | 13,90 % | 26,68 % | 67,64 % | 3,726 | +0,07 % |

Lectura honesta:

- Todos los modelos superan el **azar uniforme** por 1,4–2,5 puntos en Top-25, pero solo superan la
  **frecuencia acumulada** (67,83 %) por ~1,8 puntos: el grueso de la "ventaja" es predecir las
  clases históricamente frecuentes, no estructura secuencial.
- El **ensemble** sube a todos los modelos hasta ~71 %, es decir, **los empuja hacia Markov**.
  El mejor (ET + Markov, 71,02 %) queda a 0,36 puntos de Markov solo (70,66 %): ruido, no mejora.
- **CatBoost no aporta** en este dataset (67,55 %, indistinguible del azar).
- El **logloss** de XGBoost, LightGBM y Extra Trees es peor que el de un predictor uniforme
  (3,611): están mal calibrados aunque su Top-25 sea aceptable.
- Al barajar el orden de los resultados, Markov cae al azar: el +3 % proviene de la distribución
  no uniforme de los animales, no de "memoria" del sorteo.

Conclusión: no se observa señal predictiva fuerte. Los modelos funcionan y están listos, pero
**ninguno justifica afirmar que predice mejor que la estadística simple**. El valor está en el
framework de evaluación honesto, no en el acierto.

> **Actualización 2026-12-01 (Etapas B y C de la ruta).** El conjunto se redujo de 29 a **11
> features** y el calendario se descartó por ablación. Con ese conjunto: RF 69,92 %, ET 70,11 %,
> ET + Markov 69,73 %, Markov 70,66 % [69,61–71,66]. **Todos los intervalos de confianza se
> solapan**, así que el 71,02 % de la tabla anterior no era reproducible: estaba dentro del ruido.
> La tabla de arriba queda como registro histórico. Ver [`RUTA_MEJORAS_ML.md`](RUTA_MEJORAS_ML.md).

## Fase 4 — Ensemble ✅

- [x] `markov_proba_causal()`: matriz (n × clases) de P(siguiente \| anterior) sin mirar el futuro.
- [x] Promedio de probabilidades `α·ML + (1−α)·Markov` con α = 0,5 y 0,7 en `ml_eval.py`.
- [x] `Loteria._combinar_con_markov()` y `predecir_con_modelo(..., combinar_markov=True)`.
- [x] Método **`ML + Markov (RF)`** en la UI.
- [ ] Pesos adaptativos según rendimiento walk-forward (no aporta: el óptimo siempre es Markov).

## Cómo usarlo

```bash
python run.py                                  # UI: elegir "ML: ..." en Método
python ml_eval.py --loteria la_granjita        # tabla honesta vs azar
python train_all.py --modelos todos            # entrenar todo
python -m pytest -q                            # tests
```

## Archivos tocados

| Archivo | Cambio |
|---|---|
| `loteria_ml.py` | reescrito: registry, features seguras, pipeline válido, evaluación temporal, persistencia versionada |
| `loteria_base.py` | features `_Prev`, `entrenar_modelo`, `predecir_con_modelo`, `construir_features_siguiente`, wrappers |
| `ml_eval.py` | **nuevo** — walk-forward + baseline + Markov/frecuencia causales |
| `train_all.py` | reescrito con CLI |
| `ui/widgets/prediction.py` | métodos ML, columna Score, info, entrenamiento on-demand |
| `ui/dialogs/progress.py` | callback `on_done` |
| `tests/test_ml_pipeline.py` | **nuevo** — 13 tests |
| `DATOS_ML.md` | **nuevo** — qué datos y features usan los modelos |
| `requirements.txt` | `catboost` retirado (no aportaba; ver Etapa E.5) |
| `README.md` | sección ML |

## Riesgos vigentes

- **La lotería es aleatoria**: si ninguna métrica supera el azar, el sistema sirve para análisis, no
  para ganar. Es el resultado esperado y está documentado.
- `modelos/` está en `.gitignore`: los modelos entrenados son locales.
- HistGB y KNN son lentos con muchos datos; se usan bajo demanda.
