# Changelog

Formato basado en [Keep a Changelog](https://keepachangelog.com/es/1.1.0/).
El proyecto no usa versiones semánticas todavía; se agrupa por fecha.

## [2026-12-02]

### Añadido
- `ml_ranking.py`: **formato largo por candidato** (sorteo × 37 ≈ 371k filas) con features
  causales por número (gap, frecuencias, transiciones, día/hora) y evaluación walk-forward.
- LightGBM binario y `lambdarank`, comparados contra Markov, frecuencia y azar con IC 95 %.
- `diagnostico_repeticion()`: mide la anti-repetición del histórico frente a un sorteo iid.
- `tests/test_ml_ranking.py` (6 tests): forma, gap causal, independencia del futuro, rangos y
  métricas de ranking sin regalar aciertos por empates.

### Medido
La Granjita, 3 folds, Top-25:

| Modelo | Top-25 | IC 95 % |
|---|---:|---|
| Azar | 67,57 % | — |
| Markov (1.er orden) | 71,67 % | [70,66–72,66] |
| **Ranking LightGBM (binary)** | **75,86 %** | **[74,94–76,81]** |
| Ranking LightGBM (lambdarank) | 75,54 % | [74,59–76,48] |

Cumple el criterio de cierre (> 72,8 % y IC disjunto de Markov).

### Advertencia
La mejora se explica por **anti-repetición** del histórico: un número repite al sorteo siguiente
mucho menos de lo que dicta el azar. La ganancia escala con ese efecto (`selva_plus` 78,0 %;
`lotto_activo_rd`, más iid, 67,0 %). Puede ser una propiedad de cómo se publican/recogen los
resultados, no una ley de la lotería. El modelo es causal, pero hay que comprobar si el patrón
persiste con datos nuevos.

## [2026-12-01]

### Añadido
- `ml_eval.py`: evaluación walk-forward con **intervalos de confianza al 95 %** por block
  bootstrap de días (no de filas) y comparación contra azar, Markov(1) y frecuencia acumulada.
- `ml_eval.py --excluir`: ablación de features sin duplicar el evaluador.
- `resultados/experimentos.csv`: cada corrida guarda fecha, commit, lotería, número y hash de
  features, métricas e IC. `--no-registro` permite no escribir.
- `tests/test_ml_ruido.py`: datos uniformes y barajados deben quedar a ≤ 2 errores estándar del
  azar. Protege contra la reintroducción de fuga de datos.
- UI: botón **⚖️ Comparar** para enfrentar dos métodos sobre los mismos datos (coincidencias en el
  Top y Scores lado a lado).
- UI: botón **♻️ Reentrenar** y aviso cuando el modelo no incluye los últimos sorteos.
- UI: aviso de incertidumbre junto al Score con el Top-25 de holdout, el azar y la regla de
  ±1,8 puntos.
- `DATOS_ML.md`: origen de datos, 11 features causales, tabla de ablación y motivos de retirada.
- `RUTA_MEJORAS_ML.md`: ruta viva por etapas (A–E) con resultados medidos.

### Cambiado
- Conjunto de features: **29 → 11**. Se retiraron las muertas, las redundantes y todo el
  calendario (hora, día, mes, `sin/cos`), que la ablación mostró como ruido.
- `cargar_modelo_entrenado()` compara las features guardadas con las actuales y **ignora** los
  `.pkl` desactualizados en vez de fallar con un error de forma.
- La UI avisa de que hay que reentrenar cuando el modelo es viejo.

### Retirado
- **CatBoost** del registry: 67,55 % de Top-25 (indistinguible del azar) y obligaba a mantener un
  venv aparte. El código queda en el historial de git.
- 27 features temporales nuevas (lags, ventanas, diversidad, rachas, stats lag-1) implementadas y
  **revertidas**: ningún grupo superó la base limpia.

### Corregido
- El pipeline de ML ya no mezcla columnas numéricas y categóricas en un `ColumnTransformer`
  inválido.
- Las features usadas por el modelo son todas causales (`_Prev`); las que dependían del resultado
  del propio sorteo están excluidas.
- Elegir la lotería en los combos de **Predicción** o **Dashboard** ahora sincroniza toda la app;
  antes podía usarse el Excel de una lotería con el analizador de otra.

### Medido
La Granjita, 3 folds, Top-25:

| Modelo | Top-25 | IC 95 % |
|---|---:|---|
| Azar | 67,57 % | — |
| Markov (1.er orden) | 70,66 % | [69,61–71,66] |
| Random Forest | 69,92 % | [68,90–71,00] |
| Extra Trees | 70,11 % | [69,82–71,81] |

**Todos los IC se solapan con Markov**: ningún modelo lo supera de forma significativa.

Modelos de La Granjita reentrenados con las 11 features (holdout 75/25, Top-25):

| Modelo | Top-25 |
|---|---:|
| Random Forest | 70,27 % |
| HistGradientBoosting | 70,11 % |
| Logistic Regression | 70,03 % |
| Extra Trees | 69,99 % |
| XGBoost | 68,96 % |
| LightGBM | 68,41 % |
| KNN | 66,75 % |

KNN queda por debajo del azar (67,57 %); el resto, dentro del ruido de Markov.
