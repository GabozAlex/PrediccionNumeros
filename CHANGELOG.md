# Changelog

Formato basado en [Keep a Changelog](https://keepachangelog.com/es/1.1.0/).
El proyecto no usa versiones semánticas todavía; se agrupa por fecha.

## [2026-12-02]

### Añadido
- `ml_ranking.py`: **formato largo por candidato** (sorteo × 38 ≈ 469k filas con los datos
  actuales) con features causales por número (gap, frecuencias, transiciones, día/hora) y
  evaluación walk-forward.
- `ml_prospectivo.py`: **validación prospectiva** con el modelo congelado en una fecha y
  simulación económica según el multiplicador de pago.
- LightGBM binario y `lambdarank`, comparados contra Markov, frecuencia y azar con IC 95 %.
- `diagnostico_repeticion()`: mide la anti-repetición del histórico frente a un sorteo iid.
- Tests: `test_ml_ranking.py` (6), `test_ml_prospectivo.py` (5) y `test_animal_alias.py` (1).
- **2.028 sorteos reales** de La Granjita (2026-06-13 → 2026-12-02) agregados al Excel. Los días
  25–28 de junio no están publicados en la fuente.

### Corregido
- **Bug ZEBRA/CEBRA:** el scraper devuelve `ZEBRA` y el diccionario usa `CEBRA` (número 23);
  `load_and_prepare_data` borraba esas filas en silencio (286 históricas + 52 del test). Se añadió
  `ALIAS_ANIMALES` en `utils.py`. Ahora hay **38 clases** y el azar real del Top-25 es **65,79 %**
  (antes se calculaba 67,57 % con 37 clases). Los números anteriores quedan superados.
- Todos los modelos de La Granjita se reentrenaron con la clase 23 incluida.

### Medido
Walk-forward corregido, La Granjita, 3 folds:

| Modelo | Top-5 | Top-10 | Top-25 | IC 95 % |
|---|---:|---:|---:|---|
| Azar | 13,16 % | 26,32 % | 65,79 % | — |
| Markov (1.er orden) | 14,01 % | 27,33 % | 70,04 % | [69,07–71,03] |
| **Ranking LightGBM (binary)** | 16,39 % | 31,68 % | **75,05 %** | **[74,20–75,86]** |
| Ranking LightGBM (lambdarank) | 15,60 % | 30,61 % | 73,52 % | [72,55–74,45] |

**Prospectivo** (modelo congelado en 2026-06-12, 2.028 sorteos nuevos): Top-25 **74,46 %** vs
Markov 69,18 % vs azar 65,79 %. Persiste entre 70,3 % y 80,0 % por mes.

**Economía a 30×** (1 unidad por animal): Top-5 −1,5 % [−11,2 %, +9,2 %], Top-10 −5,8 %,
Top-25 −10,7 %. Ningún Top-k es rentable a 30×; a 32× el Top-5 pasa a +5,1 %.

### Reentrenamiento (holdout 25 %, 38 clases)
| Modelo | Top-5 | Top-10 | Top-25 |
|---|---:|---:|---:|
| Regresión Logística | 13,56 % | 27,38 % | 68,28 % |
| XGBoost | 14,59 % | 27,73 % | 68,05 % |
| HistGradientBoosting | 14,72 % | 27,57 % | 68,02 % |
| KNN | 13,40 % | 27,18 % | 67,15 % |
| LightGBM | 14,62 % | 28,24 % | 66,99 % |
| Random Forest | 14,11 % | 28,12 % | 66,96 % |
| Extra Trees | 13,43 % | 27,18 % | 66,54 % |

### Advertencia
La mejora se explica por **anti-repetición** del histórico: un número repite al sorteo siguiente
mucho menos de lo que dicta el azar. La ganancia escala con ese efecto (`selva_plus` 78,0 %;
`lotto_activo_rd`, más iid, 67,0 %). Puede ser una propiedad de cómo se publican/recogen los
resultados, no una ley de la lotería. El ranking ordena mejor, pero **a 30× no vence al margen de
la casa**: el multiplicador real de pago es la variable decisiva.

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
