# Sistema de Predicción de Loterías (38 Animales)

Sistema multiplotería para análisis, predicción y scraping de resultados de loterías de animales. Combina métodos estadísticos y utilidades de Machine Learning (según los módulos incluidos).

## Requisitos

- Python 3.8+
- Dependencias en `requirements.txt` (pandas, numpy, openpyxl, scikit-learn, xgboost, lightgbm, requests, beautifulsoup4, lxml, tkinter vía sistema)

Instalación rápida:

```bash
pip install -r requirements.txt
```

## Documentación

| Documento | Contenido |
|---|---|
| [`DATOS_ML.md`](DATOS_ML.md) | Qué datos y features entran a los modelos, y cuáles se excluyen por fuga |
| [`ROADMAP_ML.md`](ROADMAP_ML.md) | Fases 0–4 ejecutadas y resultados de la evaluación walk-forward |
| [`RUTA_MEJORAS_ML.md`](RUTA_MEJORAS_ML.md) | **Vigente** — problemas actuales, etapas A–E y regla de decisión |
| [`CHANGELOG.md`](CHANGELOG.md) | Cambios por fecha: limpieza ML, medición y producto |
| [`UI-Refactor-UI.md`](UI-Refactor-UI.md) | Notas del refactor de la interfaz |
| [`PLAN_CORRECCION_TECNICA.txt`](PLAN_CORRECCION_TECNICA.txt) | Histórico (pre-refactor) |

## Ejecución

```bash
python run.py
```

Alternativa:

```bash
python -m ui.main
```

## Interfaz (resumen)

- **Predicción**: elegir lotería/método/Top y generar predicciones (incluye opciones como GxHora y métodos de frecuencia/Markov según la UI). También incluye los modelos de Machine Learning como métodos `ML: …`.
- **Dashboard**: tablas y comparativas por método y Top; los cálculos de aciertos usan evaluación temporal **walk-forward** (solo datos anteriores a cada paso) para reducir fuga de datos en el análisis mostrado. Puede tardar con historiales grandes (se ejecuta en segundo plano con caché en memoria).
- **Scraper**: descarga/rango y herramientas de guardado desde la interfaz.

## Machine Learning

> **¿Qué datos y features usan los modelos?** Ver [`DATOS_ML.md`](DATOS_ML.md): origen (Excel por
> lotería), volumen, variable objetivo, las 11 features causales, la ablación que justifica ese
> conjunto, las features excluidas por fuga de datos, el reparto temporal y dónde se guardan los
> modelos.

### Modelos incluidos

| Slug | Modelo | Dependencia |
|---|---|---|
| `random_forest` | Random Forest | scikit-learn |
| `extra_trees` | Extra Trees | scikit-learn |
| `hist_gradient_boosting` | HistGradientBoosting | scikit-learn |
| `logistic_regression` | Regresión Logística | scikit-learn |
| `knn` | K-Nearest Neighbors | scikit-learn |
| `xgboost` | XGBoost | xgboost |
| `lightgbm` | LightGBM | lightgbm |

Los modelos no disponibles (dependencia ausente) se omiten automáticamente de la UI y del entrenamiento.

> **CatBoost se retiró el 2026-12-01.** Daba 67,55 % de Top-25 (indistinguible del azar) y
> obligaba a mantener un venv aparte. El código quedó en el historial de git.

### Ensemble ML + Markov

Además de cada modelo suelto, la UI incluye **`ML + Markov (RF)`**: promedia la distribución de
probabilidades del Random Forest con la de transiciones de Markov(1) del último resultado
(peso 50/50). En la evaluación walk-forward esto **acerca los modelos a Markov**, que por sí solo
está en ~70,7 % de Top-25; con el conjunto limpio de features, **ningún modelo separa su intervalo
de confianza del de Markov**. Ver `ROADMAP_ML.md` y `RUTA_MEJORAS_ML.md`.

### CatBoost (retirado)

CatBoost se evaluó en un venv aislado (PEP 668 impide instalarlo en el Python del sistema) y
**no aportó**: 67,55 % de Top-25, indistinguible del azar. Se retiró del registry para no
mantener una dependencia y un entorno extra. Sigue disponible en el historial de git.

### Formato largo por candidato (Etapa D)

`ml_ranking.py` cambia la formulación: en vez de una fila por sorteo, genera **una fila por
(sorteo, candidato)** (~469.000 filas con los 12.442 sorteos × 38 candidatos actuales) y entrena
LightGBM binario o `lambdarank`. Cada número recibe features propias y causales: gap desde su
última aparición, frecuencia reciente, P(candidato | anterior), preferencia por día/hora y relación
con el sorteo previo.

```bash
python3 ml_ranking.py --loteria la_granjita --splits 3
python3 ml_ranking.py --loteria la_granjita --modelos binary --no-registro
python3 ml_ranking.py --loteria la_granjita --solo-dataset
```

En La Granjita (3 folds, datos corregidos): **75,05 % Top-25** [74,20–75,86] frente a **70,04 %**
de Markov [69,07–71,03] y 65,79 % del azar. El IC no se solapa: es la primera formulación que
supera a Markov de forma significativa.

### Validación prospectiva y economía

`ml_prospectivo.py` entrena solo con sorteos hasta una fecha y evalúa los **reales** posteriores.
Con corte en 2026-06-12 y 2.028 sorteos nuevos, el Top-25 fue **74,46 %** frente a 69,18 % de
Markov y 65,79 % del azar: **la señal persiste fuera de muestra**.

```bash
python3 ml_prospectivo.py --loteria la_granjita --corte 2026-06-12 --pago 30
python3 ml_prospectivo.py --loteria la_granjita --corte 2026-06-12 --pago 32 --guardar
```

Ojo con la economía: con pago 30×, cubrir k animales exige acertar más de k/30. En esos 2.028
sorteos, el Top-5 dio **−1,5 %** de ROI [−11,2 %, +9,2 %], el Top-10 −5,8 % y el Top-25 **−10,7 %**.
A 30× ningún Top-k es rentable; a 32× el Top-5 pasa a +5,1 %. **El orden del modelo es mejor que
el azar, pero eso no garantiza ganar: el multiplicador de pago manda.** Ver `DATOS_ML.md` §9.

**Advertencia:** la ganancia se explica por la **anti-repetición** del histórico (un número repite
al sorteo siguiente mucho menos de lo que dicta el azar). La mejora escala con ese efecto
(`selva_plus` 78,0 %; `lotto_activo_rd`, más iid, 67,0 %), así que puede ser una propiedad de cómo
se publican/recogen los resultados y no una ley de la lotería. Ver `DATOS_ML.md` §9.

### Predecir el próximo sorteo (Top-5 por hora)

El ranking no es una lista fija del día: se calcula **por sorteo** (fecha + hora), usando el
resultado anterior y el historial. Para el próximo turno:

```bash
python3 ml_ranking.py --loteria la_granjita --siguiente --top 5
python3 ml_ranking.py --loteria la_granjita --hora 10:00 --prev CEBRA --top 5
python3 ml_ranking.py --loteria la_granjita --resto-dia --top 5
```

- `--siguiente`: infiere el próximo turno (si el último fue 19:00, salta al 08:00 del día siguiente).
- `--hora 10:00`: pide ese turno; si ya pasó, lo toma como el día siguiente.
- `--prev CEBRA`: simula que el sorteo anterior salió CEBRA (responde “si a las 9 salió X…”).
- `--resto-dia`: el primer turno es exacto; los siguientes son **escenarios** que asumen que salió
  el Top-1 del turno previo.

Ejemplo real (2026-12-02 19:00 = GALLINA):

```text
Último resultado: GALLINA (25)
Próximo sorteo: 2026-12-03 08:00

   #  Animal        Núm    Score
   1  TIGRE          10    3.91%
   2  PALOMA         14    3.90%
   3  LEON            5    3.61%
   4  PAVO           17    3.61%
   5  PESCADO        33    3.58%
```

### ¿Qué modelo acierta más?

Walk-forward (WF) con 38 clases y 3 folds, y validación prospectiva (P) con 2.028 sorteos reales:

| Modelo | Top-1 | Top-5 | Top-10 | Top-25 |
|---|---:|---:|---:|---:|
| **Ranking LightGBM (binary)** | 2,96 %* | **16,39 % WF / 16,42 % P** | 31,68 / 31,41 | **75,05 / 74,46** |
| Ranking LightGBM (lambdarank) | — | 14,95 % | 30,72 | 73,57 |
| KNN + Markov α=0,5 | — | 14,84 % | 29,91 | 70,39 |
| Regresión Logística + Markov α=0,7 | — | 14,76 % | 28,69 | 68,57 |
| Markov (1.er orden) | 3,55 %* | 14,01 / 14,45 | 27,33 / 28,40 | 70,04 / 69,18 |
| Azar | 2,63 %* | 13,16 % | 26,32 % | 65,79 % |

\* Top-1 del test prospectivo. El ranking gana en Top-5/10/25, pero **no en Top-1**: para acertar
el animal exacto, Markov tuvo más aciertos (3,55 % vs 2,96 %), aunque ambos son muy ruidosos.

**Ojo:** el Top-5 del ranking (16,42 %) está justo por debajo del break-even a 30× (16,67 %). El
modelo ordena mejor, pero a 30× sigue sin ser rentable.

### Cobertura Top-10 / Top-15 por hora y por lotería

`analisis_cobertura_horas.py` evalúa 60 días completos en bloques walk-forward de 15 días
(720 sorteos por lotería), con pago 30× y 1 unidad por animal de la cobertura:

```bash
python3 analisis_cobertura_horas.py --dias 60 --bloque 15
# Excel: resultados/analisis_horas_top10_top15.xlsx
```

| Lotería | Ventana | Top-5 | Top-10 | Top-15 | Top-25 | ROI Top-10 | ROI Top-15 |
|---|---|---:|---:|---:|---:|---:|---:|
| La Granjita | 2026-10-04 → 12-02 | 15,69 % | 28,75 % | 43,89 % | 71,39 % | −13,75 % | −12,22 % |
| Lotto Activo | 2026-09-30 → 11-28 | 19,44 % | 35,28 % | 50,28 % | 76,25 % | **+5,83 %** | +0,56 % |
| Selva Plus | 2026-07-02 → 08-30 | 17,08 % | 34,86 % | 51,53 % | 77,08 % | **+4,58 %** | **+3,06 %** |

Horas con ROI positivo **en Top-10 y Top-15 a la vez** (exploratorio):

- **Selva Plus:** 10:00 (Top-10 50 %, +50 %), 14:00 (43,3 %, +30 %), 16:00 (38,3 %, +15 %),
  08:00 (36,7 %, +10 %).
- **Lotto Activo:** 14:00 (36,7 %, +10 %; Top-15 60 %, +20 %), 16:00 (36,7 %, +10 %),
  17:00 (38,3 %, +15 %), 15:00 (38,3 %, +15 %), 18:00 (38,3 %, +15 %).
- **La Granjita:** solo 09:00 (Top-10 40 %, +20 %; Top-15 53,3 %, +6,7 %), pero el global del
  período es negativo.

**Cautela estadística:** cada hora tiene solo 60 sorteos (±10–13 puntos de IC). El ROI global de
Lotto Activo [+0,56 %] tiene IC 95 % ≈ [−4,4 %, +16,5 %] y el de Selva Plus ≈ [−5,6 %, +15,2 %]:
los dos incluyen cero. Solo Selva Plus 10:00 con Top-10 tiene el límite inferior del IC (37,7 %)
por encima del break-even (33,3 %), y al comparar 72 horas/modelo puede ser azar. Son **pistas
para probar con stake pequeño**, no una confirmación.

### Entrenar

Desde la UI: elegir `ML: <modelo>` → **Predecir**. Si el modelo no existe, la app ofrece entrenarlo
en segundo plano y repite la predicción al terminar.

Por línea de comandos:

```bash
python train_all.py --listar
python train_all.py --modelos random_forest,extra_trees --loteria la_granjita
python train_all.py --modelos todos
```

Los modelos se guardan versionados en `modelos/<lotería>/` (ignorado por git) junto a sus metadatos
(features, clases, métricas y fecha).

### Evaluar de forma honesta

```bash
python ml_eval.py --loteria la_granjita
python ml_eval.py --loteria la_granjita --modelos random_forest,xgboost --splits 3
python ml_eval.py --loteria la_granjita --limite 4000   # rápido
```

`ml_eval.py` hace **walk-forward por fecha** (train siempre anterior al test) y compara contra:

- **Baseline (azar)**: Top-k = `k / n_clases` (Top-25 de 38 = 65,8 %).
- **Markov (1.er orden)** y **Frecuencia acumulada**, calculados de forma causal.

Además calcula **intervalos de confianza al 95 %** con un block bootstrap por día (no por fila:
los sorteos de un mismo día están correlacionados). Si dos modelos tienen el IC solapado, están
empatados. Cada corrida se registra en `resultados/experimentos.csv` con el commit y un hash del
conjunto de features, para poder comparar versiones.

Un modelo solo aporta si supera el azar con holgura y baja el logloss. En loterías, lo habitual es
que **no haya señal real**: diferencias de 1–2 puntos en Top-25 suelen ser ruido o deriva de
frecuencias.

### Fuga de datos: qué se corrigió

El pipeline anterior estaba roto y además tenía fuga:

- `ColumnTransformer` usaba `'onehot'`, que no es un transformer válido: ningún modelo llegaba a entrenar.
- Features como `Dif_Ciclica_N`, `Repite_Num`, `Mismo_Num_3`, `Racha_Num` o `Prob_Trans_Markov` se
  calculan con el resultado del propio sorteo, así que no se pueden conocer al predecir.
  El modelo ahora usa solo features causales (`SAFE_NUMERIC_FEATURES` / `SAFE_CATEGORICAL_FEATURES`
  en `loteria_ml.py`), con versiones `_Prev` (lag-1) de las derivadas.
- La métrica de entrenamiento era in-sample (`fit(X)` y `predict_proba(X)` sobre los mismos datos).
  Ahora se evalúa en un holdout temporal y el modelo final se reentrena con todo el histórico.

## Notas importantes

- Los porcentajes/“aciertos” son **retrospectivos** (backtest). No garantizan resultados futuros.
- Muestras pequeñas por hora/día producen métricas inestables; revisar conteos junto a los porcentajes.
- Algunos scripts en `scripts/` y pruebas/evaluaciones antiguas pueden estar desalineados con la API actual; el flujo principal es la UI y los módulos `loteria_base.py` / `loteria_ml.py`.

## Estado del proyecto

Proyecto de análisis/experimento local. La parte de ML quedó con: evaluación walk-forward, registry de
modelos, entrenamiento desde la UI y comparación explícita contra el azar. Ver `ROADMAP_ML.md`.

## Licencia / aviso

Solo fines educativos y de análisis. No garantiza ganancias. Respete términos de uso de cada fuente/lotería; el scraping automatizado puede estar restringido.
