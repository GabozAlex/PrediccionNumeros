# Qué datos usan los modelos ML

Documento de referencia sobre los datos de entrada, las features y el reparto temporal.
Todos los números están medidos sobre los Excel actuales del repositorio.

> **Actualizado 2026-12-01** tras la limpieza de la Etapa B: el conjunto pasó de 29 a
> **11 features** porque el resto no aportaba (ver ablación en la sección 4).

## 1. Origen de los datos

Un archivo Excel por lotería en `data/`, con columnas `Fecha`, `Hora`, `Animal`, `Numero`.

| Lotería (slug) | Archivo | Filas | Clases | Rango | Sorteos/día |
|---|---|---:|---:|---|---:|
| `lotto_activo` | `data/LottoActivoINT.xlsx` | 12.094 | 38 | 2024-01-02 → 2026-11-29 | 12 |
| `la_granjita` | `data/LaGranjita.xlsx` | 10.128 | 37 | 2024-01-02 → 2026-06-12 | 12 |
| `selva_plus` | `data/SelvaPlus.xlsx` | 11.482 | 38 | 2024-01-02 → 2026-08-30 | 12 |
| `lotto_rd_int` | `data/LottoActivoRDInt.xlsx` | 17.804 | 38 | 2022-02-21 → 2026-06-10 | 12 |
| `lotto_activo_rd` | `data/LottoActivoRD.xlsx` | 10.678 | 38 | 2024-01-02 → 2026-06-10 | 12 |
| `lotto_activo_unificado` | `data/LottoActivoUnificado.xlsx` | 37.397 | 38 | 2022-02-21 → 2026-06-10 | 34 |

Las filas son **sorteos**, no días. La Granjita tiene 12 sorteos diarios.

## 2. Transformación (`load_and_prepare_data`)

1. `Animal` → mayúsculas y sin espacios.
2. `Numero` → numérico; los inválidos se descartan.
3. `Timestamp` = `Fecha` + `Hora`; las filas sin fecha válida se descartan.
4. Se ordena por `Timestamp`.
5. `Num_Int` = mapeo fijo animal → entero:
   - `DELFIN = 0`, `BALLENA = 37`, el resto 1–36 según `ANIMALES_38`.
   - Animales sin mapeo se descartan (en La Granjita aparece `ZEBRA`).
6. `agregar_caracteristicas_avanzadas()` calcula todas las columnas derivadas. El modelo
   **solo consume las 11 de `SAFE_*_FEATURES`**.

### Ejemplo medido: La Granjita

- Registros crudos: **10.128**
- Registros útiles para ML: **10.104** (se pierden los primeros 24 por `Lag_24_Num`)
- Clases presentes: **37 de 38**. Falta el número **23**.
- Nulos en la matriz de features: **0**.
- Matriz `X`: 10.104 × **11** · ~1 MB en memoria.

## 3. Variable objetivo (`y`)

`Num_Int`: entero de 0 a 37 → 38 animales posibles.

- En La Granjita se observan 37 clases (falta el 23).
- La distribución es prácticamente uniforme: la clase más frecuente es `2` con 301 casos y
  la menos frecuente `37` con 247; media 273,7. Eso es coherente con un sorteo justo y explica
  por qué el "azar" es un baseline fuerte.

El modelo es **clasificación multiclase** (37 salidas), no regresión.

## 4. Features (11 en total)

Todas son **causales**: dependen solo de sorteos anteriores. Si una feature usara el resultado
del sorteo que se quiere predecir, sería fuga de datos.

### Numéricas (8)

| Columna | Qué es |
|---|---|
| `Num_Int_Prev` | número del sorteo anterior |
| `Lag_2_Num`, `Lag_12_Num`, `Lag_24_Num` | número de hace 2 sorteos, de ayer a la misma hora y de anteayer |
| `Dif_Num_2` | `Num_Int_Prev − Lag_2_Num` |
| `Media_5_N`, `Std_5_N` | media y desviación de los últimos 5 números |
| `Dif_Ciclica_N_Prev` | diferencia cíclica del sorteo **anterior** |

### Categóricas (3, one-hot)

| Columna | Valores |
|---|---|
| `Color_Previo` | 0 verde, 1 rojo, 2 negro (ruleta americana) |
| `Paridad_Previo` | 0 especial, 1 par, 2 impar |
| `Grupo_Ruleta_Previo` | 0: 0–9, 1: 10–19, 2: 20–29, 3: 30+ |

`OneHotEncoder(handle_unknown='ignore')` convierte las 3 categóricas en ~8 columnas, así que el
modelo recibe unas ~16 entradas reales.

### Por qué solo 11: la ablación

Todo se midió en walk-forward (3 folds, La Granjita) con `ml_eval.py --excluir`.

| Conjunto | Features | RF Top-25 | ET Top-25 |
|---|---:|---:|---:|
| Original | 29 | 69,62 % | 70,11 % |
| Con las nuevas (lags, ventanas, diversidad, rachas, stats) | 48 | 68,33 % | 68,19 % |
| **Limpio (actual)** | **11** | **69,92 %** | **70,11 %** |
| Sin categóricas | 8 | 69,41 % | 68,99 % |
| Sin `Dif_Ciclica_N_Prev` | 10 | 70,42 % | 70,09 % |
| Sin `Media_5_N`/`Std_5_N` | 9 | 69,45 % | 69,32 % |
| Sin lags 12/24 | 9 | 69,93 % | 69,01 % |
| Limpio + calendario | 21 | 68,75 % | 68,58 % |

Conclusión: **más features no ayudó**. El conjunto de 11 es el que mejor rinde con menos ruido.
Ninguna diferencia supera el umbral de 1,8 puntos (2 errores estándar).

### Columnas retiradas y motivo

| Columna(s) | Motivo |
|---|---|
| `Hora_Num`, `Dia_Semana`, `Mes`, `Es_Fin_Semana`, `Hora_Sin/Cos`, `Dia_Sin/Cos`, `Mes_Sin/Cos` | Quitarlas **sube** el Top-25 (ET 68,58 → 70,11) y volver a ponerlas lo baja (67,97). En un sorteo justo la hora o el mes no pueden influir: era ruido. |
| `Mismo_Num_3_Prev` | 0 en el 100 % de las filas |
| `Racha_Num_Prev` | 1 en el 99,1 % de las filas |
| `Repite_Num_Prev`, `Repite_Animal_Prev`, `Mismo_Animal_3_Sorteos_Prev` | < 1 % de casos |
| `Media_Movil_5`, `Std_Movil_5` | Correlación 0,86 con `Media_5_N`/`Std_5_N`; `Numero` == `Num_Int` en el 97,6 % |
| `Posicion_Previo` | Duplica `Num_Int_Prev` |
| Lags 3/6/36/84, ventanas 10/20/50, `N_Distintos_*`, `Entropia_20`, `Racha_*`, `Gap_Num_Prev`, `Freq_10_Prev`, `Prob_Trans_Prev` | Ningún grupo superó la base limpia en la ablación |

### Excluidas por fuga de datos

Estas columnas existen en el DataFrame pero **no se usan**, porque su valor depende del
resultado del propio sorteo:

`Dif_Ciclica_N`, `Diferencia_Ciclica`, `Repite_Num`, `Mismo_Num_3`, `Racha_Num`,
`Repite_Animal`, `Mismo_Animal_3_Sorteos`, `Prob_Trans_Markov`, `Prob_Hist_Hora`,
`Prob_Hist_Dia`, `Prob_Num_Hora`, `Prob_Cooc`, `Frecuencia_10`, `Frecuencia_Animal_10`,
`Sorteos_Desde_Aparicion`, `Gap_Num`, `Lift_Dia`, `Freq_Dia_Num`, `Color_Numero`,
`Paridad_Numero`, `Grupo_Ruleta`.

Todas se usan, cuando aplica, en versión `_Prev` (lag-1).

## 5. Reparto temporal (sin shuffle)

- Se ordena por `Timestamp` y se corta **por posición**: 75 % train / 25 % test.
- El test siempre es **posterior** al train.
- Las métricas que se muestran salen del test.
- Después se **reentrena con el 100 %** del histórico: ese es el modelo que predice.
- `ml_eval.py` va más allá: 3 folds expansivos por fecha, con test no solapado, e **intervalos
  de confianza al 95 %** por block bootstrap de días (no de filas).

## 6. Cómo se construye la fila del próximo sorteo

`construir_features_siguiente()` añade una fila ficticia al final (resultado desconocido),
recalcula todas las features y toma la última fila. Como todas son causales, esa fila es
exactamente el vector a predecir.

- Timestamp estimado: la siguiente franja del último día; si ya era la última, la primera del
  día siguiente.
- El modelo devuelve una probabilidad por animal; la UI muestra el Top-k y el Score en %.

## 7. Dónde se guardan los modelos

```
modelos/<lotería>/<modelo>_<AAAAMMDD_HHMMSS>.pkl
modelos/<lotería>/<modelo>_<AAAAMMDD_HHMMSS>_meta.pkl
modelos/<lotería>/_ultimo_<modelo>.json
```

El `_meta.pkl` guarda `le_y` (mapa índice → animal), la lista de features, las métricas de holdout,
la fecha (`entrenado_hasta`) y el timestamp. `modelos/` está en `.gitignore`: son locales.

**Modelos actuales de La Granjita** (reentrenados el 2026-12-01 con las 11 features; holdout 75/25):

| Modelo | Top-25 holdout |
|---|---:|
| Random Forest | 70,27 % |
| HistGradientBoosting | 70,11 % |
| Logistic Regression | 70,03 % |
| Extra Trees | 69,99 % |
| XGBoost | 68,96 % |
| LightGBM | 68,41 % |
| KNN | 66,75 % (por debajo del azar, 67,57 %) |

Los siete cargan sin aviso de desactualización. El KNN no aporta y se mantiene solo por completitud
del registry.

**Modelos desactualizados:** al cargar, `cargar_modelo_entrenado()` compara la lista de features
guardada con la actual. Si no coincide (por ejemplo, un `.pkl` de antes de la limpieza), lo
**ignora** y la UI ofrece reentrenar, en vez de fallar con un error de forma.

## 8. CatBoost (retirado)

Se evaluó en un venv aislado (PEP 668 impide instalarlo en el Python del sistema) y **no aportó**:
67,55 % de Top-25, indistinguible del azar. Se retiró del `MODEL_REGISTRY` el 2026-12-01 para no
mantener una dependencia y un entorno extra. El código sigue en el historial de git.

## 9. Etapa D: formato largo por candidato

`ml_ranking.py` cambia la formulación: en vez de una fila por sorteo, genera **una fila por
(sorteo, candidato)**. La Granjita pasa a ~371.000 filas (10.104 sorteos × 37 candidatos, tras un
warmup de 100). El objetivo es binario: 1 solo para el número que salió.

Features por candidato (13, todas causales): `gap`, `freq_10/50/100`, `freq_total`, `freq_wd`,
`freq_hora`, `prob_trans_all`, `prob_trans_same_day`, `es_prev`, `dif_ciclica_prev`,
`rank_freq_10/50`.

**Resultado (La Granjita, 3 folds):**

| Modelo | Top-25 | IC 95 % |
|---|---:|---|
| Azar | 67,57 % | — |
| Markov (1.er orden) | 71,67 % | [70,66–72,66] |
| **Ranking LightGBM (binary)** | **75,86 %** | **[74,94–76,81]** |
| Ranking LightGBM (lambdarank) | 75,54 % | [74,59–76,48] |

### Por qué funciona: anti-repetición

El histórico evita repetir números recientes. Frente a un sorteo iid (ratio 1,0):

| Lotería | Repetición lag-1 (× iid) | Ranking vs Markov |
|---|---:|---|
| `la_granjita` | 0,32 | 75,86 % vs 71,67 % |
| `selva_plus` | 0,04 | 77,99 % vs 67,31 % |
| `lotto_activo_rd` | 0,70 | 67,00 % vs 67,11 % |

La ganancia es proporcional a la anti-repetición. En `lotto_activo_rd` (más parecido a iid) el
ranking no aporta. **Conclusión honesta:** la señal existe en el histórico, pero puede ser una
propiedad de cómo se publican/recogen los resultados y no una ley de la lotería. El modelo es
causal (probado permutando el objetivo y barajando la secuencia), pero hay que vigilar si el
patrón se mantiene con datos nuevos.
