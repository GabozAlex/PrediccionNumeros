# Qué datos usan los modelos ML

Documento de referencia sobre los datos de entrada, las features y el reparto temporal.
Todos los números están medidos sobre los Excel actuales del repositorio.

> **Actualizado 2026-12-03** tras la limpieza de la Etapa B (29 → **11 features**) y la puesta
> al día de los Excel con `actualizar_datos.py`.

## 1. Origen de los datos

Un archivo Excel por lotería en `data/`, con columnas `Fecha`, `Hora`, `Animal`, `Numero`.

| Lotería (slug) | Archivo | Filas | Clases | Rango | Sorteos/día |
|---|---|---:|---:|---|---:|
| `lotto_activo` | `data/LottoActivoINT.xlsx` | 12.162 | 38 | 2024-01-02 → 2026-12-03 | 12 |
| `la_granjita` | `data/LaGranjita.xlsx` | 12.454 | 38 | 2024-01-02 → 2026-12-03 | 12 |
| `selva_plus` | `data/SelvaPlus.xlsx` | 11.482 | 38 | 2024-01-02 → 2026-08-30 | 12 |
| `lotto_rd_int` | `data/LottoActivoRDInt.xlsx` | 19.868 | 38 | 2022-02-21 → 2026-12-03 | 12 |
| `lotto_activo_rd` | `data/LottoActivoRD.xlsx` | 12.790 | 38 | 2024-01-02 → 2026-12-03 | 12 |
| `lotto_activo_unificado` | `data/LottoActivoUnificado.xlsx` | 37.397 | 38 | 2022-02-21 → 2026-06-10 | 34 |
| `selva_plus_100` | `data/SelvaPlus100.xlsx` | 1.099 | 100* | 2026-09-07 → 2026-12-03 | 13 |

\* Selva Plus cambió de formato en 2026-09: 100 animales y 13 turnos (08:15–20:15). Esos datos
**no se mezclan** con el histórico de 38 animales porque el modelo y el pago no son comparables;
`actualizar_datos.py` los archiva aparte y `selva_plus` sigue apuntando a `data/SelvaPlus.xlsx`.

## 2. Transformación (`load_and_prepare_data`)

1. `Animal` → mayúsculas y sin espacios.
2. `Numero` → numérico; los inválidos se descartan.
3. `Timestamp` = `Fecha` + `Hora`; las filas sin fecha válida se descartan.
4. Se ordena por `Timestamp`.
5. `Animal` = alias (`ALIAS_ANIMALES`: `ZEBRA` → `CEBRA`) y luego mapeo fijo animal → entero:
   - `DELFIN = 0`, `BALLENA = 37`, el resto 1–36 según `ANIMALES_38`.
   - Animales sin mapeo se descartan (con el alias ya no se pierde ningún sorteo de La Granjita).
6. `agregar_caracteristicas_avanzadas()` calcula todas las columnas derivadas. El modelo
   **solo consume las 11 de `SAFE_*_FEATURES`**.

### Ejemplo medido: La Granjita

- Registros crudos: **12.454**
- Registros útiles para ML: **12.430** (se pierden los primeros 24 por `Lag_24_Num`)
- Clases presentes: **38 de 38**, incluida la **23 (CEBRA/ZEBRA)**.
- Nulos en la matriz de features: **0**.
- Matriz `X`: 12.418 × **11** · ~1,2 MB en memoria.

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

### Predicción del ranking para el próximo sorteo

El modelo de ranking (Etapa D) no reutiliza `construir_features_siguiente`: necesita las features
por candidato. `ml_ranking.py` expone:

- `predecir_siguiente(datos, modelo, hora=..., prev=..., top=5)`: añade un sorteo ficticio, construye
  el dataset largo y devuelve el Top-k de **ese** sorteo (fecha + hora + resultado anterior).
- `predecir_resto_dia(...)`: encadena los turnos que quedan; el primero es exacto y los siguientes
  son escenarios que asumen que salió el Top-1 del turno previo.

La fila ficticia solo actualiza el estado **después** de calcular sus propias features, así que no
se contamina (test `test_la_fila_ficticia_no_contamina_sus_propias_features`). `--prev ANIMAL`
sustituye el último resultado real por el indicado para responder “si a las 9 salió X…”.

```bash
python3 ml_ranking.py --siguiente --top 5
python3 ml_ranking.py --hora 10:00 --prev CEBRA --top 5
python3 ml_ranking.py --resto-dia --top 5
```

Cada turno tiene su propia lista: el Top-5 de las 10:00 no es el de las 11:00. En los 2.028 sorteos
de test, dos turnos consecutivos comparten de media 2 de 5 animales (41,5 %), y el primero y el
último del día comparten 12,7 %. No es una regla determinista “si sale X, sale Y”, sino un ranking
probabilístico condicionado a la hora y al sorteo anterior.

## 7. Dónde se guardan los modelos

```
modelos/<lotería>/<modelo>_<AAAAMMDD_HHMMSS>.pkl
modelos/<lotería>/<modelo>_<AAAAMMDD_HHMMSS>_meta.pkl
modelos/<lotería>/_ultimo_<modelo>.json
```

El `_meta.pkl` guarda `le_y` (mapa índice → animal), la lista de features, las métricas de holdout,
la fecha (`entrenado_hasta`) y el timestamp. `modelos/` está en `.gitignore`: son locales.

**Modelos actuales de La Granjita** (reentrenados el 2026-12-02 con las 11 features y 38 clases;
holdout 75/25):

| Modelo | Top-25 holdout |
|---|---:|
| Logistic Regression | 68,28 % |
| XGBoost | 68,05 % |
| HistGradientBoosting | 68,02 % |
| KNN | 67,15 % |
| LightGBM | 66,99 % |
| Random Forest | 66,96 % |
| Extra Trees | 66,54 % |

Azar con 38 clases: 65,79 %. Los siete cargan sin aviso de desactualización.

**Modelos desactualizados:** al cargar, `cargar_modelo_entrenado()` compara la lista de features
guardada con la actual. Si no coincide (por ejemplo, un `.pkl` de antes de la limpieza), lo
**ignora** y la UI ofrece reentrenar, en vez de fallar con un error de forma.

## 8. CatBoost (retirado)

Se evaluó en un venv aislado (PEP 668 impide instalarlo en el Python del sistema) y **no aportó**:
67,55 % de Top-25, indistinguible del azar. Se retiró del `MODEL_REGISTRY` el 2026-12-01 para no
mantener una dependencia y un entorno extra. El código sigue en el historial de git.

## 9. Etapa D: formato largo por candidato

`ml_ranking.py` cambia la formulación: en vez de una fila por sorteo, genera **una fila por
(sorteo, candidato)**. Con los datos actuales son **12.442 sorteos × 38 candidatos ≈ 469.000
filas** (tras un warmup de 100); para la corrida histórica hasta 2026-06-12, 10.414 × 38 ≈ 396.000.
El objetivo es binario: 1 solo para el número que salió.

Features por candidato (13, todas causales): `gap`, `freq_10/50/100`, `freq_total`, `freq_wd`,
`freq_hora`, `prob_trans_all`, `prob_trans_same_day`, `es_prev`, `dif_ciclica_prev`,
`rank_freq_10/50`.

**Resultado walk-forward (La Granjita, 3 folds, datos corregidos):**

| Modelo | Top-5 | Top-10 | Top-25 | IC 95 % Top-25 |
|---|---:|---:|---:|---|
| Azar | 13,16 % | 26,32 % | 65,79 % | — |
| Markov (1.er orden) | 14,01 % | 27,33 % | 70,04 % | [69,07–71,03] |
| **Ranking LightGBM (binary)** | 16,39 % | 31,68 % | **75,05 %** | **[74,20–75,86]** |
| Ranking LightGBM (lambdarank) | 15,60 % | 30,61 % | 73,52 % | [72,55–74,45] |

### Validación prospectiva (modelo congelado)

`ml_prospectivo.py` entrena solo con sorteos ≤ `--corte` y evalúa los posteriores. Con el corte en
2026-06-12 y **2.028 sorteos reales** nuevos (2026-06-13 → 2026-12-02):

| Modelo | Top-25 | Top-5 |
|---|---:|---:|
| Azar | 65,79 % | 13,16 % |
| Markov | 69,18 % | 14,45 % |
| **Ranking congelado** | **74,46 %** | 16,42 % |

El Top-25 se mantuvo entre **70,3 % y 80,0 %** por mes (diciembre, con 24 sorteos, 62,5 %).
**La señal persiste fuera de muestra.** Faltan los días 25–28 de junio: no están publicados.

### Economía: a 30× no se gana

Con pago bruto 30×, cubrir k animales exige acertar más de k/30. Sobre los 2.028 sorteos, con
1 unidad por animal:

| Cobertura | Aciertos | Neto | ROI | IC 95 % ROI |
|---|---:|---:|---:|---|
| Top-5 | 333 | −150 | **−1,5 %** | [−11,2 %, +9,2 %] |
| Top-10 | 637 | −1.170 | −5,8 % | [−11,5 %, +0,7 %] |
| Top-15 | 965 | −1.470 | −4,8 % | [−9,6 %, −0,1 %] |
| Top-20 | 1.255 | −2.910 | −7,2 % | [−10,4 %, −3,8 %] |
| Top-25 | 1.510 | −5.400 | **−10,7 %** | [−12,9 %, −8,3 %] |

Cubrir 25 es lo peor económicamente: se falla menos, pero se pierde más. Top-5/Top-10 quedan
cerca del break-even, sin evidencia de ganancia (el IC del ROI incluye cero). A 32× el Top-5 pasa
a +5,1 %; a 35× el Top-25 recién se vuelve positivo. **El multiplicador real es la variable
decisiva.**

### Por qué funciona: anti-repetición

El histórico evita repetir números recientes. Frente a un sorteo iid (ratio 1,0):

| Lotería | Repetición lag-1 (× iid) | Ranking vs Markov |
|---|---:|---|
| `la_granjita` | 0,32 | 75,05 % vs 70,04 % |
| `selva_plus` | 0,04 | 77,99 % vs 67,31 % |
| `lotto_activo_rd` | 0,70 | 67,00 % vs 67,11 % |

La ganancia es proporcional a la anti-repetición. En `lotto_activo_rd` (más parecido a iid) el
ranking no aporta. **Conclusión honesta:** la señal existe y persiste, pero puede ser una
propiedad de cómo se publican/recogen los resultados y no una ley de la lotería. El modelo es
causal (probado permutando el objetivo y barajando la secuencia).

### Bug corregido: ZEBRA vs CEBRA

El scraper publica `ZEBRA`; el diccionario interno usa `CEBRA` (número 23). `load_and_prepare_data`
dejaba `Num_Int = NaN` y borraba esas filas: 286 históricas y 52 del test. Por eso antes había 37
clases y el azar del Top-25 se calculaba como 67,57 %. Con el alias corregido
(`ALIAS_ANIMALES` en `utils.py`) son **38 clases** y el azar real es **65,79 %**. Todos los
números de La Granjita anteriores a esta corrección quedan superados.
