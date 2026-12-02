# Qué datos usan los modelos ML

Documento de referencia sobre los datos de entrada, las features y el reparto temporal.
Todos los números están medidos sobre los Excel actuales del repositorio.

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
6. `agregar_caracteristicas_avanzadas()` calcula todas las features.

### Ejemplo medido: La Granjita

- Registros crudos: **10.128**
- Registros útiles para ML: **10.104** (se pierden los primeros 24 por `Lag_24_Num`)
- Clases presentes: **37 de 38**. Falta el número **23**.
- Nulos en la matriz de features: **0**.
- Matriz `X`: 10.104 × 29 · **2,2 MB** en memoria.

## 3. Variable objetivo (`y`)

`Num_Int`: entero de 0 a 37 → 38 animales posibles.

- En La Granjita se observan 37 clases (falta el 23).
- La distribución es prácticamente uniforme: la clase más frecuente es `2` con 301 casos y
  la menos frecuente `37` con 247; media 273,7. Eso es coherente con un sorteo justo y explica
  por qué el "azar" es un baseline fuerte.

El modelo es **clasificación multiclase** (37 salidas), no regresión.

## 4. Features (29 en total)

Todas son **causales**: dependen solo de sorteos anteriores. Si una feature usara el resultado
del sorteo que se quiere predecir, sería fuga de datos.

### Numéricas (22)

| Columna | Qué es |
|---|---|
| `Num_Int_Prev` | número del sorteo anterior |
| `Lag_2_Num`, `Lag_12_Num`, `Lag_24_Num` | número de hace 2, 12 y 24 sorteos |
| `Dif_Num_2` | `Num_Int_Prev − Lag_2_Num` |
| `Media_5_N`, `Std_5_N` | media y desviación de los últimos 5 números |
| `Media_Movil_5`, `Std_Movil_5` | media y desviación de los últimos 5 `Numero` |
| `Posicion_Previo` | `Numero` del sorteo anterior |
| `Hora_Num` | hora del sorteo (0–23) |
| `Dia_Semana` | 0 = lunes … 6 = domingo |
| `Mes` | mes (1–12) |
| `Es_Fin_Semana` | 0/1 |
| `Hora_Sin`, `Hora_Cos` | codificación cíclica de la hora |
| `Dia_Sin`, `Dia_Cos` | codificación cíclica del día |
| `Mes_Sin`, `Mes_Cos` | codificación cíclica del mes |
| `Dif_Ciclica_N_Prev` | diferencia cíclica del sorteo **anterior** |
| `Racha_Num_Prev` | racha de repeticiones del sorteo **anterior** |

### Categóricas (7, one-hot)

| Columna | Valores |
|---|---|
| `Color_Previo` | 0 verde, 1 rojo, 2 negro (ruleta americana) |
| `Paridad_Previo` | 0 especial, 1 par, 2 impar |
| `Grupo_Ruleta_Previo` | 0: 0–9, 1: 10–19, 2: 20–29, 3: 30+ |
| `Repite_Animal_Prev` | 0/1 — el sorteo anterior repitió animal |
| `Mismo_Animal_3_Sorteos_Prev` | 0/1 — tres animales iguales seguidos |
| `Repite_Num_Prev` | 0/1 — el sorteo anterior repitió número |
| `Mismo_Num_3_Prev` | 0/1 — tres números iguales seguidos |

`OneHotEncoder(handle_unknown='ignore')` convierte las 7 categóricas en ~18 columnas, así que el
modelo recibe unas ~40 entradas reales.

### Excluidas por fuga de datos

Estas columnas existen en el DataFrame pero **no se usan**, porque su valor depende del resultado
del propio sorteo:

`Dif_Ciclica_N`, `Diferencia_Ciclica`, `Repite_Num`, `Mismo_Num_3`, `Racha_Num`,
`Repite_Animal`, `Mismo_Animal_3_Sorteos`, `Prob_Trans_Markov`, `Prob_Hist_Hora`,
`Prob_Hist_Dia`, `Prob_Num_Hora`, `Prob_Cooc`, `Frecuencia_10`, `Frecuencia_Animal_10`,
`Sorteos_Desde_Aparicion`, `Gap_Num`, `Lift_Dia`, `Freq_Dia_Num`, `Color_Numero`,
`Paridad_Numero`, `Grupo_Ruleta`.

## 5. Reparto temporal (sin shuffle)

- Se ordena por `Timestamp` y se corta **por posición**: 75 % train / 25 % test.
- El test siempre es **posterior** al train.
- Las métricas que se muestran salen del test.
- Después se **reentrena con el 100 %** del histórico: ese es el modelo que predice.
- `ml_eval.py` va más allá: 3 folds expansivos por fecha, con test no solapado.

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

El `_meta.pkl` guarda `le_y` (mapa índice → animal), la lista de features, las métricas de holdout
y la fecha. `modelos/` está en `.gitignore`: son locales.

## 8. CatBoost

Se instaló en un venv aislado para no romper el Python del sistema (PEP 668):

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install catboost
.venv/bin/python run.py     # así CatBoost aparece en la UI
```

Con `python3 run.py` (sin venv) CatBoost simplemente se omite y el resto funciona igual.
