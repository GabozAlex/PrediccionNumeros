# Ruta de mejoras ML — problemas actuales y orden de solución

> Complementa a [`ROADMAP_ML.md`](ROADMAP_ML.md) (fases 0–4, ya cerradas) y a
> [`DATOS_ML.md`](DATOS_ML.md) (qué datos y features se usan).
> Este documento es la **hoja de ruta viva**: lo que falta, en qué orden y con qué criterio
> se decide si algo se queda o se revierte.
>
> **Estado:** etapas **A–E ejecutadas** (2026-12-01/02). D encontró una señal real en el
> histórico, explicada por anti-repetición (D.4) y **validada prospectivamente** con 2.028
> sorteos nuevos (D.5). Se corrigió un bug que borraba la clase 23 (D.6).
> **Base medida:** `main` @ `2ffffd1` · **50/50 tests OK**

---

## 0. Regla de decisión (se aplica a todo lo que sigue)

Sin esta regla, cada cambio se vuelve opinión. Con **38 clases** y ~2.700 sorteos de test por fold,
el error estándar del Top-25 es **≈ 0,9 puntos**; por tanto:

| Resultado en walk-forward | Veredicto |
|---|---|
| Mejora **≥ +1,8 pts** de Top-25 sobre el mejor de referencia | Se queda |
| Mejora **< 1,8 pts** | Ruido → se documenta y se revierte |
| Empeora el logloss sin mejorar Top-k | Se revierte |
| Mejora solo en un fold | Se revierte (inestable) |

**Referencia corregida (2026-12-02):** `Markov (1.er orden)` → **70,04 %** Top-25,
IC 95 % [69,07–71,03] en el pipeline de ranking (69,04 % [67,96–70,08] en `ml_eval`).
**Mejor actual:** `Ranking LightGBM (binary)` → **75,05 %** [74,20–75,86] en walk-forward
corregido, y **74,46 %** en la validación prospectiva con 2.028 sorteos reales.
Ver D.5: la señal persiste, pero **a 30× ningún Top-k es rentable**.
**Azar:** 65,79 %.

> Antes de la limpieza se citaba `ET + Markov (α=0,5)` = 71,02 %. Con el conjunto de 11
> features ese valor baja a 69,73 %: el 71,02 % no era reproducible y estaba dentro del ruido.

Todo experimento se anota en `resultados/experimentos.csv` (ver P3.3) con fecha, modelo,
conjunto de features y métricas. Un cambio sin fila en ese CSV no existe.

---

## 1. Inventario de problemas

Evidencia medida sobre La Granjita (12.418 filas útiles, 38 clases), no impresiones.

### P0 — Riesgo de proceso

| ID | Problema | Evidencia | Impacto |
|---|---|---|---|
| P0.1 | Todo el trabajo ML está **sin commitear** | 9 archivos modificados + 4 nuevos; rama `main` = `origin/main` en `2b4403e` | Alto: un `git checkout` accidental borra el trabajo |
| P0.2 | Documentación **dispersa y sin índice** | `DATOS_ML.md`, `ROADMAP_ML.md`, `README.md`, `UI-Refactor-UI.md`, `PLAN_CORRECCION_TECNICA.txt` sueltos en la raíz | Medio: no se sabe qué está vigente |
| P0.3 | Sin registro en el vault de Obsidian | El vault `Notas/` solo tiene `Sistema-Policia` y `faucetbot` | Medio: el estado real vive solo en el chat |

### P1 — Calidad del conjunto de features (barato, alto retorno)

| ID | Problema | Evidencia medida | Impacto |
|---|---|---|---|
| P1.1 | **5 features muertas** | `Mismo_Num_3_Prev` = 0 en el 100 % de las filas; `Racha_Num_Prev` = 1 en el 99,1 % (std 0,09); `Repite_Num_Prev` = 0,87 %; `Repite_Animal_Prev` y `Mismo_Animal_3_Sorteos_Prev` ≈ 0 | Bajo pero gratis de quitar |
| P1.2 | **Redundancia fuerte** | `Media_5_N` ↔ `Media_Movil_5` corr **0,86**; `Numero` == `Num_Int` en el **97,6 %**; `Posicion_Previo` ≈ `Num_Int_Prev`. Esas 4 columnas concentran **~26 %** de la importancia | Medio: diluyen el bosque |
| P1.3 | **Calendario sin validar** | `Mes`+`Hora_Num`+`Hora_Sin`+`Hora_Cos`+`Dia_*`+`Mes_*` ≈ **25 %** de la importancia. En un sorteo justo el calendario no puede importar | Medio: puede ser sobreajuste a ruido |
| P1.4 | **Memoria temporal pobre** | Solo lags 2, 12, 24 y ventanas de 5. Falta la escala semanal (84 = mismo día/hora) y ventanas 3/10/20/50 | Medio: es la señal que el modelo sí usa |

### P2 — Límite estructural del modelo

| ID | Problema | Evidencia | Impacto |
|---|---|---|---|
| P2.1 | **No hay features por candidato** | El modelo recibe una fila por sorteo; no puede saber "el 23 lleva 87 sorteos sin salir" ni "después del 12 sale el 7 el 4,1 % de las veces". Por eso `Gap_Num`, `Prob_Trans_Markov`, `Frecuencia_10`, `Lift_Dia`, `Prob_Num_Hora`, `Prob_Cooc` están excluidas: en su forma actual dependen del resultado | **Alto**: es la razón de fondo por la que el ML no supera a Markov |
| P2.2 | Markov hace a mano lo que el ML no puede | El ensemble sube todo a ~71 % = empuja hacia Markov | Alto |

### P3 — Rigor estadístico

| ID | Problema | Evidencia | Impacto |
|---|---|---|---|
| P3.1 | **Sin intervalos de confianza** | Se comparan 71,02 % vs 70,66 % como si la diferencia fuera real; con SE ≈ 0,9 pts es indistinguible | Alto: decisiones sobre ruido |
| P3.2 | **Test de ruido no automatizado** | Se comprobó una vez a mano que barajar datos devuelve ≈ azar, pero no hay test que lo garantice | Medio: una regresión futura pasaría desapercibida |
| P3.3 | **Sin registro de experimentos** | Cada corrida de `ml_eval.py` se pierde en la consola | Medio: no se puede comparar entre versiones |
| P3.4 | CatBoost no aporta y arrastra un venv | 67,55 % Top-25 (≈ azar); requería un venv aparte por PEP 668 | Resuelto: retirado el 2026-12-01 |

### P4 — Producto / UI

| ID | Problema | Evidencia | Impacto |
|---|---|---|---|
| P4.1 | El **Score** se puede leer como probabilidad real | Muestra 3–5 % por animal; el usuario puede creer que hay señal | Alto (honestidad) |
| P4.2 | Sin comparación lado a lado | Solo se ve un método a la vez | Bajo |
| P4.3 | Sin reentrenamiento con datos nuevos | Los modelos se entrenan a mano con `train_all.py` | Bajo |

### P5 — Ingeniería

| ID | Problema | Evidencia | Impacto |
|---|---|---|---|
| P5.1 | CI sin verificar tras el refactor | `.github/workflows/pytest.yml` instala `requirements.txt` (incluye xgboost/lightgbm) y corre `pytest` | Bajo |
| P5.2 | Sin `CHANGELOG.md` | El historial vive en `git log` | Bajo |

---

## 2. Orden de ataque

```
A. P0  Cerrar el trabajo (commit + push + índice de docs)
B. P1  Limpiar y ampliar features → medir → revertir si no pasa la regla
C. P3  Infra de medición (IC + test de ruido + registro) ← antes de P2
D. P2  Formato largo por candidato (la única apuesta con recorrido)
E. P4/P5  Producto e ingeniería
```

**Por qué P3 antes de P2:** sin intervalos de confianza no se puede juzgar el resultado de P2.
Construir el evaluador primero evita repetir el error del "Markov 77 %".

---

## Etapa A — Cerrar el trabajo (P0) ✅

- [x] **A.1** Commit por bloques lógicos (6 commits, no uno gigante):
  - `fix(ml): pipeline ColumnTransformer válido + features causales sin fuga`
  - `feat(ml): evaluación walk-forward, registry y persistencia versionada`
  - `feat(ui): métodos ML, columna Score y entrenamiento on-demand`
  - `docs(ml): DATOS_ML, ROADMAP_ML y RUTA_MEJORAS_ML`
  - `test(ml): 13 pruebas del pipeline ML`
  - `chore: ignorar .venv y catboost_info; CatBoost opcional` *(luego retirado en Etapa E)*
- [x] **A.2** `git push origin main` → `2b4403e..e6986b0`.
- [x] **A.3** Índice de documentación en `README.md` (sección "Documentación").

**Criterio de cierre:** `git status` limpio, `origin/main` al día, 33/33 tests en verde.

---

## Etapa B — Limpiar y ampliar features (P1) ✅

### B.1 Quitar lo muerto (P1.1) ✅

Retiradas de `SAFE_*_FEATURES` (las columnas siguen en el DataFrame; solo dejan de entrar al
modelo): `Mismo_Num_3_Prev`, `Racha_Num_Prev`, `Repite_Num_Prev`, `Repite_Animal_Prev`,
`Mismo_Animal_3_Sorteos_Prev`.

### B.2 Quitar la redundancia (P1.2) ✅

- [x] Eliminadas `Media_Movil_5` / `Std_Movil_5` (corr 0,86 con `Media_5_N`/`Std_5_N`).
- [x] Eliminada `Posicion_Previo` (duplica `Num_Int_Prev`).

### B.3 Añadir memoria temporal (P1.4) → **revertido**

Se implementaron y midieron 27 features nuevas (lags 3/6/36/84, ventanas 10/20/50, diversidad,
rachas, calendario estable y stats lag-1). **Ningún grupo superó la base limpia**, así que se
revirtieron para no dejar código muerto.

### B.4 Validar el calendario (P1.3) → **confirmado como ruido**

Ablación medida (Top-25, 3 folds):

| Conjunto | RF | ET |
|---|---:|---:|
| 11 features, sin calendario | 69,92 % | **70,11 %** |
| 21 features, con calendario | 68,75 % | 68,58 % |
| 11 features + volver a poner calendario | 67,97 % | 68,91 % |

Quitarlo sube y ponerlo baja, en ambos modelos. En un sorteo justo la hora o el mes no pueden
influir: **fuera**.

### Ablación completa (por qué 11 y no más)

| Conjunto | Features | RF | ET |
|---|---:|---:|---:|
| Original | 29 | 69,62 % | 70,11 % |
| Con las 27 nuevas | 48 | 68,33 % | 68,19 % |
| **Limpio (actual)** | **11** | **69,92 %** | **70,11 %** |
| Sin categóricas | 8 | 69,41 % | 68,99 % |
| Sin `Dif_Ciclica_N_Prev` | 10 | 70,42 % | 70,09 % |
| Sin `Media_5_N`/`Std_5_N` | 9 | 69,45 % | 69,32 % |
| Sin lags 12/24 | 9 | 69,93 % | 69,01 % |

**Cierre de B:** no se superó el umbral de +1,8 pts, pero el conjunto quedó limpio: 29 → 11
features, mismo rendimiento y menos ruido. Documentado en `DATOS_ML.md`.

---

## Etapa C — Infra de medición (P3) ✅

### C.1 Intervalos de confianza (P3.1) ✅

- [x] `ml_eval.py --bootstrap 2000`: **block bootstrap por fecha** (no por fila, para respetar
      la dependencia temporal) del Top-25 y del logloss.
- [x] Salida: métrica ± IC 95 % por modelo.
- [x] Regla: si los IC de dos modelos se solapan, se declaran **empatados**.

### C.2 Test de ruido automatizado (P3.2) ✅

- [x] `tests/test_ml_ruido.py`: sorteos uniformes y datos barajados deben quedar a ≤ 2 SE del
      azar; además valida el bootstrap y el descarte de modelos con features viejas.
- [x] Corre en CI con el resto de la suite (38 tests).

### C.3 Registro de experimentos (P3.3) ✅

- [x] `ml_eval.py` escribe/actualiza `resultados/experimentos.csv`:
      `fecha, commit, loteria, splits, n_features, features_hash, modelo, top5, top10, top25,
      logloss, ic25_lo, ic25_hi, notas`.
- [x] `features_hash` = hash de la lista de features, para detectar cambios de conjunto.
- [x] `resultados/experimentos.csv` se versiona (es pequeño); `--no-registro` permite no escribir.

**Resultado de C (La Granjita, 3 folds, 11 features):**

| Modelo | Top-25 | IC 95 % |
|---|---:|---|
| Azar | 67,57 % | — |
| Markov (1.er orden) | **70,66 %** | [69,61–71,66] |
| Frecuencia acumulada | 67,83 % | [66,87–68,76] |
| Random Forest | 69,92 % | [68,90–71,00] |
| RF + Markov α=0,5 | 70,37 % | [69,30–71,43] |
| Extra Trees | 70,11 % | [69,82–71,81] |
| ET + Markov α=0,5 | 69,73 % | [68,68–70,74] |

**Todos los IC se solapan con el de Markov.** Ningún modelo lo supera de forma significativa.

---

## Etapa D — Formato largo por candidato (P2) — la apuesta ✅

### D.1 Concepto

Cambiar de **una fila por sorteo** a **una fila por (sorteo, candidato)**:

```
12.442 sorteos × 38 clases ≈ 469.000 filas (tras warmup)
y = 1 si el candidato fue el número sorteado, 0 si no
```

Para la corrida histórica hasta 2026-06-12 son 10.414 sorteos × 38 ≈ 396.000 filas.

Así cada estadística "por número" cabe como columna legítima:

| Feature por candidato | Cómo se calcula (causal) |
|---|---|
| `gap` | sorteos desde la última aparición del candidato, antes de este sorteo |
| `freq_10/50/100` | veces que salió en las últimas 10/50/100 |
| `freq_total`, `freq_wd`, `freq_hora` | frecuencia acumulada, por día de la semana y por hora |
| `prob_trans_all` | P(cand \| número anterior) con conteos previos |
| `prob_trans_same_day` | la misma, restringida a transiciones del mismo día |
| `es_prev` | 1 si el candidato es el número anterior |
| `dif_ciclica_prev` | diferencia cíclica entre el candidato y el anterior |
| `rank_freq_10/50` | puesto del candidato en la frecuencia reciente |

### D.2 Implementación

- [x] `ml_ranking.py`: constructor del dataset largo (1,5 s) y evaluación walk-forward.
- [x] LightGBM binario (`objective='binary'`) y variante `lambdarank`.
- [x] Puntuar candidatos → Top-k, con IC 95 % por block bootstrap de días.
- [x] Mismos folds por fecha que `ml_eval.py`; registro en `resultados/experimentos.csv`.

### D.3 Resultado (La Granjita, 3 folds, datos corregidos)

| Modelo | Top-5 | Top-10 | Top-25 | IC 95 % Top-25 | LogLoss |
|---|---:|---:|---:|---|---:|
| Azar | 13,16 % | 26,32 % | 65,79 % | — | — |
| Markov (1.er orden) | 14,01 % | 27,33 % | 70,04 % | [69,07–71,03] | — |
| Frecuencia acumulada | 13,00 % | 25,27 % | 66,46 % | [65,62–67,33] | — |
| **Ranking LightGBM (binary)** | 16,39 % | 31,68 % | **75,05 %** | **[74,20–75,86]** | 3,6273 |
| Ranking LightGBM (lambdarank) | 14,95 % | 30,72 % | 73,57 % | [72,66–74,45] | 3,6163 |

**Cumple el criterio de cierre:** 75,05 % > 72,8 % y el IC no se solapa con Markov
(74,20 > 71,03). La mejora es de **+5,01 pts** sobre Markov y **+9,26 pts** sobre el azar.
Los números anteriores (75,86 % / 71,67 % / 67,57 %) excluían la clase 23; ver D.6.

### D.4 El hallazgo incómodo: anti-repetición

El modelo no "adivina" la lotería: explota una regularidad del histórico. Un número **repite al
sorteo siguiente mucho menos de lo que dicta el azar**:

| Lotería | Repetición lag-1 (× iid) | Ranking Top-25 | Markov | Azar |
|---|---:|---:|---:|---:|
| `la_granjita` | 0,32 | **75,05 %** | 70,04 % | 65,79 % |
| `selva_plus` | 0,04 | **77,99 %** | 67,31 % | 65,79 % |
| `lotto_activo_rd` | 0,70 | 67,00 % | 67,11 % | 65,79 % |

La ganancia es proporcional a la fuerza de la anti-repetición. En `lotto_activo_rd`, donde el
histórico se parece más a un sorteo iid, **el ranking no aporta nada**. Esto sugiere que el patrón
puede ser una propiedad de cómo se publican/recogen los resultados, no una ley de la lotería.

**Pruebas de honestidad ejecutadas:**
- Permutar el objetivo dentro de cada sorteo → 67,2 % (azar). No hay fuga de la etiqueta.
- Barajar la secuencia completa y reconstruir features → 68,9 % (dentro del ruido).
- Test unitario: cambiar un sorteo futuro no altera las features de uno anterior.

### D.5 Validación prospectiva (modelo congelado)

Para no esperar meses, se usó el hueco real entre el corte de entrenamiento y hoy:

- **2.028 sorteos** reales, 2026-06-13 → 2026-12-02 (12/día; los días 25–28 de junio no están
  publicados en la fuente).
- El modelo se entrenó **solo con sorteos ≤ 2026-06-12** y no se reentrenó.
- Script reproducible: `ml_prospectivo.py --loteria la_granjita --corte 2026-06-12 --pago 30`.

| Modelo | Top-25 | IC 95 % | Top-5 |
|---|---:|---|---:|
| Azar | 65,79 % | — | 13,16 % |
| Markov (1.er orden) | 69,18 % | — | 14,45 % |
| **Ranking congelado** | **74,46 %** | **[≈72,6–76,4]** | 16,42 % |

Por mes, el Top-25 se mantuvo entre **70,3 % y 80,0 %** (diciembre solo tiene 24 sorteos:
62,5 %). **La señal persiste fuera de muestra**, no era una casualidad del walk-forward.

### La parte económica: a 30× no se gana

Acertar el Top-25 no es lo mismo que ganar dinero. Con pago bruto **30×**, cubrir k animales
exige acertar más de **k/30** para no perder. Resultado de los 2.028 sorteos, 1 unidad por animal:

| Cobertura | Aciertos | Neto | ROI | IC 95 % ROI | Peor racha | Drawdown |
|---|---:|---:|---:|---|---:|---:|
| Top-5 | 333 | −150 | **−1,5 %** | [−11,2 %, +9,2 %] | 30 | 835 |
| Top-10 | 637 | −1.170 | −5,8 % | [−11,5 %, +0,7 %] | 19 | 1.390 |
| Top-15 | 965 | −1.470 | −4,8 % | [−9,6 %, −0,1 %] | 10 | 1.695 |
| Top-20 | 1.255 | −2.910 | −7,2 % | [−10,4 %, −3,8 %] | 10 | 3.030 |
| Top-25 | 1.510 | −5.400 | **−10,7 %** | [−12,9 %, −8,3 %] | 5 | 5.430 |

- **Cubrir 25 es la peor estrategia económica**: necesita 83,3 % de acierto y el modelo da 74,5 %.
  Se falla menos, pero se pierde más.
- **Top-5 y Top-10 son las únicas near break-even**: el ROI no se distingue de cero.
- Modo "ganancia fija" (repartir 1 unidad entre k): EV −1,48 % (k=5), −5,77 % (k=10),
  −10,65 % (k=25); probabilidad de terminar en negativo tras 2.028 sorteos: 60,9 %, 96,7 % y 100 %.
- Sensibilidad al pago para Top-5: 28× = −8,0 %, 29× = −4,8 %, **30× = −1,5 %**,
  32× = +5,1 %, 35× = +14,9 %. Top-25 solo se vuelve positivo desde ~35×.
- **Conclusión:** el modelo ordena mejor que el azar y que Markov, pero **no vence al margen de la
  casa a 30×**. Para que sea rentable hace falta un pago ≥ 32× o subir el acierto. El IC del ROI
  incluye cero en Top-5/Top-10, así que ni siquiera hay evidencia de ganancia.

### D.6 Bug corregido: ZEBRA vs CEBRA (clase 23)

El scraper publica **`ZEBRA`**, pero el diccionario interno usa **`CEBRA`** (número 23).
`load_and_prepare_data` dejaba `Num_Int = NaN` y **borraba la fila en silencio**:

- 286 sorteos históricos y 52 del test quedaban fuera.
- La clase 23 no existía para el modelo: eran 37 clases y el azar del Top-25 parecía 67,57 %.
- Con la corrección son **38 clases**, el azar real es **65,79 %**, y todos los números anteriores
  de La Granjita quedan superados.

**Fix:** `ALIAS_ANIMALES = {"ZEBRA": "CEBRA"}` en `utils.py`, aplicado al cargar, con
`tests/test_animal_alias.py`. Los 2.028 sorteos reales se agregaron al Excel
(12.442 filas, 0 duplicados) y los 7 modelos se reentrenaron con la clase 23 incluida.

**Decisión:** se conserva `ml_ranking.py` y `ml_prospectivo.py`. La señal es real y persiste,
pero la rentabilidad depende del pago. Falta exponerlo en la UI y confirmar el multiplicador real.

### D.7 Cobertura Top-10/15 por hora en cinco loterías (exploratorio)

`analisis_cobertura_horas.py` repite el análisis prospectivo en La Granjita, Lotto Activo,
Lotto Activo RD, Lotto Activo Rd Int y Selva Plus: 120 días completos en 8 bloques walk-forward de
15 días (1.440 sorteos por lotería), pago 30× y 1 unidad por animal de la cobertura.

| Lotería | Top-5 | Top-10 | Top-15 | Top-25 | ROI Top-10 | ROI Top-15 |
|---|---:|---:|---:|---:|---:|---:|
| La Granjita | 16,81 % | 31,25 % | 47,78 % | 75,00 % | −6,25 % | −4,44 % |
| Lotto Activo | 17,92 % | 33,40 % | 49,44 % | 76,67 % | +0,21 % | −1,11 % |
| Lotto Activo RD | 13,40 % | 26,25 % | 38,82 % | 65,00 % | −21,25 % | −22,36 % |
| Lotto Activo Rd Int | 17,08 % | 32,85 % | 48,68 % | 78,89 % | −1,46 % | −2,64 % |
| Selva Plus* | 17,29 % | 34,24 % | 48,54 % | 75,69 % | +2,71 % | −2,92 % |

\* Selva Plus pasó a 100 animales/13 turnos en 2026-09; la hoja usa el histórico de 38 animales
(hasta 2026-08-30). Los datos nuevos se archivan en `data/SelvaPlus100.xlsx`.

**Conclusión:** al ampliar de 60 a 120 días, los ROI positivos de Lotto Activo y Selva Plus se
diluyeron hasta ≈0 %. Todos los IC 95 % globales incluyen cero salvo Lotto Activo RD, que es
claramente negativo. No hay cobertura rentable demostrada a 30×. Horas con ROI positivo en ambos
Top: Rd Int 18:30 (Top-10 42,5 %, +27,5 %), Lotto Activo 19:00, Selva Plus 19:00, Granjita 16:00.
Solo Rd Int 18:30/Top-10 supera el break-even en el límite inferior del IC, y es 1 de 120
comparaciones: probable azar. Sirve para probar con stake pequeño, no como confirmación.

---

## Etapa E — Producto e ingeniería (P4/P5) ✅

- [x] **E.1** Aviso de incertidumbre en la UI: junto a la tabla, el Top-25 de holdout, el azar y
      la regla de ±1,8 puntos. También avisa si el modelo no incluye los últimos sorteos.
- [x] **E.2** Comparador **⚖️ Comparar**: corre 2 métodos sobre los mismos datos y muestra los
      dos Top lado a lado, las coincidencias y los Scores.
- [x] **E.3** Reentrenamiento: el aviso detecta datos nuevos y el botón **♻️ Reentrenar** vuelve a
      entrenar con todo el historial.
- [x] **E.4** `CHANGELOG.md` con las fases 0–4 y la limpieza A/B/C.
- [x] **E.5** CatBoost **retirado** del registry: 67,55 % de Top-25 ≈ azar y obligaba a mantener
      un venv aparte.
- [x] **E.6** Predicción del **próximo sorteo** desde el ranking: `--siguiente`, `--hora HH:MM`,
      `--prev ANIMAL` y `--resto-dia`. Cada sorteo usa su hora y el resultado anterior; no es una
      lista fija del día. Tests en `tests/test_ml_ranking_siguiente.py` (6).

### ¿Qué modelo acierta más?

Walk-forward (WF, 3 folds) y prospectivo (P, 2.028 sorteos reales nuevos):

| Modelo | Top-1 (P) | Top-5 | Top-10 | Top-25 |
|---|---:|---:|---:|---:|
| **Ranking LightGBM (binary)** | 2,96 % | **16,39 % WF / 16,42 % P** | **31,68 / 31,41** | **75,05 / 74,46** |
| Ranking LightGBM (lambdarank) | — | 14,95 % WF | 30,72 WF | 73,57 WF |
| KNN + Markov α=0,5 | — | 14,84 % WF | 29,91 WF | 70,39 WF |
| Markov (1.er orden) | **3,55 %** | 14,01 / 14,45 | 27,33 / 28,40 | 70,04 / 69,18 |
| Azar | 2,63 % | 13,16 % | 26,32 % | 65,79 % |

**Lectura:** el ranking binario gana con claridad en Top-5/10/25 (IC de Top-25 disjunto de Markov).
En Top-1 no gana: Markov tuvo 3,55 % vs 2,96 %, aunque ambos son ruido. Para “acertar el animal
exacto” ningún modelo es fiable; para “que caiga dentro de los 5/25” el ranking es el mejor.
Aun así, el Top-5 (16,42 %) sigue por debajo del break-even a 30× (16,67 %).

---

## 3. Resumen ejecutivo

| Etapa | Problemas | Estado | Esfuerzo | Retorno |
|---|---|---|---|---|
| A | P0.1–P0.3 | ✅ hecho | 1 h | Alto (protege el trabajo) |
| B | P1.1–P1.4 | ✅ hecho (B.3 revertido) | 3–4 h | Bajo en acierto, alto en higiene |
| C | P3.1–P3.3 | ✅ hecho | 2–3 h | Alto (deja de decidirse sobre ruido) |
| D | P2.1–P2.2 | ✅ hecho | 3–4 h | Alto: 75,9 % Top-25, IC disjunto de Markov |
| E | P4–P5 | ✅ hecho | 2–3 h | Medio (honestidad y mantenimiento) |
| E.6 | Predicción del próximo sorteo por hora | ✅ hecho | 1 h | Alto (convierte el ranking en algo usable) |

## 4. Lo que esta ruta **no** promete

- No promete predecir la lotería. Los datos actuales no muestran señal superior a la
  distribución histórica de los animales.
- No promete que la Etapa D gane. Promete que, si hay señal por candidato, es la forma de
  encontrarla; y si no la hay, quedará medido y documentado.
- No se toca el Python del sistema: todo corre con `python3` y sus dependencias globales
  (CatBoost se retiró en la Etapa E).

## 5. Bitácora

| Fecha | Etapa | Hecho | Resultado |
|---|---|---|---|
| 2026-12-01 | — | Inventario de problemas y ruta creada | 33/33 tests OK; nada ejecutado aún |
| 2026-12-01 | A | 6 commits lógicos + push a `origin/main` | `2b4403e..e6986b0`, árbol limpio |
| 2026-12-01 | B | Limpieza 29 → 11 features; 27 nuevas probadas y revertidas | RF 69,92 % · ET 70,11 % |
| 2026-12-01 | B.4 | Calendario validado como ruido y eliminado | ET 68,58 % → 70,11 % |
| 2026-12-01 | C | Bootstrap por fecha, test de ruido y CSV de experimentos | 37/37 tests OK; todos los IC se solapan |
| 2026-12-01 | C | Modelos con features viejas se ignoran al cargar | evita error de forma silencioso |
| 2026-12-01 | E | Aviso de incertidumbre, comparador, reentrenamiento y CHANGELOG | 38/38 tests OK |
| 2026-12-01 | E.5 | CatBoost retirado; 7 modelos de La Granjita reentrenados | RF 70,27 % · KNN 66,75 % |
| 2026-12-02 | D | Formato largo (469k filas con 38 clases) con LightGBM binary/lambdarank | **75,05 %** Top-25, IC [74,20–75,86] |
| 2026-12-02 | D.4 | Auditoría: la mejora viene de anti-repetición del histórico | `lotto_activo_rd` no gana; `selva_plus` 78,0 % |
| 2026-12-02 | D.5 | Validación prospectiva con 2.028 sorteos reales (modelo congelado) | 74,46 % Top-25; persiste 6 meses |
| 2026-12-02 | D.5 | Economía a 30×: ningún Top-k rentable; Top-25 −10,7 % | Top-5 −1,5 %; 32× lo vuelve +5,1 % |
| 2026-12-02 | D.6 | Bug ZEBRA/CEBRA borraba la clase 23 en silencio | 286+52 sorteos recuperados; azar 65,79 % |
| 2026-12-02 | D.6 | 2.028 sorteos reales agregados; 7 modelos reentrenados con 38 clases | 12.442 filas; suite 50/50 |
| 2026-12-03 | E.6 | Predicción del próximo sorteo (`--siguiente`, `--hora`, `--prev`, `--resto-dia`) | 6 tests nuevos; suite 56/56 |
| 2026-12-03 | D.7 | Cobertura Top-10/15 por hora en 5 loterías (120 días walk-forward) | Los ROI positivos de 60 días se diluyen a ≈0 %; solo Rd Int 18:30 asoma (1/120 comparaciones) |

---

#ml #loteria #ruta #features
