# Ruta de mejoras ML — problemas actuales y orden de solución

> Complementa a [`ROADMAP_ML.md`](ROADMAP_ML.md) (fases 0–4, ya cerradas) y a
> [`DATOS_ML.md`](DATOS_ML.md) (qué datos y features se usan).
> Este documento es la **hoja de ruta viva**: lo que falta, en qué orden y con qué criterio
> se decide si algo se queda o se revierte.
>
> **Estado:** etapas **A, B y C ejecutadas** (2026-12-01); D y E pendientes.
> **Base medida:** `main` @ `e6986b0` + limpieza · **38/38 tests OK**

---

## 0. Regla de decisión (se aplica a todo lo que sigue)

Sin esta regla, cada cambio se vuelve opinión. Con 37 clases y ~2.700 sorteos de test por fold,
el error estándar del Top-25 es **≈ 0,9 puntos**; por tanto:

| Resultado en walk-forward | Veredicto |
|---|---|
| Mejora **≥ +1,8 pts** de Top-25 sobre el mejor actual (71,02 %) | Se queda |
| Mejora **< 1,8 pts** | Ruido → se documenta y se revierte |
| Empeora el logloss sin mejorar Top-k | Se revierte |
| Mejora solo en un fold | Se revierte (inestable) |

**Mejor actual de referencia (medido 2026-12-01):** `Markov (1.er orden)` →
**70,66 %** Top-25, IC 95 % [69,61–71,66]. **Ningún modelo ML separa su IC del de Markov.**
**Azar:** 67,57 %.

> Antes de la limpieza se citaba `ET + Markov (α=0,5)` = 71,02 %. Con el conjunto de 11
> features ese valor baja a 69,73 %: el 71,02 % no era reproducible y estaba dentro del ruido.

Todo experimento se anota en `resultados/experimentos.csv` (ver P3.3) con fecha, modelo,
conjunto de features y métricas. Un cambio sin fila en ese CSV no existe.

---

## 1. Inventario de problemas

Evidencia medida sobre La Granjita (10.104 filas útiles, 37 clases), no impresiones.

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
| P3.4 | CatBoost no aporta y arrastra un venv | 67,55 % Top-25 (≈ azar); requiere `.venv` por PEP 668 | Bajo: decisión de mantener o retirar |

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
  - `chore: ignorar .venv y catboost_info; CatBoost opcional`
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

## Etapa D — Formato largo por candidato (P2) — la apuesta

### D.1 Concepto

Cambiar de **una fila por sorteo** a **una fila por (sorteo, candidato)**:

```
10.104 sorteos × 37 clases ≈ 374.000 filas
y = 1 si el candidato fue el número sorteado, 0 si no
```

Así cada estadística "por número" cabe como columna legítima:

| Feature por candidato | Cómo se calcula (causal) |
|---|---|
| `gap_cand` | sorteos desde la última aparición de ese candidato, antes de este sorteo |
| `freq_10/50/100_cand` | veces que salió en las últimas 10/50/100 |
| `prob_trans_prev_cand` | P(cand \| número anterior) con conteos previos |
| `lift_dia_cand` | frecuencia del candidato ese día de la semana vs global |
| `prob_hora_cand` | frecuencia del candidato a esa hora |
| `prob_cooc_prev_cand` | co-ocurrencia mismo día con el anterior |
| `pos_media_dia_cand` | posición media del candidato dentro del día |
| `es_prev`, `dif_ciclica_prev_cand` | relación directa con el sorteo anterior |

Se combinan con un subconjunto del contexto actual (nivel reciente, hora) como columnas
repetidas por fila.

### D.2 Implementación

- [ ] `ml_ranking.py`: constructor del dataset largo + caché en disco.
- [ ] Modelo binario LightGBM (`objective='binary'`) y variante `rank:pairwise`.
- [ ] Puntuar candidatos por probabilidad → Top-k.
- [ ] Evaluar con **los mismos folds y semillas** de `ml_eval.py` para que sea comparable.

**Coste estimado:** 374k filas × ~25 features; ~1–2 min por fold con LightGBM. Aceptable.

**Criterio de cierre de D:** supera 72,8 % Top-25 o mejora el logloss con IC disjunto.
Si no, se conserva el motor de features (reutilizable) y se documenta el resultado negativo.
Probabilidad honesta de éxito: **baja**, pero es la única formulación que puede capturar la
señal que Markov explota a mano.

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

---

## 3. Resumen ejecutivo

| Etapa | Problemas | Estado | Esfuerzo | Retorno |
|---|---|---|---|---|
| A | P0.1–P0.3 | ✅ hecho | 1 h | Alto (protege el trabajo) |
| B | P1.1–P1.4 | ✅ hecho (B.3 revertido) | 3–4 h | Bajo en acierto, alto en higiene |
| C | P3.1–P3.3 | ✅ hecho | 2–3 h | Alto (deja de decidirse sobre ruido) |
| D | P2.1–P2.2 | ⏳ pendiente | 1–2 días | Incierto, pero es la única con recorrido |
| E | P4–P5 | ⏳ pendiente | 2–3 h | Medio (honestidad y mantenimiento) |

## 4. Lo que esta ruta **no** promete

- No promete predecir la lotería. Los datos actuales no muestran señal superior a la
  distribución histórica de los animales.
- No promete que la Etapa D gane. Promete que, si hay señal por candidato, es la forma de
  encontrarla; y si no la hay, quedará medido y documentado.
- No se toca el Python del sistema: CatBoost sigue aislado en `.venv`.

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

---

#ml #loteria #ruta #features
