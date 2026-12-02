# Ruta de mejoras ML — problemas actuales y orden de solución

> Complementa a [`ROADMAP_ML.md`](ROADMAP_ML.md) (fases 0–4, ya cerradas) y a
> [`DATOS_ML.md`](DATOS_ML.md) (qué datos y features se usan).
> Este documento es la **hoja de ruta viva**: lo que falta, en qué orden y con qué criterio
> se decide si algo se queda o se revierte.
>
> **Estado:** propuesta aprobada pendiente de ejecución · **Creado:** 2026-12-01
> **Base medida:** `main` @ `2b4403e` + cambios locales · **33/33 tests OK**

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

**Mejor actual de referencia:** `ET + Markov (α=0,5)` → **71,02 %** Top-25, logloss 3,736.
**Azar:** 67,57 %. **Markov solo:** 70,66 %.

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

## Etapa A — Cerrar el trabajo (P0)

- [ ] **A.1** Commit por bloques lógicos (no un commit gigante):
  - `fix(ml): pipeline ColumnTransformer válido + features causales sin fuga`
  - `feat(ml): evaluación walk-forward, registry y persistencia versionada`
  - `feat(ui): métodos ML, columna Score y entrenamiento on-demand`
  - `docs(ml): DATOS_ML, ROADMAP_ML y RUTA_MEJORAS_ML`
  - `test(ml): 13 pruebas del pipeline ML`
- [ ] **A.2** `git push origin main`.
- [ ] **A.3** Índice de documentación: enlazar los `.md` desde `README.md` con una sección
      "Documentación" y marcar `PLAN_CORRECCION_TECNICA.txt` como histórico.

**Criterio de cierre:** `git status` limpio, `origin/main` al día, 33/33 tests en verde.

---

## Etapa B — Limpiar y ampliar features (P1)

### B.1 Quitar lo muerto (P1.1)

Eliminar de `SAFE_NUMERIC_FEATURES` / `SAFE_CATEGORICAL_FEATURES`:

`Mismo_Num_3_Prev`, `Racha_Num_Prev`, `Repite_Num_Prev`, `Repite_Animal_Prev`,
`Mismo_Animal_3_Sorteos_Prev`.

> Las columnas siguen existiendo en el DataFrame (otros módulos las usan); solo dejan de
> entrar al modelo. 29 → 24 features.

### B.2 Quitar la redundancia (P1.2)

- [ ] Quedarse con `Media_5_N` / `Std_5_N` y eliminar `Media_Movil_5` / `Std_Movil_5`
      (corr 0,86 con las anteriores y `Numero` == `Num_Int` al 97,6 %).
- [ ] Eliminar `Posicion_Previo` (duplica `Num_Int_Prev`).
- [ ] Verificar que el holdout no empeora antes de fijar el cambio.

### B.3 Añadir memoria temporal (P1.4)

Todas causales, todas con `shift` ≥ 1:

| Grupo | Features nuevas |
|---|---|
| Lags | `Lag_3_Num`, `Lag_6_Num`, `Lag_36_Num`, `Lag_84_Num` (mismo día de la semana) |
| Diferencias | `Dif_Num_3`, `Dif_Num_12`, `Dif_Num_84` |
| Ventanas | `Media_3/10/20/50_N`, `Std_3/10/20/50_N`, `Min_10_N`, `Max_10_N`, `Rango_10_N` |
| Diversidad | `N_Distintos_10`, `N_Distintos_20`, `Entropia_20` |
| Rachas actuales | `Racha_Paridad`, `Racha_Color`, `Racha_Grupo` (longitud, no booleano) |
| Calendario estable | `Sorteo_Idx_Dia` (0..11), `Dias_Desde_Inicio` |
| Lag-1 de lo excluido | `Gap_Num_Prev`, `Freq_10_Prev`, `Prob_Trans_Prev` |

**Riesgo:** pasar de 24 a ~55 features con 10.104 filas y 37 clases diluye el bosque.
Por eso B.3 se mide **con ablación**: cada grupo se añade solo y se compara.

### B.4 Validar o tirar el calendario (P1.3)

- [ ] Ablación: entrenar sin `Mes`/`Hora_*`/`Dia_*`/`Es_Fin_Semana` y comparar.
- [ ] Si no empeora, el calendario era ruido → se queda fuera o se reduce a `Sorteo_Idx_Dia`.

**Criterio de cierre de B:** Top-25 > 71,02 % + 1,8 pts (es decir > 72,8 %), o se revierte
todo y se documenta como "sin mejora". Es probable que no pase: el valor de B es dejar el
conjunto limpio y medido, no ganar puntos.

---

## Etapa C — Infra de medición (P3)

### C.1 Intervalos de confianza (P3.1)

- [ ] `ml_eval.py --bootstrap 2000`: **block bootstrap por fecha** (no por fila, para respetar
      la dependencia temporal) del Top-25 y del logloss.
- [ ] Salida: métrica ± IC 95 % por modelo.
- [ ] Regla: si los IC de dos modelos se solapan, se declaran **empatados**.

### C.2 Test de ruido automatizado (P3.2)

- [ ] `tests/test_ml_ruido.py`: barajar `Num_Int` (rompe toda relación temporal) y exigir que
      Markov, frecuencia y RF queden a ≤ 2 SE del azar.
- [ ] Debe correr en CI: protege contra la reintroducción de fuga de datos.

### C.3 Registro de experimentos (P3.3)

- [ ] `ml_eval.py` escribe/actualiza `resultados/experimentos.csv`:
      `fecha, commit, loteria, folds, features_hash, modelo, top5, top10, top25, logloss, notas`.
- [ ] `features_hash` = hash de la lista de features, para detectar cambios de conjunto.
- [ ] Añadir `resultados/` a `.gitignore` o versionarlo (decisión: versionar el CSV, es pequeño).

**Criterio de cierre de C:** dos corridas del mismo commit dan el mismo CSV (reproducible) y el
test de ruido pasa.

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

## Etapa E — Producto e ingeniería (P4/P5)

- [ ] **E.1** Aviso de incertidumbre en la UI: junto a la columna Score, una nota fija
      "sin evidencia de señal predictiva; el Top-25 esperado por azar es 67,6 %".
- [ ] **E.2** Comparador: botón "comparar métodos" que corre 2 métodos sobre el mismo sorteo.
- [ ] **E.3** Reentrenamiento: detectar datos nuevos y ofrecer reentrenar.
- [ ] **E.4** `CHANGELOG.md` con las fases 0–4.
- [ ] **E.5** Decidir CatBoost (P3.4): mantener como opcional o retirar el venv.

---

## 3. Resumen ejecutivo

| Etapa | Problemas | Esfuerzo | Retorno esperado |
|---|---|---|---|
| A | P0.1–P0.3 | 1 h | Alto (protege el trabajo) |
| B | P1.1–P1.4 | 3–4 h | Bajo en acierto, alto en higiene |
| C | P3.1–P3.3 | 2–3 h | Alto (deja de decidirse sobre ruido) |
| D | P2.1–P2.2 | 1–2 días | Incierto, pero es la única con recorrido |
| E | P4–P5 | 2–3 h | Medio (honestidad y mantenimiento) |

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

---

#ml #loteria #ruta #features #pendiente
