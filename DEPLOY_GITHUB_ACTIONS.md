# Listas por GitHub Actions (gratis, sin PC)

Dos tareas programadas envían el Top-5 a Telegram el sábado a las **16:10**
(para 17:00) y **18:10** (para 19:00), hora de Venezuela. Además puedes pedir
una lista manualmente desde el celular.

No hay servidor que mantener, no hay pings, no cuesta nada: usa ~60 min/mes
de los 2000 min gratuitos de GitHub Actions.

## 1. Preparar el repo

Crea un repo en GitHub con **el contenido de esta carpeta** (`PrediccionNumeros/`).
El archivo del workflow ya está en `.github/workflows/lista_granjita.yml`.

Importante: incluye `data/LaGranjita.xlsx` (240 KB). El workflow actualiza el
Excel con el scraper en cada corrida; si el scraper falla, usa el Excel del repo.

No subas el token: vive en los secrets de GitHub.

## 2. Secrets

En el repo: **Settings → Secrets and variables → Actions → New repository secret**.

| Nombre | Valor |
|---|---|
| `TELEGRAM_TOKEN` | token que te dio @BotFather |
| `TELEGRAM_CHAT_ID` | tu chat_id de Telegram |

## 3. Probar

En el repo, pestaña **Actions** → *Lista Top-5 La Granjita* → **Run workflow** →
elige `17:00`. En unos 30–60 s debe llegarte la lista a Telegram.

## 4. Horarios

El workflow usa cron en UTC:

| Cron UTC | Hora Venezuela | Para el sorteo |
|---|---|---|
| `10 20 * * 6` | sábado 16:10 | 17:00 |
| `10 22 * * 6` | sábado 18:10 | 19:00 |

GitHub puede retrasar o saltar corridas en momentos de mucha carga (unos
minutos). Si no ves el mensaje, usa **Run workflow** manual.

## 5. Pedir una lista desde la calle

Actions → *Lista Top-5 La Granjita* → **Run workflow** → eliges `17:00` o
`19:00`. Funciona desde el navegador del celular (y desde la app de GitHub si
tu versión permite disparar workflows).

## 6. Evitar mensajes dobles

Mientras GitHub Actions envía los avisos, conviene que el bot local no los
envíe también. Arráncalo en la PC con:

```
python3 bot_telegram.py --sin-avisos
```

Así el bot local sigue sirviendo `/g17` y `/g19` cuando tengas la PC, pero los
avisos automáticos salen solo desde Actions.

## 7. Plan vigente (no cambia)

Solo La Granjita, sábados 17:00 y 19:00, Top-5 a U=25. Nada de esto modifica
el protocolo ni la contabilidad del ciclo.
