# Despliegue del bot en Render

El bot deja de depender de la PC y corre en un **Background Worker** de Render.
Plan `0.5c-512mb` = **$7/mes**, siempre encendido. El plan gratis se duerme
y no sirve para este bot.

## 1. Preparar el repo

Sube a GitHub **el contenido de esta carpeta** (`PrediccionNumeros/`).

- No subas el token: está en `~/.config/prediccion_numeros/telegram.env`, fuera del repo.
- `.dockerignore` excluye cachés, tests y los `.pkl` grandes de `resultados/`.
- Si decides subir la raíz `/home/gaboz/programar` en vez de esta carpeta, añade
  `rootDir: PrediccionNumeros` dentro del servicio en `render.yaml`.

## 2. Crear el worker en Render

1. Render → **New** → **Background Worker**.
2. Conecta el repo de GitHub.
3. Runtime: **Docker** (detecta el `Dockerfile` automáticamente).
4. Plan: **0.5 CPU / 512 MB** (`0.5c-512mb`, $7/mes). Región: Oregon.
5. Variables de entorno:

| Variable | Valor |
|---|---|
| `TELEGRAM_TOKEN` | el token que te dio @BotFather |
| `TELEGRAM_CHAT_ID` | `7090897166` |
| `TZ` | `America/Caracas` |
| `PYTHONUNBUFFERED` | `1` |

6. Deploy.

También puedes usar el botón **Blueprint** de Render: detecta `render.yaml` y
te pide solo los dos valores marcados como `sync: false` (token y chat_id).

## 3. Verificar

En los logs del worker debe aparecer:

```
Bot arrancado. Ctrl+C para parar.
```

Luego en Telegram, a **@LoteriaGranjitaBot**, manda `/g17`. Debe responder con
el Top-5 de La Granjita. Si no responde, revisa los logs del worker.

## 4. Funcionamiento

- Avisos automáticos: **sábado 16:10 y 18:10**, con el sorteo inmediatamente anterior.
- Comandos: `/g17`, `/g19`, `/granjita`, `/siguiente`, `/plan`.
- Plan vigente: solo La Granjita, sábados 17:00 y 19:00, Top-5 a U=25.
- El bot actualiza `data/LaGranjita.xlsx` dentro del contenedor con el scraper.
  Cada deploy reinicia ese archivo a la versión incluida en el repo; el scraper
  vuelve a ponerlo al día automáticamente.

## 5. Si rotas el token

@BotFather → `/revoke` → generas uno nuevo → actualizas `TELEGRAM_TOKEN` en
Render y reinicias el worker. No cambies nada del plan ni de la contabilidad.
