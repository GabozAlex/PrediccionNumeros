#!/usr/bin/env bash
# Instala el bot de Telegram como servicio de usuario (arranca solo al encender
# el PC y sigue vivo aunque cierres la sesión).
#
# Uso:
#   bash scripts/instalar_bot.sh            # muestra qué haría
#   bash scripts/instalar_bot.sh --aplicar  # lo instala de verdad
#
# Antes necesitas el token de @BotFather en:
#   ~/.config/prediccion_numeros/telegram.env
# con una sola línea:  TELEGRAM_TOKEN=123456:ABC...
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOKEN_FILE="$HOME/.config/prediccion_numeros/telegram.env"
UNIDAD="$HOME/.config/systemd/user/prediccion-bot.service"
APLICAR=0
[[ "${1:-}" == "--aplicar" ]] && APLICAR=1

if [[ ! -f "$TOKEN_FILE" ]]; then
    echo "Falta $TOKEN_FILE"
    echo "Créalo con:"
    echo "  mkdir -p $(dirname "$TOKEN_FILE")"
    echo "  printf 'TELEGRAM_TOKEN=TU_TOKEN\\n' > $TOKEN_FILE"
    echo "  chmod 600 $TOKEN_FILE"
    exit 1
fi

echo "Repo:    $REPO"
echo "Unidad:  $UNIDAD"
cat <<EOF

[Unit]
Description=Bot de Telegram de predicciones (Top-5)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$REPO
ExecStart=/usr/bin/python3 $REPO/bot_telegram.py
Restart=always
RestartSec=10
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=default.target
EOF

if [[ $APLICAR -eq 0 ]]; then
    echo
    echo "(modo prueba: no se ha escrito nada; añade --aplicar)"
    exit 0
fi

mkdir -p "$(dirname "$UNIDAD")"
cat > "$UNIDAD" <<EOF
[Unit]
Description=Bot de Telegram de predicciones (Top-5)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$REPO
ExecStart=/usr/bin/python3 $REPO/bot_telegram.py
Restart=always
RestartSec=10
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now prediccion-bot.service
loginctl enable-linger "$USER" || sudo loginctl enable-linger "$USER"
systemctl --user --no-pager status prediccion-bot.service | head -12
echo
echo "Listo. En Telegram abre tu bot y manda /start."
echo "Logs: journalctl --user -u prediccion-bot -f"
