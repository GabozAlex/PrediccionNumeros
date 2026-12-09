#!/usr/bin/env bash
# Instala el registrador de Mega Animalitos como servicio de usuario.
#
# Uso:
#   bash scripts/instalar_mega.sh            # muestra qué haría
#   bash scripts/instalar_mega.sh --aplicar  # lo instala y arranca
#
# Deja corriendo `mega_animalitos.py --vigilar`: encuesta la página cada minuto
# y acumula los sorteos en data/MegaAnimalitos.csv.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIDAD="$HOME/.config/systemd/user/prediccion-mega.service"
APLICAR=0
[[ "${1:-}" == "--aplicar" ]] && APLICAR=1

cat <<EOF
[Unit]
Description=Registrador de Mega Animalitos (cada 2 min)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$REPO
ExecStart=/usr/bin/python3 $REPO/mega_animalitos.py --vigilar
Restart=always
RestartSec=15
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
Description=Registrador de Mega Animalitos (cada 2 min)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$REPO
ExecStart=/usr/bin/python3 $REPO/mega_animalitos.py --vigilar
Restart=always
RestartSec=15
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now prediccion-mega.service
loginctl enable-linger "$USER" 2>/dev/null || echo "AVISO: no se pudo activar linger; el servicio se parará al cerrar sesión"
systemctl --user --no-pager status prediccion-mega.service | head -12
echo
echo "Logs: journalctl --user -u prediccion-mega -f"
echo "Datos: $REPO/data/MegaAnimalitos.csv"
