#!/usr/bin/env bash
# Install the ANPR stand on the Orange Pi. Run as root from the package folder:
#   sudo bash deploy/install.sh
# Idempotent: safe to run again after an update.
set -euo pipefail

APP=/opt/anpr
USER_NAME=anpr
SRC="$(cd "$(dirname "$0")/.." && pwd)"

echo "== 1/6 system packages"
apt-get update -qq
apt-get install -y -qq v4l-utils gpiod libgpiod-dev build-essential curl ca-certificates rsync >/dev/null
# adb: an Android phone on a USB cable as the camera (IP Webcam app + "adb forward tcp:8080 tcp:8080")
apt-get install -y -qq adb >/dev/null || echo "WARN: adb not installed, phone-on-cable camera unavailable"

echo "== 2/6 user and folder"
id "$USER_NAME" >/dev/null 2>&1 || useradd -m -s /bin/bash "$USER_NAME"
usermod -aG video,dialout "$USER_NAME"
getent group plugdev >/dev/null && usermod -aG plugdev "$USER_NAME" || true  # USB access for adb
# Armbian has no gpio group and /dev/gpiochip* is root-only: create the group and let it use the chips
groupadd -f gpio
usermod -aG gpio "$USER_NAME"
echo 'SUBSYSTEM=="gpio", KERNEL=="gpiochip*", GROUP="gpio", MODE="0660"' > /etc/udev/rules.d/60-anpr-gpio.rules
# the board's own green LED (signal mode "led"): let the gpio group write its brightness / trigger files
cat > /etc/udev/rules.d/61-anpr-led.rules <<'EOF'
SUBSYSTEM=="leds", KERNEL=="green_led", RUN+="/bin/sh -c 'chgrp gpio /sys%p/brightness /sys%p/trigger; chmod g+w /sys%p/brightness /sys%p/trigger'"
EOF
udevadm control --reload-rules
udevadm trigger --subsystem-match=gpio --action=change || true
udevadm trigger --subsystem-match=leds --action=add || true
mkdir -p "$APP"
if [ "$SRC" != "$APP" ]; then
  # config.local.toml = the board's own settings (camera address, modes): never overwritten
  rsync -a --delete --exclude .venv --exclude data/anpr.db --exclude data/photos --exclude report.txt \
    --exclude config.local.toml "$SRC/" "$APP/"
fi
chown -R "$USER_NAME:$USER_NAME" "$APP"

echo "== 3/6 uv + Python 3.11"
if ! sudo -u "$USER_NAME" bash -lc 'command -v uv' >/dev/null 2>&1; then
  sudo -u "$USER_NAME" bash -lc 'curl -LsSf https://astral.sh/uv/install.sh | sh' >/dev/null
fi
UV="/home/$USER_NAME/.local/bin/uv"
sudo -u "$USER_NAME" "$UV" python install 3.11
sudo -u "$USER_NAME" "$UV" venv --python 3.11 --allow-existing "$APP/.venv"

echo "== 4/6 Python packages (aarch64 wheels; may take several minutes)"
sudo -u "$USER_NAME" "$UV" pip install --python "$APP/.venv/bin/python" -r "$APP/requirements.txt"
sudo -u "$USER_NAME" "$UV" pip install --python "$APP/.venv/bin/python" "gpiod>=2.2" || echo "WARN: gpiod Python bindings failed; console signal only"

echo "== 5/6 bundled models into the cache"
if [ -d "$APP/models/cache" ]; then
  sudo -u "$USER_NAME" mkdir -p "/home/$USER_NAME/.cache"
  sudo -u "$USER_NAME" cp -r "$APP/models/cache/." "/home/$USER_NAME/.cache/"
fi

echo "== 6/6 systemd service (installed, not enabled; enable after the stand test)"
cp "$APP/deploy/anpr.service" /etc/systemd/system/anpr.service
systemctl daemon-reload

echo "Done. Next: sudo -u $USER_NAME $APP/.venv/bin/python $APP/selfcheck.py"
