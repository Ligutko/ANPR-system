#!/usr/bin/env bash
# Runs once on the board's first boot (anpr-firstboot.service). Idempotent: safe if a reboot interrupts it.
# Creates user anpr with our SSH key, sets the root password, skips the Armbian first-login wizard,
# installs Tailscale and joins the operator's tailnet with a one-time auth key.
set -u
# The log lives on the SD card, NOT in /var/log: Armbian keeps /var/log in RAM (zram) and loses it at power-off.
LOGDIR=/var/lib/anpr-firstboot-logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/firstboot.log
exec >>"$LOG" 2>&1
echo "=== $(date) anpr-firstboot start"

# The board has no battery clock: it restarts from the last saved time, and TLS / apt reject certificates and
# repositories dated after that ("not yet valid"). Set the clock from the HTTP Date header (plain HTTP, no certificate).
fix_clock() {
  [ "$(timedatectl show -p NTPSynchronized --value 2>/dev/null)" = "yes" ] && return 0
  local u d
  for u in http://connectivitycheck.gstatic.com/generate_204 http://neverssl.com http://detectportal.firefox.com/success.txt; do
    d=$(curl -sI --max-time 8 "$u" | tr -d '\r' | sed -n 's/^[Dd]ate: //p' | head -n 1)
    if [ -n "$d" ] && date -u -s "$d" >/dev/null 2>&1; then echo "clock set from $u: $(date)"; return 0; fi
  done
  return 1
}

# What a human needs to see when the card is read afterwards.
diag() {
  echo "--- diag $(date)"
  ip -br a; ip route
  resolvectl status 2>&1 | head -n 12
  timedatectl show -p NTPSynchronized -p TimeUSec 2>&1
  echo "dns: $(getent hosts tailscale.com | head -n 1)"
  echo "ping gateway: $(ping -c1 -W2 "$(ip route | awk '/default/{print $3; exit}')" >/dev/null 2>&1 && echo ok || echo FAIL)"
  echo "ping 1.1.1.1: $(ping -c1 -W2 1.1.1.1 >/dev/null 2>&1 && echo ok || echo FAIL)"
  echo "http: $(curl -s -o /dev/null -m 8 -w '%{http_code}' http://connectivitycheck.gstatic.com/generate_204 2>&1)"
  echo "https: $(curl -sS -o /dev/null -m 8 -w '%{http_code}' https://tailscale.com 2>&1)"
  sync
}
CFG=/etc/anpr
DONE=/var/lib/anpr-firstboot.done

# 1. user, key, passwords (do not depend on the network)
if ! id anpr >/dev/null 2>&1; then
  useradd -m -s /bin/bash -G sudo,video,dialout anpr
fi
getent group gpio >/dev/null && usermod -aG gpio anpr
install -d -m 700 -o anpr -g anpr /home/anpr/.ssh
install -m 600 -o anpr -g anpr "$CFG/authorized_keys" /home/anpr/.ssh/authorized_keys
[ -s "$CFG/user_password" ] && echo "anpr:$(cat "$CFG/user_password")" | chpasswd
[ -s "$CFG/root_password" ] && echo "root:$(cat "$CFG/root_password")" | chpasswd
echo "anpr ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/anpr && chmod 440 /etc/sudoers.d/anpr
rm -f /root/.not_logged_in_yet   # no interactive Armbian wizard
hostnamectl set-hostname anpr-orangepi || true

# 2. wait for internet (up to 15 min)
for i in $(seq 1 90); do
  fix_clock
  curl -fsS --max-time 8 https://tailscale.com >/dev/null && break
  echo "waiting for internet ($i)"
  [ $((i % 3)) -eq 1 ] && diag
  sync; sleep 10
done
diag

# 3. Tailscale
if ! command -v tailscale >/dev/null; then
  curl -fsSL https://tailscale.com/install.sh | sh
fi
systemctl enable --now tailscaled
if tailscale status >/dev/null 2>&1; then
  echo "tailscale already logged in"
elif [ -s "$CFG/tskey" ]; then
  tailscale up --authkey="$(cat "$CFG/tskey")" --hostname=anpr-orangepi && echo "tailscale up OK"
fi

# 4. finish only when Tailscale is connected; otherwise the service retries on next boot
if tailscale status >/dev/null 2>&1; then
  shred -u "$CFG/tskey" "$CFG/user_password" "$CFG/root_password" 2>/dev/null || true
  touch "$DONE"
  echo "=== $(date) anpr-firstboot done: $(tailscale ip -4 2>/dev/null)"
  sync
else
  echo "=== $(date) tailscale not connected yet, will retry on next boot"
  sync
  exit 1
fi
