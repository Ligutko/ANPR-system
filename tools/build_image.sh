#!/usr/bin/env bash
# Build dist/anpr-orangepi.img.xz from the stock Armbian image. Run inside WSL as root:
#   wsl -u root bash /mnt/d/IMPERIA_PROJECTS/projects/anpr-barrier/tools/build_image.sh
# Needs in ../.env: TAILSCALE_AUTHKEY, ANPR_ROOT_PASSWORD, ANPR_USER_PASSWORD (values are never printed).
set -euo pipefail
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
# Base image. v1 used the trixie trunk build (kernel 6.18): the expansion board (Ethernet + USB) is dead there.
# v2 uses the stable Armbian 25.5.1 bookworm build (kernel 6.12.23); forum users report the expansion board working on 6.12.
SRC_XZ="${SRC_XZ:-$PROJ/dist/image/armbian_zero2w_bookworm_6.12_minimal.img.xz}"
OUT="${OUT:-$PROJ/dist/anpr-orangepi.img.xz}"
WORK=/root/anpr-build
MNT=$WORK/mnt
PUBKEY_FILE="${PUBKEY_FILE:?set PUBKEY_FILE to the .pub key path}"

set -a; source <(tr -d '\r' < "${ENV_FILE:-$PROJ/.env}"); set +a
for v in TAILSCALE_AUTHKEY ANPR_ROOT_PASSWORD ANPR_USER_PASSWORD; do
  [ -n "${!v:-}" ] || { echo "missing $v in .env"; exit 1; }
done
case "$TAILSCALE_AUTHKEY" in tskey-auth-*) ;; *) echo "TAILSCALE_AUTHKEY does not look like tskey-auth-..."; exit 1;; esac

# Wi-Fi (v3): the expansion board (Ethernet + USB) is dead on this unit, the Wi-Fi chip on the main board is the way online.
# WIFI_SSID and WIFI_PASSWORD are both optional, but if one is set the other is required (WPA2: 8..63 chars; SSID: 1..32 bytes).
WIFI_SSID="${WIFI_SSID:-}"; WIFI_PASSWORD="${WIFI_PASSWORD:-}"
if [ -n "$WIFI_SSID$WIFI_PASSWORD" ]; then
  [ -n "$WIFI_SSID" ] && [ -n "$WIFI_PASSWORD" ] || { echo "set both WIFI_SSID and WIFI_PASSWORD in .env (or neither)"; exit 1; }
  [ "$(printf '%s' "$WIFI_SSID" | wc -c)" -le 32 ] || { echo "WIFI_SSID longer than 32 bytes"; exit 1; }
  pl=$(printf '%s' "$WIFI_PASSWORD" | wc -c)
  { [ "$pl" -ge 8 ] && [ "$pl" -le 63 ]; } || { echo "WIFI_PASSWORD must be 8..63 characters (now $pl)"; exit 1; }
fi

mkdir -p "$WORK" "$MNT"
echo "== unpack"
xz -dc "$SRC_XZ" > "$WORK/image.img"

echo "== mount root partition"
LOOP=$(losetup -fP --show "$WORK/image.img")
trap 'umount "$MNT" 2>/dev/null || true; losetup -d "$LOOP" 2>/dev/null || true' EXIT
PART="${LOOP}p1"
[ -b "$PART" ] || { echo "no partition p1 on $LOOP"; lsblk "$LOOP"; exit 1; }
mount "$PART" "$MNT"
[ -f "$MNT/etc/armbian-release" ] || { echo "not an Armbian root filesystem"; exit 1; }
# the first-boot script needs these inside the image; fail here, not on the board
for b in curl useradd usermod chpasswd hostnamectl systemctl shred install netplan wpa_supplicant; do
  found=""
  for d in usr/bin usr/sbin bin sbin; do [ -e "$MNT/$d/$b" ] && found=1; done
  [ -n "$found" ] || { echo "missing $b in the image"; exit 1; }
done
[ -f "$MNT/root/.not_logged_in_yet" ] || echo "WARN: /root/.not_logged_in_yet not found"
echo "kernel: $(ls "$MNT/lib/modules")"
echo "netplan: $(ls "$MNT/etc/netplan" 2>/dev/null | tr '\n' ' ')"
echo "net services: $(ls "$MNT/etc/systemd/system/multi-user.target.wants" | grep -iE 'network|wpa' | tr '\n' ' ')"

echo "== write first-boot files"
install -d -m 700 "$MNT/etc/anpr"
install -m 600 "$PUBKEY_FILE" "$MNT/etc/anpr/authorized_keys"
printf '%s' "$TAILSCALE_AUTHKEY" > "$MNT/etc/anpr/tskey"
printf '%s' "$ANPR_ROOT_PASSWORD" > "$MNT/etc/anpr/root_password"
printf '%s' "$ANPR_USER_PASSWORD" > "$MNT/etc/anpr/user_password"
chmod 600 "$MNT/etc/anpr/"*
install -m 755 "$PROJ/deploy/firstboot/anpr-firstboot.sh" "$MNT/usr/local/sbin/anpr-firstboot.sh"
sed -i 's/\r$//' "$MNT/usr/local/sbin/anpr-firstboot.sh"
# No battery clock on the board: fake-hwclock restores the saved time at boot (the stock image says 2025-05-28, which
# makes every 2026 certificate "not yet valid"). Start from the build time instead; the script then corrects it from HTTP.
date -u '+%Y-%m-%d %H:%M:%S' > "$MNT/etc/fake-hwclock.data"
[ "$(cut -c1-4 "$MNT/etc/fake-hwclock.data")" -ge 2026 ] || { echo "build host clock looks wrong: $(cat "$MNT/etc/fake-hwclock.data")"; exit 1; }
grep -q "fix_clock" "$MNT/usr/local/sbin/anpr-firstboot.sh" || { echo "first-boot script has no clock fix"; exit 1; }
bash -n "$MNT/usr/local/sbin/anpr-firstboot.sh" || { echo "first-boot script has a syntax error"; exit 1; }
echo "fake-hwclock start time: $(cat "$MNT/etc/fake-hwclock.data")"
install -m 644 "$PROJ/deploy/firstboot/anpr-firstboot.service" "$MNT/etc/systemd/system/anpr-firstboot.service"
ln -sf /etc/systemd/system/anpr-firstboot.service "$MNT/etc/systemd/system/multi-user.target.wants/anpr-firstboot.service"
if [ -n "$WIFI_SSID" ]; then
  echo "== write Wi-Fi config (values are never printed)"
  # the Zero 2W Wi-Fi chip is the Unisoc UWE5622: load its drivers explicitly (only the Bluetooth part loads by default)
  K=$(ls "$MNT/lib/modules")
  for m in uwe5622_bsp_sdio sprdwl_ng; do
    [ -n "$(find "$MNT/lib/modules/$K" -name "$m.ko*" | head -n 1)" ] || { echo "missing kernel module $m"; exit 1; }
  done
  printf 'uwe5622_bsp_sdio\nsprdwl_ng\n' > "$MNT/etc/modules-load.d/anpr-wifi.conf"
  chmod 644 "$MNT/etc/modules-load.d/anpr-wifi.conf"
  W_SSID="$WIFI_SSID" W_PASS="$WIFI_PASSWORD" W_OUT="$MNT/etc/netplan/20-anpr-wifi.yaml" python3 - <<'PYEOF'
import json, os
# JSON strings are valid YAML scalars, so any character in the SSID / password is quoted safely
ssid, pw, out = os.environ["W_SSID"], os.environ["W_PASS"], os.environ["W_OUT"]
text = (
    "network:\n"
    "  version: 2\n"
    "  renderer: networkd\n"
    "  wifis:\n"
    "    wlan0:\n"
    "      optional: true\n"
    "      dhcp4: true\n"
    '      regulatory-domain: "UA"\n'
    "      access-points:\n"
    f"        {json.dumps(ssid, ensure_ascii=False)}:\n"
    f"          password: {json.dumps(pw, ensure_ascii=False)}\n"
)
fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as f:
    f.write(text)
PYEOF
  chmod 600 "$MNT/etc/netplan/20-anpr-wifi.yaml"
  # read it back and compare with the .env values, without printing them
  W_SSID="$WIFI_SSID" W_PASS="$WIFI_PASSWORD" W_IN="$MNT/etc/netplan/20-anpr-wifi.yaml" python3 - <<'PYEOF'
import os, sys, yaml
d = yaml.safe_load(open(os.environ["W_IN"], encoding="utf-8"))
w = d["network"]["wifis"]["wlan0"]
ap = w["access-points"]
ok = list(ap.keys()) == [os.environ["W_SSID"]] and ap[os.environ["W_SSID"]]["password"] == os.environ["W_PASS"]
ok = ok and w["dhcp4"] is True and w["regulatory-domain"] == "UA"
print("wifi yaml read-back:", "OK" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
PYEOF
  echo "wifi file mode: $(stat -c %a "$MNT/etc/netplan/20-anpr-wifi.yaml"), modules: $(tr '\n' ' ' < "$MNT/etc/modules-load.d/anpr-wifi.conf")"
fi
grep -E "^(BOARD|VERSION|DISTRIBUTION_CODENAME)=" "$MNT/etc/armbian-release" || true

echo "== unmount and pack"
sync; umount "$MNT"; losetup -d "$LOOP"; trap - EXIT
xz -T0 -6 -c "$WORK/image.img" > "$OUT"
rm -f "$WORK/image.img"
ls -lh "$OUT"
sha256sum "$OUT" | tee "$OUT.sha256"
