#!/bin/bash
# Install the always-on Insta360 native-USB capture as a macOS root LaunchDaemon.
#
# Two macOS gotchas this script exists to handle:
#   1. A root LaunchDaemon CANNOT read an external / removable volume (macOS TCC ->
#      "Operation not permitted"). So the code is COPIED to the INTERNAL disk under
#      /usr/local/insta360 and the daemon runs from there. Re-run this to resync.
#   2. `cp -R` from some source volumes has been observed to SILENTLY drop a file
#      (leaving the daemon importing a stale/half tree). We use `ditto` (robust
#      macOS copy) + `chmod -R a+rX` + a per-module presence check instead.
#
# Usage:
#   sudo bash install_daemon.sh /path/to/insta360-usb-native
#
set -e

SRC="${1:-$(cd "$(dirname "$0")/.." && pwd)}"   # default: the package dir (parent of deploy/)
DST=/usr/local/insta360
PLIST_SRC="$SRC/deploy/com.example.insta360.plist"
PLIST_DST=/Library/LaunchDaemons/com.example.insta360.plist

if [ "$(id -u)" != "0" ]; then
  echo "Run me as root:  sudo bash install_daemon.sh $SRC" >&2
  exit 1
fi

echo "=== copying code to the internal disk ($DST) ==="
mkdir -p "$DST"
# Do NOT `rm -rf` first: an inherited flag/perm can make it fail "Permission denied"
# and delete only half. `ditto` overwrites in place, which is enough.
chflags -R nouchg "$DST" 2>/dev/null || true
ditto "$SRC" "$DST"
# Make everything readable by the root daemon (source may be mode 700).
chmod -R a+rX "$DST"

echo "=== verifying critical modules landed ==="
for f in example_capture.py insta_usb_source.py projection360.py; do
  [ -f "$DST/$f" ] && echo "  OK        $f" || { echo "  MISSING   $f"; exit 1; }
done

echo "=== installing the LaunchDaemon ==="
cp "$PLIST_DST" /tmp/insta360.plist.bak 2>/dev/null || true
cp "$PLIST_SRC" "$PLIST_DST"
chown root:wheel "$PLIST_DST"
chmod 644 "$PLIST_DST"
launchctl unload "$PLIST_DST" 2>/dev/null || true
launchctl load -w "$PLIST_DST"

echo "=== launchd status ==="
sleep 3
launchctl list | grep -i insta360 || echo "  (not listed yet)"
echo "=== last log lines ==="
tail -6 /tmp/insta360.log 2>/dev/null || echo "  (no log yet)"
echo
echo "Done. Edit paths/args in $PLIST_DST to taste, then re-run this script."
