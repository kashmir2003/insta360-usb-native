#!/bin/bash
# Grab ONE raw dual-fisheye frame (before stitching), for calibration.
# Stops the daemon (to free the USB device), grabs, restarts it. This is how you
# recalibrate the lens roll / mirror / fov for YOUR camera: grab a raw frame, then
# sweep roll/mirror/fov offline (see README) until each object appears exactly once.
#
#   sudo bash grab_raw.sh
#
PLIST=/Library/LaunchDaemons/com.example.insta360.plist
PY=/Library/Frameworks/Python.framework/Versions/3.13/bin/python3
DST=/usr/local/insta360
OUT=/tmp/insta_raw.jpg

echo "stopping the daemon (to free the USB device)…"
launchctl unload "$PLIST" 2>/dev/null
sleep 2

cd "$DST" || { echo "code dir $DST not found — run install_daemon.sh first"; exit 1; }
"$PY" - "$OUT" <<'PYEOF'
import sys, time, cv2, insta_usb_source
out = sys.argv[1]
src = insta_usb_source.Insta360UsbSource()
ok = False
for _ in range(150):                 # ~30 s max
    r, f = src.read()
    if r and f is not None:
        cv2.imwrite(out, f)
        print("RAW OK", f.shape, "->", out)
        ok = True
        break
    time.sleep(0.2)
if not ok:
    print("FAILED: no raw frame captured")
src.release()
PYEOF

sleep 1
echo "restarting the daemon…"
launchctl load -w "$PLIST"
ls -la "$OUT" 2>/dev/null && echo "=> raw frame ready: $OUT"
