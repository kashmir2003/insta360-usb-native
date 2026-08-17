#!/usr/bin/env python3
"""
example_capture.py — the "hello world" that proves the recipe end to end.

Opens the Insta360 ONE R over native USB (dual-fisheye), stitches each frame into
a full-sphere equirectangular image, and either displays a live window or saves N
snapshots to disk. No app, no UVC, no framework — just this file plus the two core
modules (insta_usb_source.py, projection360.py) sitting next to it.

USAGE
  # Live preview (needs a display; press 'q' or Esc to quit):
  sudo python3 example_capture.py

  # Headless: save 5 equirectangular PNGs to ./out and exit:
  sudo python3 example_capture.py --save 5 --outdir ./out

  # Also dump the RAW dual-fisheye frames (before stitching), for calibration:
  sudo python3 example_capture.py --save 5 --raw

  # Skip stitching entirely and just show/save the raw dual-fisheye:
  sudo python3 example_capture.py --no-stitch

WHY sudo?
  Talking to the USB device via libusb needs elevated privileges (see README:
  macOS wants root to detach the CDC driver; Linux needs a udev rule or root;
  Windows needs an admin shell after Zadig binds WinUSB).

CALIBRATION
  The lens roll / fov / layout below are the values derived for the Insta360
  ONE R (lens A roll +90, lens B roll -90 no mirror, fov 200, side-by-side).
  A different camera model needs its own values — see the README.
"""

import argparse
import os
import sys
import time

import cv2

import projection360
from insta_usb_source import Insta360UsbSource

# --- Insta360 ONE R equirectangular calibration (see README "How it works") ----
# The camera rests on its side, so both lenses need a 90 degree roll to level the
# horizon. FOV ~200 gives a small overlap for a clean blend at the seam.
LAYOUT = "sidebyside"
FOV_DEG = 200.0
OUT_W, OUT_H = 1920, 960
LENS_A = projection360.LensParams(roll_deg=90.0)
LENS_B = projection360.LensParams(roll_deg=-90.0)   # no mirror — see README


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", type=int, default=0, metavar="N",
                    help="save N snapshots then exit (headless). 0 = live window.")
    ap.add_argument("--outdir", default="out", help="directory for saved snapshots")
    ap.add_argument("--raw", action="store_true",
                    help="also save the raw dual-fisheye frame alongside the stitch")
    ap.add_argument("--no-stitch", action="store_true",
                    help="skip the equirect projection; use the raw dual-fisheye")
    ap.add_argument("--timeout", type=float, default=30.0,
                    help="seconds to wait for the first frame before giving up")
    args = ap.parse_args()

    print("[example] opening Insta360 ONE R over native USB…")
    print("[example] (this spins up a handshake + ffmpeg chain; first frame can "
          "take a few seconds)")
    src = Insta360UsbSource()

    maps = None            # built lazily once we know the real frame size
    saved = 0
    if args.save:
        os.makedirs(args.outdir, exist_ok=True)

    deadline = time.monotonic() + args.timeout
    got_first = False
    try:
        while True:
            ok, frame = src.read()
            if not ok or frame is None:
                if not got_first and time.monotonic() > deadline:
                    print(f"[example] no frame after {args.timeout:.0f}s — is the "
                          "camera in USB 'Android' mode and are you running as root? "
                          "See README troubleshooting.", file=sys.stderr)
                    return 2
                time.sleep(0.05)
                continue

            if not got_first:
                got_first = True
                h, w = frame.shape[:2]
                print(f"[example] first frame: {w}x{h} dual-fisheye ✓")

            if args.no_stitch:
                display = frame
            else:
                if maps is None:
                    # Build the remap tables once, from the real frame dimensions.
                    maps = projection360.build_equirect_maps(
                        frame.shape[1], frame.shape[0],
                        out_w=OUT_W, out_h=OUT_H, layout=LAYOUT,
                        fov_deg=FOV_DEG, lens_a=LENS_A, lens_b=LENS_B)
                    print(f"[example] equirect maps built "
                          f"({OUT_W}x{OUT_H}, uncovered px = "
                          f"{maps.meta['uncovered_pixels']})")
                display = projection360.stitch_equirect(frame, maps)

            if args.save:
                path = os.path.join(args.outdir, f"equirect_{saved:03d}.png")
                cv2.imwrite(path, display)
                if args.raw:
                    cv2.imwrite(os.path.join(args.outdir, f"rawfisheye_{saved:03d}.png"),
                                frame)
                saved += 1
                print(f"[example] saved {path}")
                if saved >= args.save:
                    print(f"[example] done — {saved} snapshot(s) in {args.outdir}/")
                    return 0
                time.sleep(0.3)     # let a fresh frame arrive between snapshots
            else:
                cv2.imshow("Insta360 ONE R — native USB (press q/Esc to quit)", display)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    return 0
    except KeyboardInterrupt:
        print("\n[example] interrupted")
        return 0
    finally:
        src.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
