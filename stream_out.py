#!/usr/bin/env python3
"""
stream_out.py — visualise le flux Insta360 (équirect ou fisheye brut) et le
rediffuse vers d'autres applications.

Sorties combinables :
  --spout [NOM]   Partage GPU local (équivalent Windows de Syphon) :
                  Resolume, TouchDesigner, OBS (plugin Spout), MadMapper…
  --ndi [NOM]     Diffusion réseau NDI : OBS (obs-ndi), vMix, NDI Tools,
                  et n'importe quelle machine du LAN (le Mac inclus).
  --vcam          Caméra virtuelle (nécessite le driver OBS Virtual Camera) :
                  la caméra apparaît dans Zoom/Teams/navigateur.

Options :
  --fisheye       envoie le dual-fisheye BRUT (sans stitching) au lieu de l'équirect
  --no-preview    pas de fenêtre locale (headless)
  --test          mire de test animée à la place de la caméra (valide les sorties
                  sans toucher l'USB)

Exemples :
  python stream_out.py --ndi                    # NDI "Insta360" + fenêtre
  python stream_out.py --spout --fisheye        # Spout avec le brut
  python stream_out.py --ndi --spout --no-preview
Quitter : 'q'/Esc dans la fenêtre, sinon Ctrl-C.
"""

import argparse
import sys
import time

import cv2
import numpy as np

# Mêmes valeurs de calibration que example_capture.py (Insta360 ONE R)
LAYOUT = "sidebyside"
FOV_DEG = 200.0
OUT_W, OUT_H = 1920, 960
GL_RGBA = 0x1908  # constante OpenGL, évite la dépendance PyOpenGL


# --------------------------------------------------------------------------
# Sorties : chaque classe expose start(w, h, fps), send(frame_bgr), close().
# --------------------------------------------------------------------------

class SpoutOut:
    def __init__(self, name):
        self.name = name
        self.sender = None

    def start(self, w, h, fps):
        import SpoutGL
        self.sender = SpoutGL.SpoutSender()
        self.sender.setSenderName(self.name)
        print(f"[spout] émetteur '{self.name}' prêt ({w}x{h})")

    def send(self, bgr):
        rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
        h, w = rgba.shape[:2]
        self.sender.sendImage(rgba.tobytes(), w, h, GL_RGBA, False, 0)
        self.sender.setFrameSync(self.name)

    def close(self):
        if self.sender is not None:
            self.sender.releaseSender()


class NdiOut:
    def __init__(self, name):
        self.name = name
        self.sender = None
        self._size = None

    def start(self, w, h, fps):
        from fractions import Fraction
        from cyndilib.sender import Sender
        from cyndilib.video_frame import VideoSendFrame
        from cyndilib.wrapper.ndi_structs import FourCC
        self.sender = Sender(self.name)
        vf = VideoSendFrame()
        vf.set_resolution(w, h)
        vf.set_frame_rate(Fraction(int(round(fps)), 1))
        vf.set_fourcc(FourCC.BGRA)
        self.sender.set_video_frame(vf)
        self.sender.open()
        self._size = (w, h)
        print(f"[ndi] source NDI '{self.name}' publiée sur le réseau ({w}x{h})")

    def send(self, bgr):
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        self.sender.write_video_async(bgra.ravel())

    def close(self):
        if self.sender is not None:
            self.sender.close()


class VcamOut:
    def __init__(self):
        self.cam = None

    def start(self, w, h, fps):
        import pyvirtualcam
        self.cam = pyvirtualcam.Camera(width=w, height=h, fps=int(round(fps)),
                                       fmt=pyvirtualcam.PixelFormat.BGR)
        print(f"[vcam] caméra virtuelle '{self.cam.device}' ({w}x{h})")

    def send(self, bgr):
        self.cam.send(bgr)

    def close(self):
        if self.cam is not None:
            self.cam.close()


# --------------------------------------------------------------------------

class TestPattern:
    """Mire animée aux dimensions de l'équirect — pour valider les sorties."""

    def __init__(self, w=OUT_W, h=OUT_H):
        self.w, self.h = w, h
        self.t0 = time.monotonic()

    def read(self):
        t = time.monotonic() - self.t0
        x = np.linspace(0, 2 * np.pi, self.w, dtype=np.float32)
        y = np.linspace(0, np.pi, self.h, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        img = np.stack([
            127 + 127 * np.sin(xx * 3 + t * 2.0),
            127 + 127 * np.sin(yy * 5 - t * 1.3),
            127 + 127 * np.sin((xx + yy) * 2 + t * 0.7),
        ], axis=-1).astype(np.uint8)
        cv2.putText(img, f"TEST {t:5.1f}s", (40, self.h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        return True, img

    def release(self):
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spout", nargs="?", const="Insta360", default=None, metavar="NOM")
    ap.add_argument("--ndi", nargs="?", const="Insta360", default=None, metavar="NOM")
    ap.add_argument("--vcam", action="store_true")
    ap.add_argument("--fisheye", action="store_true",
                    help="dual-fisheye brut au lieu de l'équirect")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--fps", type=float, default=30.0,
                    help="cadence annoncée aux sorties (défaut 30)")
    ap.add_argument("--test", action="store_true",
                    help="mire animée à la place de la caméra")
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()

    outputs = []
    if args.spout:
        outputs.append(("spout", SpoutOut(args.spout)))
    if args.ndi:
        outputs.append(("ndi", NdiOut(args.ndi)))
    if args.vcam:
        outputs.append(("vcam", VcamOut()))
    if not outputs and args.no_preview:
        print("[stream] rien à faire : aucune sortie et pas de fenêtre.", file=sys.stderr)
        return 2

    if args.test:
        src = TestPattern()
        print("[stream] mode TEST (mire animée, caméra non utilisée)")
    else:
        import projection360
        from insta_usb_source import Insta360UsbSource
        src = Insta360UsbSource()
        print("[stream] ouverture de l'Insta360 en USB natif…")

    maps = None
    started = False
    n = 0
    t_fps = time.monotonic()
    deadline = time.monotonic() + args.timeout
    try:
        while True:
            ok, frame = src.read()
            if not ok or frame is None:
                if not started and time.monotonic() > deadline:
                    print(f"[stream] pas de frame après {args.timeout:.0f}s — "
                          "caméra branchée/allumée ? fenêtre d'aperçu encore ouverte "
                          "ailleurs ? (une seule app peut tenir l'USB)", file=sys.stderr)
                    return 2
                time.sleep(0.02)
                continue

            if not args.test and not args.fisheye:
                if maps is None:
                    import projection360
                    maps = projection360.build_equirect_maps(
                        frame.shape[1], frame.shape[0],
                        out_w=OUT_W, out_h=OUT_H, layout=LAYOUT,
                        fov_deg=FOV_DEG,
                        lens_a=projection360.LensParams(roll_deg=90.0),
                        lens_b=projection360.LensParams(roll_deg=-90.0))
                frame = projection360.stitch_equirect(frame, maps)

            if not started:
                started = True
                h, w = frame.shape[:2]
                mode = "fisheye brut" if args.fisheye else "équirect"
                print(f"[stream] flux {mode} {w}x{h} — démarrage des sorties…")
                for name, out in list(outputs):
                    try:
                        out.start(w, h, args.fps)
                    except Exception as exc:
                        print(f"[{name}] indisponible : {exc}", file=sys.stderr)
                        outputs.remove((name, out))

            for _, out in outputs:
                out.send(frame)

            n += 1
            if n % 120 == 0:
                now = time.monotonic()
                print(f"[stream] {120 / (now - t_fps):5.1f} fps — "
                      f"{', '.join(name for name, _ in outputs) or 'aperçu seul'}")
                t_fps = now

            if not args.no_preview:
                cv2.imshow("Insta360 stream_out (q/Esc pour quitter)", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    return 0
    except KeyboardInterrupt:
        print("\n[stream] interrompu")
        return 0
    finally:
        for _, out in outputs:
            try:
                out.close()
            except Exception:
                pass
        src.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
