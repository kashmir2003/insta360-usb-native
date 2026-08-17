#!/usr/bin/env python3
"""
Insta360 ONE R — native USB dual-fisheye capture source (no Insta app, no UVC).

English summary (full technical walkthrough in README.md):
  The camera's RTMP-style preview protocol (a 12-byte header + protobuf message)
  is TRANSPORT-AGNOSTIC. Over Wi-Fi it rides a TCP socket (192.168.42.1:6666);
  in USB "Android mode" the camera exposes Bulk endpoints and speaks the EXACT
  same protocol. So we get the same raw dual-fisheye as Wi-Fi, but over a stable
  wired link. `Insta360UsbSource` finds the vendor (0xFF) interface, detaches the
  macOS CDC driver, claims + clear_halts the bulk endpoints, sends the handshake
  (SYNC / KEEPALIVE / START), reads bulk packets, de-frames the H.264 video
  packets, pipes them through ffmpeg, and exposes the latest BGR frame via read().
  A watchdog restarts the whole chain if the stream silently freezes.

  Public API:
    src = Insta360UsbSource()          # spins up capture threads
    ok, frame = src.read()             # frame: HxWx3 BGR, 1440x720 dual-fisheye
    src.release()                      # tears everything down

  This module has NO third-party framework dependency: stdlib + numpy, plus lazy
  imports of `usb` (pyusb) and `platform`. It is a clean, standalone extract.

--- Notes d'origine (français) ---

Source caméra Insta360 en USB NATIF — dual-fisheye brut, en FILAIRE stable.

Découverte clé : le protocole RTMP de la caméra (protobuf + entête 12 octets)
est TRANSPORT-AGNOSTIQUE. En WiFi il passe sur un socket TCP (192.168.42.1:6666) ;
en USB « mode Android », la caméra expose des endpoints Bulk et parle EXACTEMENT
le même protocole. On récupère donc le même dual-fisheye qu'en WiFi, mais sans
l'antenne WiFi capricieuse — connexion filaire fiable.

Prérequis : caméra en mode USB « Android » (VID:PID 2e1a:0002, classe vendor,
endpoints Bulk in/out). PAS le mode webcam UVC (qui ne donne que la bande recadrée).

Chaîne : on envoie le handshake + la commande START sur le Bulk OUT, on lit les
paquets sur le Bulk IN, on isole les paquets vidéo (entête « 01 00 00 » + 12 o
d'entête) et on pousse le H.264 dans ffmpeg → frames BGR. read() rend la dernière.
"""

import struct
import subprocess
import threading
import time

import numpy as np

# Dual-fisheye côte à côte (confirmé par le probe : 1440×720, deux cercles 720²).
WIDTH, HEIGHT = 1440, 720
FRAME_BYTES = WIDTH * HEIGHT * 3

VID, PID = 0x2e1a, 0x0002

# Trames du protocole : <longueur int32 LE, entête incluse><payload>.
SYNC = b"\x06\x00\x00syNceNdinS"
KEEPALIVE = b"\x05\x00\x00"
# Commande « démarrer le preview » (RES_1440_720P30), capturée depuis la lib
# (28 octets : entête de longueur + message protobuf).
START_CMD = bytes.fromhex("1c00000004000001000200000080000010012080f702380940015022")


def _framed(payload):
    return struct.pack("<i", len(payload) + 4) + payload


class Insta360UsbSource:
    def __init__(self, vid=VID, pid=PID):
        self.vid, self.pid = vid, pid
        self.lock = threading.Lock()
        self.latest = None
        self.running = True
        self.ffmpeg = None
        self._wlock = threading.Lock()   # sérialise les écritures Bulk OUT
        self._start_time = time.time()
        self._dev = None                 # device USB courant (pour libérer au teardown)
        self._claimed_intf = None        # n° d'interface réclamée (à relâcher)
        self._last_frame_mono = time.monotonic()   # horodatage de la DERNIÈRE vraie frame
        threading.Thread(target=self._supervise, daemon=True).start()
        threading.Thread(target=self._watchdog, daemon=True).start()

    def _watchdog(self):
        """Relance la chaîne si le flux SE FIGE sans erreur : la caméra peut
        cesser d'envoyer de la vidéo (sort du mode preview, veille…) sans lever
        d'exception → la boucle re-sert la même vieille frame à l'infini. Ici, si
        aucune nouvelle frame depuis 6 s, on tue ffmpeg → le read loop sort →
        _supervise refait tout le handshake (qui renvoie START et relance le
        preview). C'est CE watchdog qui rend le débranchage/rebranchage inutile."""
        while self.running:
            time.sleep(2.0)
            if self.ffmpeg is not None and time.monotonic() - self._last_frame_mono > 6.0:
                print("[insta360-usb] flux figé (aucune frame depuis 6 s) — relance de la chaîne")
                self._teardown()   # coupe ffmpeg → le read loop s'arrête → _supervise relance

    # ---- supervision : remonte toute la chaîne si elle casse -----------

    def _supervise(self):
        while self.running:
            try:
                self._run_once()
            except Exception as exc:
                print(f"[insta360-usb] chaîne interrompue ({exc}) — reprise dans 3 s")
            self._teardown()
            if self.running:
                time.sleep(3)

    @staticmethod
    def _backend():
        """Backend libusb robuste : le défaut suffit sur le Pi (libusb système),
        mais sur macOS pyusb ne cherche PAS dans /opt/homebrew ni /usr/local — on
        pointe alors explicitement le dylib. None si vraiment introuvable."""
        import usb.backend.libusb1 as libusb1
        be = libusb1.get_backend()
        if be is not None:
            return be
        for p in ("/opt/homebrew/lib/libusb-1.0.dylib", "/usr/local/lib/libusb-1.0.dylib"):
            be = libusb1.get_backend(find_library=lambda _x, _p=p: _p)
            if be is not None:
                return be
        try:
            # Windows : la DLL libusb-1.0 n'est pas dans le PATH, elle vient du
            # paquet pip libusb-package (site-packages), que pyusb ne sait pas
            # trouver seul.
            import libusb_package
            be = libusb1.get_backend(find_library=libusb_package.find_library)
            if be is not None:
                return be
        except ImportError:
            pass
        return None

    def _run_once(self):
        import usb.core
        import usb.util
        dev = usb.core.find(idVendor=self.vid, idProduct=self.pid,
                            backend=self._backend())
        if dev is None:
            raise RuntimeError("caméra USB 2e1a:0002 introuvable (mode Android ?)")
        try:
            dev.set_configuration()
        except Exception:
            pass  # déjà configurée : peu importe
        self._dev = dev
        cfg = dev.get_active_configuration()

        # Trouver l'interface VIDÉO par sa CLASSE (vendeur 0xFF) + ses endpoints
        # bulk IN/OUT — PAS en supposant l'index 0. Sur le Pi l'interface vidéo
        # EST l'interface 0, mais sur Mac le composite CDC insère des interfaces
        # réseau : l'index 0 peut alors être la partie réseau (→ transferts qui
        # timeout, Errno 60). On sélectionne donc par la classe.
        def _bulk_ep(itf, direction):
            return usb.util.find_descriptor(
                itf, custom_match=lambda e:
                usb.util.endpoint_direction(e.bEndpointAddress) == direction
                and usb.util.endpoint_type(e.bmAttributes) == usb.util.ENDPOINT_TYPE_BULK)

        intf = None
        for itf in cfg:
            eo, ei = _bulk_ep(itf, usb.util.ENDPOINT_OUT), _bulk_ep(itf, usb.util.ENDPOINT_IN)
            if eo is not None and ei is not None and itf.bInterfaceClass == 0xFF:
                intf = itf
                break
        if intf is None:  # aucun vendeur : repli sur la 1re interface avec bulk IN+OUT
            for itf in cfg:
                if _bulk_ep(itf, usb.util.ENDPOINT_OUT) and _bulk_ep(itf, usb.util.ENDPOINT_IN):
                    intf = itf
                    break
        if intf is None:
            raise RuntimeError("aucune interface avec endpoints bulk IN+OUT")
        epo = _bulk_ep(intf, usb.util.ENDPOINT_OUT)
        epi = _bulk_ep(intf, usb.util.ENDPOINT_IN)
        print(f"[insta360-usb] interface vidéo n°{intf.bInterfaceNumber} "
              f"classe=0x{intf.bInterfaceClass:02x} "
              f"OUT=0x{epo.bEndpointAddress:02x} IN=0x{epi.bEndpointAddress:02x}")

        # --- macOS : DÉTACHER le pilote CDC accroché à l'interface 0 ---
        # macOS lie AppleUSBCDCCompositeDevice à l'interface 0 (le canal vidéo
        # bulk) → LIBUSB_ERROR_ACCESS (Errno 13) à la lecture, alors même que
        # nos écritures START passent par moments (« app is previewing »). On
        # tente donc de détacher ce pilote et de RÉCLAMER explicitement
        # l'interface avant toute I/O. Sur Linux/Pi c'est un no-op inoffensif
        # (aucun pilote noyau sur l'interface vendeur).
        intf_num = intf.bInterfaceNumber
        try:
            dev.set_auto_detach_kernel_driver(True)
        except Exception as exc:
            print(f"[insta360-usb] auto-detach non supporté ({exc})")
        claimed = False
        for attempt in range(4):
            try:
                if dev.is_kernel_driver_active(intf_num):
                    dev.detach_kernel_driver(intf_num)
                    print(f"[insta360-usb] pilote noyau détaché de l'interface {intf_num}")
            except Exception as exc:
                print(f"[insta360-usb] detach échoué (tentative {attempt+1}) : {exc}")
            try:
                usb.util.claim_interface(dev, intf_num)
                claimed = True
                self._claimed_intf = intf_num   # à relâcher au teardown (sinon Errno 13 en cascade)
                print(f"[insta360-usb] interface {intf_num} RÉCLAMÉE ✓")
                break
            except Exception as exc:
                print(f"[insta360-usb] claim échoué (tentative {attempt+1}) : {exc}")
                time.sleep(0.5)
        if not claimed:
            raise RuntimeError("impossible de réclamer l'interface (macOS tient le pilote CDC)")

        # Après avoir arraché le pilote CDC de macOS, les endpoints restent
        # souvent HALTÉS → la 1re écriture time out (Errno 60). On les remet à
        # zéro (clear_halt) et on (re)sélectionne l'alt-setting 0. Inoffensif
        # sur le Pi (endpoints déjà sains).
        try:
            dev.set_interface_altsetting(interface=intf_num, alternate_setting=0)
        except Exception as exc:
            print(f"[insta360-usb] altsetting ignoré ({exc})")
        for ep in (epo, epi):
            try:
                dev.clear_halt(ep.bEndpointAddress)
            except Exception as exc:
                print(f"[insta360-usb] clear_halt 0x{ep.bEndpointAddress:02x} : {exc}")
        print("[insta360-usb] endpoints remis à zéro (clear_halt)")

        # ffmpeg : H.264 brut sur stdin → rawvideo bgr24 sur stdout.
        # Choix du décodeur selon la PLATEFORME : sur le Pi (Linux ARM), le
        # décodage logiciel sature les cœurs → on veut le MATÉRIEL h264_v4l2m2m.
        # Sur macOS ce décodeur N'EXISTE PAS : Popen réussit quand même (ffmpeg
        # se lance) mais échoue à l'exécution → 0 frame. On force donc le
        # décodage LOGICIEL (repli auto []) sur Mac, largement assez rapide là-bas.
        import platform
        decoders = ([["-c:v", "h264_v4l2m2m"], []] if platform.system() == "Linux"
                    else [[]])
        base = ["ffmpeg", "-loglevel", "quiet", "-fflags", "nobuffer", "-flags", "low_delay"]
        tail = ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}", "pipe:1"]
        for dec in decoders:
            try:
                self.ffmpeg = subprocess.Popen(
                    base + dec + ["-f", "h264", "-i", "pipe:0"] + tail,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                break
            except Exception:
                self.ffmpeg = None
        if self.ffmpeg is None:
            raise RuntimeError("ffmpeg introuvable")
        threading.Thread(target=self._read_frames, daemon=True).start()

        # Handshake ROBUSTE. Le pilote CDC de macOS re-halte parfois l'endpoint
        # ENTRE notre clear_halt et notre écriture → Errno 60. Plutôt que de tout
        # reconstruire (ce qui « thrashe » et bloque la caméra), on clear_halt et
        # on RÉ-ÉCRIT le même paquet jusqu'à 6 fois. C'est ce qui rend le passage
        # fiable en service (vs le coup de chance en lancement manuel).
        def _write_robuste(name, pkt):
            for attempt in range(6):
                try:
                    with self._wlock:
                        n = epo.write(pkt, timeout=4000)
                    print(f"[insta360-usb] écrit {name} ({n} o) ✓")
                    return
                except Exception as exc:
                    print(f"[insta360-usb] {name} échec (essai {attempt+1}: {exc}) — clear_halt")
                    try:
                        dev.clear_halt(epo.bEndpointAddress)
                    except Exception:
                        pass
                    time.sleep(0.3)
            raise RuntimeError(f"handshake {name} impossible (endpoint re-halté en boucle)")

        _write_robuste("SYNC", _framed(SYNC))
        _write_robuste("KEEPALIVE", _framed(KEEPALIVE))
        _write_robuste("START", START_CMD)
        print("[insta360-usb] handshake ENVOYÉ — lecture du flux…")
        self._last_frame_mono = time.monotonic()   # on laisse au flux le temps de démarrer
        threading.Thread(target=self._keepalive, args=(epo,), daemon=True).start()

        # Lecture + désencapsulation des paquets vidéo.
        buf = bytearray()
        while self.running and self.ffmpeg is not None and self.ffmpeg.poll() is None:
            try:
                data = epi.read(65536, timeout=2000)
            except Exception:
                continue  # timeout de lecture : la caméra n'a rien à envoyer, on retente
            buf += bytes(data)
            i = 0
            while len(buf) - i >= 4:
                ln = struct.unpack_from("<i", buf, i)[0]
                if ln < 4 or ln > 8_000_000:
                    buf = bytearray()         # désync : on repart proprement
                    break
                if i + ln > len(buf):
                    break                     # paquet incomplet : on attend la suite
                payload = buf[i + 4:i + ln]
                # Paquet vidéo : « 01 00 00 » + 12 o d'entête, puis le H.264.
                if payload[:3] == b"\x01\x00\x00" and len(payload) > 12:
                    try:
                        self.ffmpeg.stdin.write(bytes(payload[12:]))
                    except (BrokenPipeError, ValueError):
                        pass
                i += ln
            del buf[:i]

    def _keepalive(self, epo):
        while self.running:
            try:
                with self._wlock:
                    epo.write(_framed(KEEPALIVE), timeout=1000)
            except Exception:
                return  # endpoint mort : le superviseur reconstruira
            time.sleep(1.0)

    def _read_frames(self):
        ff = self.ffmpeg
        while self.running and ff and ff.poll() is None:
            try:
                b = ff.stdout.read(FRAME_BYTES)
            except Exception:
                break
            if not b or len(b) < FRAME_BYTES:
                break
            frame = np.frombuffer(b, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
            with self.lock:
                self.latest = frame
            self._last_frame_mono = time.monotonic()   # signal de vie pour le watchdog

    def _teardown(self):
        try:
            if self.ffmpeg:
                if self.ffmpeg.stdin:
                    self.ffmpeg.stdin.close()
                self.ffmpeg.terminate()
        except Exception:
            pass
        self.ffmpeg = None
        # RELÂCHER l'interface + le device : sans ça, chaque essai raté laisse
        # l'interface réclamée → le suivant échoue en Errno 13 (cascade observée).
        import usb.util
        if self._dev is not None:
            if self._claimed_intf is not None:
                try:
                    usb.util.release_interface(self._dev, self._claimed_intf)
                except Exception:
                    pass
            try:
                usb.util.dispose_resources(self._dev)
            except Exception:
                pass
        self._claimed_intf = None
        self._dev = None

    # ---- interface source ---------------------------------------------

    def read(self):
        with self.lock:
            frame = self.latest
        if frame is None:
            return False, None
        return True, frame

    def release(self):
        self.running = False
        self._teardown()
