# insta360-usb-native

**Capture the Insta360 ONE R's full 360° sphere over USB — no Insta app, no UVC webcam mode — on macOS, Windows, and Linux.**

This is the raw **dual-fisheye** stream, pulled straight off the camera over a
plain USB cable, stitched into a **full equirectangular sphere** (ground to
ceiling) in real time. No Insta360 Studio, no `Insta360 Link` webcam mode, no
cloud, no SDK approval. Just `pyusb` + `ffmpeg` + `opencv`.

> **Status — honest scope.** Tested and working on an **Insta360 ONE R**, on
> **macOS** (Apple Silicon), **Linux** (Raspberry Pi 4), and **Windows 11**
> (Python 3.13, RTX 4090 — software decode; NVDEC `h264_cuvid` available). The
> *method* generalizes to other Insta360 cameras and other OSes, but **the exact
> protocol (USB PID, endpoints, handshake bytes) is model-specific** — see
> [Adapting to another Insta360 model](#adapting-to-another-insta360-model).
> This is an independent reverse-engineering effort, not affiliated with Insta360.

> **Résumé (FR).** On récupère le flux **dual-fisheye brut** de l'Insta360 ONE R
> en **USB natif** (mode « Android », VID:PID `2e1a:0002`, endpoints Bulk) — le
> *même* protocole protobuf qu'en Wi-Fi, mais en filaire fiable — puis on le
> reprojette en **sphère équirectangulaire complète**. Sans l'app Insta360, sans
> mode webcam UVC, sans SDK. Le code Python est cross-platform ; seule l'étape de
> *binding du pilote USB* diffère selon l'OS (détacher le pilote CDC sur macOS/
> Linux, lier WinUSB avec Zadig sur Windows). Le reste du README est en anglais.

---

## Table of contents

- [Why this is hard](#why-this-is-hard)
- [What you get](#what-you-get)
- [The recipe, step by step](#the-recipe-step-by-step)
  - [1. Enumerate & find the video interface](#1-enumerate--find-the-video-interface)
  - [2. Detach the driver squatting the interface (per-OS)](#2-detach-the-driver-squatting-the-interface-per-os)
  - [3. clear_halt both endpoints](#3-clear_halt-both-endpoints)
  - [4. The handshake (robust, retried)](#4-the-handshake-robust-retried)
  - [5. Read bulk video & de-frame it](#5-read-bulk-video--de-frame-it)
  - [6. Decode H.264](#6-decode-h264)
  - [7. Dual-fisheye → equirectangular](#7-dual-fisheye--equirectangular)
  - [8. The watchdog](#8-the-watchdog)
- [Cross-platform notes](#cross-platform-notes)
  - [macOS](#macos)
  - [Windows](#windows)
  - [Linux](#linux)
- [Adapting to another Insta360 model](#adapting-to-another-insta360-model)
- [Setup & run](#setup--run)
- [Always-on daemon (macOS)](#always-on-daemon-macos)
- [Troubleshooting](#troubleshooting)
- [Files in this repo](#files-in-this-repo)
- [Publishing this](#publishing-this)
- [Credits & license](#credits--license)

---

## Why this is hard

The Insta360 ONE R is a 360° camera with two ~200° fisheye lenses back-to-back.
Getting its full sphere into your own software over USB is deceptively difficult:

- **There is no UVC webcam mode that gives you the sphere.** The ONE R *does*
  have a UVC "webcam" mode, but it only exposes a **cropped, already-processed
  strip** — not the two raw fisheye circles you need to reconstruct the full
  sphere. (Some later models and the "Link" line have richer UVC modes; the ONE R
  does not give you the sphere this way.)
- **Only the Insta360 app talks to the camera.** The full-quality preview/stream
  path is spoken by Insta360's own app and SDK. The **SDK is access-gated**
  (developer approval, license, platform-specific `.so`/`.dll` binaries), and even
  then targets a narrow set of platforms.
- **The USB protocol is undocumented.** There is essentially no public writeup of
  how to pull the raw stream off the wire yourself.
- **macOS actively fights you.** When the ONE R is put into its USB "Android"
  mode, macOS enumerates it as a **CDC composite device** and binds its own
  kernel drivers (`AppleUSBCDCCompositeDevice` + `AppleUserECM`) to the very
  interface that carries the video. Your `libusb` `claim_interface` then fails
  with **`[Errno 13] Access denied`** — the OS is holding the channel.

The key insight that makes this tractable:

> **The camera's preview protocol is transport-agnostic.** Over Wi-Fi the ONE R
> serves an RTMP-style stream (a small binary header + protobuf messages) on a TCP
> socket at `192.168.42.1:6666`. In USB "Android" mode, the camera exposes **Bulk
> IN/OUT endpoints and speaks the *exact same* protocol**. So if you can (a) grab
> the vendor USB interface and (b) replay the same handshake, you get the same raw
> dual-fisheye as Wi-Fi — but over a rock-solid wired link instead of a flaky Wi-Fi
> antenna.

Everything below is how to do (a) and (b) reliably.

## What you get

- `insta_usb_source.py` — the core USB capture class, `Insta360UsbSource`. Opens
  the device, does the whole handshake, reads and de-frames the bulk video, pipes
  it through `ffmpeg`, and hands you the latest BGR frame via `read()`. Self-heals
  via a supervisor + watchdog.
- `projection360.py` — dual-fisheye → equirectangular stitching. Precomputes
  `cv2.remap` tables once, then each frame is two remaps + a blend.
- `example_capture.py` — a ~150-line standalone script that wires those two
  together and either shows a live window or saves snapshots. The "hello world".
- `deploy/` — an always-on macOS root LaunchDaemon + install/calibration scripts.

The raw frame is a **1440×720 side-by-side dual-fisheye** (two 720×720 circles).
The stitched output is a **1920×960 equirectangular** (2:1) covering the whole
sphere.

## The recipe, step by step

All of this lives in `insta_usb_source.py`. The code has extensive inline comments
(each one earned by a bug). Here's the narrative.

### 1. Enumerate & find the video interface

The ONE R in USB "Android" mode is **`idVendor=0x2e1a, idProduct=0x0002`**. But do
**not** assume the video is on interface index 0. On Linux the vendor interface
happens to be interface 0; on macOS the CDC composite inserts *network* interfaces
first, so index 0 can be the ECM network side — and talking to it just times out.

Select the interface by its **vendor class `0xFF`** with **both a bulk IN and a
bulk OUT endpoint**:

```python
def _bulk_ep(itf, direction):
    return usb.util.find_descriptor(itf, custom_match=lambda e:
        usb.util.endpoint_direction(e.bEndpointAddress) == direction
        and usb.util.endpoint_type(e.bmAttributes) == usb.util.ENDPOINT_TYPE_BULK)

for itf in cfg:
    eo, ei = _bulk_ep(itf, usb.util.ENDPOINT_OUT), _bulk_ep(itf, usb.util.ENDPOINT_IN)
    if eo is not None and ei is not None and itf.bInterfaceClass == 0xFF:
        intf = itf
        break
```

On the ONE R this resolves to **bulk OUT `0x01`** and **bulk IN `0x81`**.

### 2. Detach the driver squatting the interface (per-OS)

This is the crux on macOS. `AppleUSBCDCCompositeDevice` is bound to the interface,
so any I/O is `[Errno 13] Access denied`. You must detach the kernel driver and
explicitly claim the interface **before any transfer**:

```python
intf_num = intf.bInterfaceNumber
try:
    dev.set_auto_detach_kernel_driver(True)   # not supported on macOS — harmless
except Exception:
    pass
for attempt in range(4):
    try:
        if dev.is_kernel_driver_active(intf_num):
            dev.detach_kernel_driver(intf_num)
    except Exception:
        pass
    try:
        usb.util.claim_interface(dev, intf_num)
        self._claimed_intf = intf_num          # remember it — MUST release at teardown
        break
    except Exception:
        time.sleep(0.5)
```

On Linux/Pi this is a harmless no-op (there is no kernel driver on the vendor
interface). On **Windows** you don't call `detach_kernel_driver` at all — instead
you bind **WinUSB** to the `0xFF` interface once with **Zadig**, and then the
claim just works (see [Windows](#windows)).

### 3. clear_halt both endpoints

After you rip the CDC driver off the interface on macOS, the endpoints are often
left **halted**, so your very first write times out with **`[Errno 60]`**. Reset
them (and re-select alt-setting 0):

```python
dev.set_interface_altsetting(interface=intf_num, alternate_setting=0)
for ep in (epo, epi):
    dev.clear_halt(ep.bEndpointAddress)
```

### 4. The handshake (robust, retried)

Three writes on the bulk OUT endpoint bring up the preview. The framing is a
little-endian `int32` length that **includes the 4-byte length field itself**:

```python
def _framed(payload):
    return struct.pack("<i", len(payload) + 4) + payload

SYNC      = b"\x06\x00\x00syNceNdinS"
KEEPALIVE = b"\x05\x00\x00"
# "start preview" @ RES_1440_720P30 — 28-byte protobuf message, already length-prefixed:
START_CMD = bytes.fromhex("1c00000004000001000200000080000010012080f702380940015022")

_write_robuste("SYNC",      _framed(SYNC))
_write_robuste("KEEPALIVE", _framed(KEEPALIVE))
_write_robuste("START",     START_CMD)     # already carries its own length header
```

The **robust** part matters. On macOS the CDC driver sometimes **re-halts** the
endpoint *between* your `clear_halt` and your write. Rather than tearing the whole
chain down (which "thrashes" and wedges the camera), just `clear_halt` and
**re-send the same packet, up to ~6 times**:

```python
def _write_robuste(name, pkt):
    for attempt in range(6):
        try:
            n = epo.write(pkt, timeout=4000)
            return
        except Exception:
            try:
                dev.clear_halt(epo.bEndpointAddress)
            except Exception:
                pass
            time.sleep(0.3)
    raise RuntimeError(f"handshake {name} failed (endpoint kept re-halting)")
```

This retry loop is exactly what turns "worked once by luck when I ran it by hand"
into "works reliably as a service". After the handshake, a background thread
re-sends `KEEPALIVE` every second.

### 5. Read bulk video & de-frame it

Read big chunks off the bulk IN endpoint and re-assemble the length-prefixed
frames. A **video** packet is identified by a `01 00 00` marker followed by a
12-byte header; the rest is raw H.264, which you feed to `ffmpeg`'s stdin:

```python
buf = bytearray()
while running:
    data = epi.read(65536, timeout=2000)     # a read timeout just means "nothing yet"
    buf += bytes(data)
    i = 0
    while len(buf) - i >= 4:
        ln = struct.unpack_from("<i", buf, i)[0]
        if ln < 4 or ln > 8_000_000:
            buf = bytearray(); break          # desync — resync cleanly
        if i + ln > len(buf):
            break                             # partial packet — wait for more
        payload = buf[i + 4:i + ln]
        if payload[:3] == b"\x01\x00\x00" and len(payload) > 12:
            ffmpeg.stdin.write(bytes(payload[12:]))   # strip the 12-byte header
        i += ln
    del buf[:i]
```

### 6. Decode H.264

`ffmpeg` reads raw H.264 on stdin and emits `rawvideo bgr24` on stdout, which we
reshape into a numpy frame. The decoder choice is **platform-aware**: on a
Raspberry Pi (Linux/ARM) software decode saturates the cores, so we try hardware
`h264_v4l2m2m` first and fall back to software; on macOS that decoder doesn't
exist (ffmpeg launches but produces 0 frames), so we force software decode, which
is plenty fast there.

```python
import platform
decoders = ([["-c:v", "h264_v4l2m2m"], []] if platform.system() == "Linux"
            else [[]])   # software everywhere else
# base flags: -fflags nobuffer -flags low_delay  (keep latency low)
```

On Windows with an NVIDIA GPU you can decode on the GPU by inserting
`["-c:v", "h264_cuvid"]` as the first option (see [Windows](#windows)).

### 7. Dual-fisheye → equirectangular

`projection360.py` turns the raw dual-fisheye into a full-sphere equirectangular.
The geometry is paid **once**: `build_equirect_maps()` precomputes `cv2.remap`
tables + per-pixel blend weights; every frame is then just two `cv2.remap` calls
and a weighted blend in `stitch_equirect()`.

The model: for each output pixel it computes a world ray `(x, y, z)` from
`(longitude, latitude)`, decides which lens sees it (front hemisphere `z>0` = lens
A, back `z<0` = lens B, related by a 180° rotation about the vertical axis), and
maps it back to a pixel in that lens's fisheye circle using the **equidistant**
fisheye model `r = f·θ`. Because the lenses are >180°, they overlap around the
`z=0 seam`, and that overlap is cross-faded so the seam disappears.

Because there is **no factory calibration**, every lens parameter is adjustable:
optical center, circle radius, real FOV, per-lens **roll**, and **mirror**. The
values below were derived for the ONE R by grabbing real frames and sweeping until
"the subject appears exactly once":

```python
LAYOUT  = "sidebyside"                                  # two circles left|right
FOV_DEG = 200.0                                         # real FOV ~200° (overlap)
LENS_A  = projection360.LensParams(roll_deg=90.0)       # camera rests on its side
LENS_B  = projection360.LensParams(roll_deg=-90.0)      # NO mirror — see below
maps    = projection360.build_equirect_maps(
              frame_w, frame_h, out_w=1920, out_h=960,
              layout=LAYOUT, fov_deg=FOV_DEG, lens_a=LENS_A, lens_b=LENS_B)
equirect = projection360.stitch_equirect(frame, maps)
```

**Why these exact values (hard-won):**
- **Roll +90 on both lenses:** the ONE R rests on its side, so without a 90° roll
  the whole scene comes out rotated 90° (horizon vertical).
- **Lens B `roll_deg=-90` and *no* mirror:** this was the subtle one. An earlier
  attempt used B *with* a horizontal mirror; that made any object sitting on a
  **side seam (±90°)** appear **twice and mirrored** — the back azimuth was flipped
  on the wrong side. `roll -90` without mirror places the back hemisphere on the
  correct side so each object appears **once**. (A poster on the *rear* wall at
  lon 180° is split across the two image edges — that's normal wraparound, not
  duplication.)
- **FOV 200:** the real field is a touch over 180°, and that small overlap gives a
  cleaner blend than assuming exactly 190–193°.

To recalibrate for *your* unit: grab a raw frame with `deploy/grab_raw.sh`, then
run `python3 projection360.py raw.jpg --roll-b <deg> [--mirror-b] --fov <deg>` and
sweep until the subject appears exactly once.

### 8. The watchdog

The stream can **silently freeze**: the camera stops sending video (leaves
preview, sleeps) *without raising any error*, so the read loop just keeps
re-serving the same stale frame forever. A watchdog thread times the last real
frame; if nothing new arrives for ~6 s it kills `ffmpeg`, which drops the read
loop, and the supervisor rebuilds the whole chain (which re-sends `START` and
restarts the preview). **This watchdog is what makes unplug/replug unnecessary.**

At teardown you **must** `release_interface` + `dispose_resources`, otherwise each
failed attempt leaves the interface claimed and the next retry cascades into
`Errno 13`.

## Cross-platform notes

**The protocol code is identical on every OS** — it's all `pyusb` / `libusb`. The
*only* thing that differs is **how you get permission to talk to the vendor
interface** (the driver-binding step) and, optionally, which hardware H.264
decoder you use.

### macOS

- Runs as-is with the `detach_kernel_driver` + `claim_interface` + `clear_halt`
  dance above.
- **Needs root** for the USB access (see [daemon](#always-on-daemon-macos)).
- `pyusb` doesn't search Homebrew paths, so the code points `libusb` explicitly at
  `/opt/homebrew/lib/libusb-1.0.dylib` (Apple Silicon) or
  `/usr/local/lib/libusb-1.0.dylib` (Intel) when the default backend isn't found.
- Software H.264 decode (the Pi's `h264_v4l2m2m` doesn't exist here).

### Windows

> ✅ **Confirmed on Windows 11** (Python 3.13, RTX 4090): full handshake, 1440×720
> dual-fisheye → 1920×960 equirect, 5/5 frames. Only one code-independent step is
> required (Zadig) plus the `libusb-package` pip install below.

- **`libusb` backend (do this first).** pyusb can't find libusb on Windows on its
  own → **`pip install libusb-package`**. The code auto-detects it (falls back to
  `libusb_package.find_library`). Without it you get `No backend available`.
- **Bind WinUSB with [Zadig](https://zadig.akeo.ie/)** — you do **not** call
  `detach_kernel_driver` on Windows; Zadig does the equivalent, once:
  1. Put the camera in USB "Android" mode and plug it in.
  2. Open Zadig → *Options → List All Devices*.
  3. Select the **Insta360** device (it may show as `Insta360 ONERS`, USB ID
     `2E1A:0002`) and its **vendor interface, class `0xFF`** (bulk endpoints
     `0x81`/`0x01`). On the ONE R this is the single vendor interface.
     ⚠️ **Pitfall:** don't grab an unrelated `USB Receiver` (e.g. a Logitech
     mouse dongle) — match the `2E1A` vendor ID.
  4. Choose the **WinUSB** driver → *Replace/Install Driver*.
- Run your Python from an **Administrator** shell.
- The log lines `auto-detach non supporté` / `detach échoué … Operation not
  supported` on Windows are **normal and cosmetic** — WinUSB already owns the
  interface, so there's nothing to detach.
- **Optional GPU decode:** on an NVIDIA box, decode H.264 on the GPU by making
  `["-c:v", "h264_cuvid"]` the first decoder option in `insta_usb_source.py`
  (NVDEC via ffmpeg's `cuvid`). Software decode is fine for stills; use NVDEC for
  smooth real-time. Falls back to software if unavailable.

> **Reverting Zadig:** binding WinUSB replaces whatever driver Windows used for
> that interface. To go back (e.g. to use the Insta360 app again), remove the
> WinUSB driver for that interface in Device Manager.

### Linux

- Runs as-is. `detach_kernel_driver` is a harmless no-op on the vendor interface.
- For non-root access, add a **udev rule** so your user can open the device:
  ```
  # /etc/udev/rules.d/99-insta360.rules
  SUBSYSTEM=="usb", ATTR{idVendor}=="2e1a", ATTR{idProduct}=="0002", MODE="0666"
  ```
  then `sudo udevadm control --reload-rules && sudo udevadm trigger`.
- On a Raspberry Pi, the code prefers hardware `h264_v4l2m2m` and falls back to
  software.

## Adapting to another Insta360 model

The **method** is portable; the **specifics are per-model**. To port it:

1. **Find the vendor interface.** Put the camera into its USB mode and enumerate
   with `pyusb` / `lsusb -v`. Note the **`idVendor:idProduct`** (the ONE R is
   `2e1a:0002` in Android mode) and the **`0xFF` (vendor-specific) interface** and
   its **bulk IN/OUT endpoint addresses**. The discovery-by-class code here already
   generalizes this part.
2. **Get the handshake bytes.** The `SYNC` / `KEEPALIVE` / `START_CMD` values are
   captured from the camera's own protocol. To derive them for another model,
   **sniff the USB traffic** while the official app connects:
   - **Windows:** [USBPcap](https://desowin.org/usbpcap/) + **Wireshark**.
   - **Linux:** `usbmon` + Wireshark.
   - **macOS:** the built-in `PacketLogger`/`XHC` USB logging, or sniff on another
     OS. You can also add logging around your own writes and diff against a working
     Wi-Fi session (same protocol).
   Replay the observed control/START messages; the framing convention (LE `int32`
   length including itself) is likely shared across models.
3. **Re-derive the fisheye calibration.** Layout (side-by-side vs stacked), circle
   radius/center, FOV, per-lens roll/mirror — all in `projection360.py`, all
   adjustable.

Rules of thumb:
- **ONE RS** is likely close to the ONE R (similar protocol family) — try the ONE
  R bytes first, then sniff if the START is rejected.
- **X-series (X2/X3/X4)** almost certainly need the protocol re-derived (different
  resolutions, possibly different message layout).
- **Newer models with a real UVC webcam mode that exposes the sphere** don't need
  any of this — just open them as a normal camera.

## Setup & run

**Prerequisites**

- Python 3.11–3.13
- `ffmpeg` on your `PATH`
- `libusb` 1.0
- The Python packages in `requirements.txt`

**Install (macOS, Homebrew)**

```bash
brew install ffmpeg libusb
python3 -m pip install -r requirements.txt
```

**Install (Debian/Ubuntu/Raspberry Pi)**

```bash
sudo apt update && sudo apt install -y ffmpeg libusb-1.0-0 python3-pip
python3 -m pip install -r requirements.txt
```

**Install (Windows)**

```powershell
winget install Gyan.FFmpeg          # or any ffmpeg build on PATH
py -m pip install -r requirements.txt
py -m pip install libusb-package     # provides libusb-1.0.dll
# then bind WinUSB to the 0xFF interface with Zadig (see Windows section)
```

**Put the camera in USB "Android" mode**

On the camera, enable the USB mode that presents as `2e1a:0002` (the mode the
Android app uses over cable), **not** the UVC webcam mode. Plug it into your
computer with a data-capable USB cable.

**Run the example**

```bash
# Live window (macOS/Linux need elevated USB access):
sudo python3 example_capture.py

# Headless: save 5 equirectangular PNGs and exit:
sudo python3 example_capture.py --save 5 --outdir out

# Save the raw dual-fisheye too (for calibration):
sudo python3 example_capture.py --save 5 --raw

# Just the raw dual-fisheye, no stitching:
sudo python3 example_capture.py --no-stitch
```

(On Windows, run from an Administrator PowerShell; `sudo` isn't needed once WinUSB
is bound.)

**Verify the stitching alone (no camera needed)**

```bash
python3 projection360.py            # synthetic round-trip self-test, writes proof PNGs
python3 projection360.py raw.jpg --roll-b -90 --fov 200 -o equirect.png
```

## Streaming to other apps (Spout / NDI / virtual camera)

`stream_out.py` takes the live equirect (or raw dual-fisheye) and pushes it to
other software in real time — so the Insta360 becomes a 360° source for VJ /
production / conferencing tools:

- **`--spout [NAME]`** — GPU-local share (the Windows equivalent of Syphon):
  Resolume, TouchDesigner, OBS (Spout plugin), MadMapper… (needs `pip install SpoutGL`)
- **`--ndi [NAME]`** — NDI over the network: OBS (obs-ndi), vMix, NDI Tools, and any
  machine on the LAN (Mac included). (needs `pip install cyndilib`)
- **`--vcam`** — virtual webcam for Zoom / Teams / the browser (needs the OBS Virtual
  Camera driver + `pip install pyvirtualcam`)
- **`--fisheye`** sends the raw dual-fisheye instead of the stitched sphere;
  **`--no-preview`** runs headless; **`--test`** uses an animated test pattern (validate
  the outputs without touching the USB).

```bash
python stream_out.py --ndi                 # NDI "Insta360" + local preview window
python stream_out.py --spout --fisheye     # Spout, raw dual-fisheye
python stream_out.py --ndi --spout --no-preview
```

Confirmed on Windows 11 emitting **Spout + NDI simultaneously at ~14 fps** (software
path). Install only the output libraries you actually use.

## Always-on daemon (macOS)

For a permanently-running capture (e.g. a fixed 360° camera), `deploy/` has a
root **LaunchDaemon**. Two macOS gotchas are baked in:

- **Root is required** for the USB access, so it's a `LaunchDaemon` (not a
  per-user `LaunchAgent`).
- **A daemon can't read external/removable volumes** (macOS TCC →
  "Operation not permitted"), and **`cp -R` from some volumes silently drops
  files**. So `install_daemon.sh` copies the code to the **internal** disk with
  `ditto` (robust) + `chmod -R a+rX` + a per-module presence check, and the plist
  supplies a full **`PATH`** so the daemon can find `ffmpeg`.

```bash
sudo bash deploy/install_daemon.sh /path/to/insta360-usb-native
tail -f /tmp/insta360.log
```

Edit `deploy/com.example.insta360.plist` to point at your Python and script/args,
then re-run the installer to resync. Grab a raw calibration frame anytime with
`sudo bash deploy/grab_raw.sh`.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `[Errno 13] Access denied` on claim | macOS CDC driver (or another process) holds the interface | Ensure `detach_kernel_driver` + `claim_interface` run; run as **root**; make sure a previous run released the interface (`release_interface` + `dispose_resources` at teardown). Windows: bind **WinUSB** with Zadig. |
| `[Errno 13]` cascading on every retry | Interface left claimed by a failed attempt | The teardown must `release_interface` + `dispose_resources`. Kill stray processes holding the device, replug if needed. |
| `[Errno 60]` timeout on first write | Endpoints halted after CDC detach, or CDC re-halted between clear and write | `clear_halt` both endpoints; the handshake retries with `clear_halt` up to ~6× per packet. |
| Stream freezes (same frame forever), no error | Camera left preview / slept | The watchdog kills ffmpeg after ~6 s and rebuilds the chain automatically. Manual kick: kill the process; a KeepAlive daemon relaunches it. |
| "ffmpeg introuvable" / ffmpeg not found | Daemon's minimal `PATH` lacks Homebrew/`/usr/local/bin` | Set `PATH` in the plist `EnvironmentVariables` (already done in the sample). |
| 0 frames, ffmpeg launched fine | Selected a hardware decoder that doesn't exist (e.g. `h264_v4l2m2m` on macOS) | Use software decode off the platform (already handled); on Windows GPU decode use `h264_cuvid` only if NVDEC is present. |
| Device not found (`2e1a:0002`) | Camera in the wrong USB mode | Switch it to USB "Android" mode (not UVC webcam), use a data cable. Re-enable the mode after any power cycle. |
| macOS: `libusb` backend is `None` | pyusb doesn't search Homebrew | The code points at `/opt/homebrew/lib/libusb-1.0.dylib` (ASi) or `/usr/local/lib/libusb-1.0.dylib` (Intel). Install via `brew install libusb`. |
| Windows: `No backend available` | pyusb can't find libusb-1.0.dll | `pip install libusb-package` (the code auto-detects it). |
| Windows: claim fails, no detach | No WinUSB driver on the interface | Run **Zadig**, *List All Devices*, select the `2E1A` device's `0xFF` interface, install **WinUSB**. Run Python as Administrator. |
| Windows: `auto-detach non supporté` / `detach échoué` in the log | Normal on Windows — WinUSB owns the interface, nothing to detach | Cosmetic; ignore. Capture proceeds. |
| macOS daemon: "Operation not permitted" reading code | Daemon can't read an external volume (TCC) | Keep the code on the internal disk (`install_daemon.sh` copies it to `/usr/local/insta360`). |
| Scene rotated 90° | Camera rests on its side; roll not applied | Lens A/B `roll_deg=90`/`-90` (already set in `example_capture.py`). |
| Subject appears twice / mirrored at a side seam | Wrong mirror/roll on lens B | Use lens B `roll_deg=-90` **without** mirror; sweep with `projection360.py raw.jpg --roll-b … [--mirror-b]`. |

## Files in this repo

```
insta360-usb-native/
├── README.md                       ← this file
├── LICENSE                         ← MIT
├── requirements.txt                ← pyusb / numpy / opencv-python
├── insta_usb_source.py             ← core USB capture (Insta360UsbSource)
├── projection360.py                ← dual-fisheye → equirectangular stitching
├── example_capture.py              ← minimal standalone demo (live / save)
├── stream_out.py                   ← push live sphere to Spout / NDI / virtual cam
└── deploy/
    ├── com.example.insta360.plist  ← always-on macOS root LaunchDaemon (sample)
    ├── install_daemon.sh           ← installs the daemon (internal-disk copy)
    └── grab_raw.sh                 ← grab one raw dual-fisheye for calibration
```

## Publishing this

This package is self-contained and safe to publish (MIT). Suggested repo name:
**`insta360-usb-native`** (or `insta360-oner-usb-sphere`).

```bash
cd insta360-usb-native
git init
git add .
git commit -m "Insta360 ONE R full 360° sphere over native USB (no app, no UVC)"

# then, e.g. with the GitHub CLI:
gh repo create insta360-usb-native --public --source=. --remote=origin --push
```

(These commands are for you to run — nothing here creates or pushes a repo for
you.)

## Credits & license

- Recipe, code, and calibration by **Sébastien**, 2026.
- Built on `pyusb` / `libusb`, `ffmpeg`, `numpy`, and `opencv`.
- Independent, unofficial reverse-engineering. Not affiliated with, authorized by,
  or endorsed by Insta360 / Arashi Vision. All trademarks belong to their owners.
- Licensed under the **MIT License** — see [`LICENSE`](./LICENSE).

**Honesty note:** tested and working on an Insta360 ONE R (macOS + Linux/Pi). The
method generalizes, but the USB PID, endpoints, and handshake bytes are
model-specific and may need to be re-sniffed for other cameras.
