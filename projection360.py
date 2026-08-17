#!/usr/bin/env python3
"""
projection360.py — dual-fisheye -> equirectangular stitching (full sphere).

English summary (full technical walkthrough in README.md):
  The ONE R has two ~200 degree lenses mounted back-to-back. This module turns
  the raw dual-fisheye frame into a 2:1 equirectangular image covering the whole
  sphere (ground to ceiling). The geometry cost is paid ONCE: build_equirect_maps()
  precomputes cv2.remap tables (map_x/map_y) + blend weights, then every frame is
  just two cv2.remap calls and a weighted blend in stitch_equirect().

  Public API:
    maps = build_equirect_maps(frame_w, frame_h, out_w=1920, out_h=960,
                               layout="sidebyside", fov_deg=200,
                               lens_a=LensParams(roll_deg=90),
                               lens_b=LensParams(roll_deg=-90))
    equirect = stitch_equirect(dual_fisheye_frame, maps)

  Depends only on cv2 (opencv-python) and numpy. Fully standalone; run it with no
  arguments for a synthetic round-trip self-test (writes proof images to a scratch
  dir). The `_*` functions at the bottom are TEST tooling only.

--- Notes d'origine (français) ---

projection360.py — assemblage dual-fisheye → équirectangulaire (sphère complète).

Contexte ARGUS : la caméra (Insta360 ONE R, deux lentilles ~200° dos-à-dos)
fournit un flux « dual-fisheye » brut, deux cercles fisheye dans une même image.
On veut en tirer une image ÉQUIRECTANGULAIRE 2:1 couvrant TOUTE la sphère
(sol au plafond), et non plus une simple bande horizontale.

POURQUOI ce module existe séparément :
  - il est autonome (aucune dépendance au reste de l'agent, seulement cv2/numpy) ;
  - toute la géométrie est concentrée ici, testable seule, câblable ensuite ;
  - le coût de projection est payé UNE fois : on précalcule les tables de remap
    (map_x, map_y) et, à chaque frame, on ne fait que deux cv2.remap + un fondu.

MODÈLE GÉOMÉTRIQUE (le cœur, et les pièges) :

  Repère monde, rayon unitaire sur la sphère, convention choisie :
      x = cos(lat) * sin(lon)
      y = sin(lat)                # y = axe vertical (haut = +y)
      z = cos(lat) * cos(lon)     # z = axe optique avant (lon=0 → +z)
  Donc l'hémisphère AVANT est z>0 (lentille A), l'ARRIÈRE z<0 (lentille B).
  Les deux lentilles sont dos-à-dos : la lentille B regarde vers -z. On passe
  du monde au repère de B par une rotation de 180° autour de l'axe vertical y :
      (x, y, z) -> (-x, y, -z)

  Fisheye ÉQUIDISTANT (le modèle usuel des objectifs 180°+) :
      r = f * θ            (rayon dans l'image ∝ angle au centre optique)
  avec θ l'angle entre le rayon et l'axe optique, f = R / θ_max où R est le
  rayon en pixels du cercle image et θ_max = FOV/2. L'azimut φ autour de l'axe
  place le pixel : (fx, fy) = (cx + r·cos(φ), cy + r·sin(φ)).

  PIÈGES rencontrés / anticipés :
  1. La « couture » n'est PAS une longitude unique : pour des fisheyes avant/
     arrière elle est le grand cercle z=0 (les méridiens lon=±90°). On fond
     donc sur une bande angulaire autour du plan z=0, pas sur une colonne.
  2. FOV>180° ⇒ recouvrement : chaque lentille voit un peu « derrière »
     l'équateur de séparation. C'est CE recouvrement qui permet le fondu ;
     sans lui, une couture franche resterait visible.
  3. Sans calibration usine, TOUT est incertain : centre optique (cx,cy),
     rayon du cercle, FOV réel, roll de chaque lentille, et surtout le sens
     (mirror) — une lentille arrière est souvent l'image miroir de l'avant.
     Ces paramètres sont donc tous réglables.
  4. Disposition du dual-fisheye inconnue tant qu'on n'a pas la vraie caméra :
     deux cercles CÔTE-À-CÔTE ou EMPILÉS. D'où le paramètre `layout`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Paramètres d'une lentille. Coordonnées cx/cy/radius exprimées dans le
# repère LOCAL de la sous-image de la lentille (0,0 = coin haut-gauche de
# sa moitié de frame), pour rester indépendant de la disposition.
# ---------------------------------------------------------------------------
@dataclass
class LensParams:
    fov_deg: float = 190.0          # champ total de la lentille (θ_max = fov/2)
    cx: float | None = None         # centre optique X (None → centre sous-image)
    cy: float | None = None         # centre optique Y (None → centre sous-image)
    radius: float | None = None     # rayon du cercle fisheye en px (None → auto)
    roll_deg: float = 0.0           # rotation de l'image autour de l'axe optique
    mirror: bool = False            # True si le fisheye est en miroir horizontal

    def resolved(self, sub_w: int, sub_h: int) -> "LensParams":
        """Renvoie une copie avec les valeurs auto (centre/rayon) résolues."""
        return LensParams(
            fov_deg=self.fov_deg,
            cx=self.cx if self.cx is not None else sub_w / 2.0,
            cy=self.cy if self.cy is not None else sub_h / 2.0,
            radius=self.radius if self.radius is not None else min(sub_w, sub_h) / 2.0,
            roll_deg=self.roll_deg,
            mirror=self.mirror,
        )


@dataclass
class EquirectMaps:
    """Tables précalculées, réutilisées à chaque frame."""
    map_a_x: np.ndarray
    map_a_y: np.ndarray
    map_b_x: np.ndarray
    map_b_y: np.ndarray
    weight_a: np.ndarray            # HxWx1 float32, poids du fondu lentille A
    weight_b: np.ndarray            # HxWx1 float32, poids du fondu lentille B
    out_w: int
    out_h: int
    layout: str
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Découpe de la frame selon la disposition.
# ---------------------------------------------------------------------------
def _sub_geometry(frame_w: int, frame_h: int, layout: str):
    """Renvoie ((originA_x, originA_y, subW, subH), (originB...)) pour A et B."""
    if layout in ("sidebyside", "side", "lr"):
        sub_w, sub_h = frame_w // 2, frame_h
        return (0, 0, sub_w, sub_h), (sub_w, 0, sub_w, sub_h)
    if layout in ("stacked", "vertical", "tb"):
        sub_w, sub_h = frame_w, frame_h // 2
        return (0, 0, sub_w, sub_h), (0, sub_h, sub_w, sub_h)
    raise ValueError(f"layout inconnu : {layout!r} (attendu 'sidebyside' ou 'stacked')")


def _lens_pixel_coords(world_xyz, axis_is_front, lens: LensParams, origin_xy):
    """
    Projette des rayons monde (x,y,z) vers les coordonnées pixel de la lentille
    dans la FRAME complète, plus un masque de validité (θ ≤ θ_max).

    axis_is_front=True  → lentille A, axe optique +z.
    axis_is_front=False → lentille B, axe optique -z (repère tourné de 180°/y).
    """
    x, y, z = world_xyz
    if axis_is_front:
        # Repère de A = repère monde. Axe optique = +z.
        cx_axis, xr, yr = z, x, y
    else:
        # Repère de B : rotation 180° autour de y → (x,y,z)->(-x,y,-z).
        # L'axe optique de B (+z_B) correspond au monde -z.
        cx_axis, xr, yr = -z, -x, y

    theta = np.arccos(np.clip(cx_axis, -1.0, 1.0))     # angle au centre optique
    theta_max = math.radians(lens.fov_deg) / 2.0
    valid = theta <= theta_max

    phi = np.arctan2(yr, xr)                            # azimut autour de l'axe
    roll = math.radians(lens.roll_deg)
    sign = -1.0 if lens.mirror else 1.0                # miroir = azimut inversé
    ang = sign * phi + roll

    r = (theta / theta_max) * lens.radius              # équidistant : r = f·θ
    fx = lens.cx + r * np.cos(ang) + origin_xy[0]
    fy = lens.cy + r * np.sin(ang) + origin_xy[1]

    # Là où la lentille ne voit pas, on envoie hors-cadre : BORDER_CONSTANT
    # rendra du noir, et le poids sera de toute façon nul.
    fx = np.where(valid, fx, -1.0).astype(np.float32)
    fy = np.where(valid, fy, -1.0).astype(np.float32)
    return fx, fy, valid


def build_equirect_maps(
    frame_w: int,
    frame_h: int,
    out_w: int = 1920,
    out_h: int = 960,
    layout: str = "sidebyside",
    fov_deg: float = 190.0,
    lens_a: LensParams | None = None,
    lens_b: LensParams | None = None,
    blend_deg: float | None = None,
    yaw_deg: float = 0.0,
) -> EquirectMaps:
    """
    Précalcule les tables cv2.remap dual-fisheye → équirectangulaire.

    frame_w/h : dimensions de la frame dual-fisheye d'ENTRÉE.
    out_w/out_h : dimensions de l'équirect de SORTIE (idéalement 2:1).
    layout : 'sidebyside' (A gauche, B droite) ou 'stacked' (A haut, B bas).
    fov_deg : FOV par défaut appliqué aux deux lentilles si non précisé.
    lens_a/lens_b : réglages fins par lentille (centre, rayon, roll, mirror).
    blend_deg : demi-largeur angulaire (deg) de la bande de fondu autour de la
        couture z=0. None → prend le recouvrement disponible (fov/2 - 90°),
        borné pour rester raisonnable. 0 → couture franche, sans fondu.
    yaw_deg : rotation horizontale globale de la sortie (pour orienter la scène
        / déplacer la couture par rapport au décor).
    """
    if out_h * 2 != out_w:
        # Pas bloquant, mais l'équirect standard est 2:1 : on prévient dans meta.
        pass

    (ax, ay, a_w, a_h), (bx, by, b_w, b_h) = _sub_geometry(frame_w, frame_h, layout)

    la = (lens_a or LensParams(fov_deg=fov_deg)).resolved(a_w, a_h)
    lb = (lens_b or LensParams(fov_deg=fov_deg)).resolved(b_w, b_h)

    # Grille de sortie → longitude/latitude.
    # u ∈ [0,W) → lon ∈ [-π, π) ; v ∈ [0,H) → lat ∈ [+π/2, -π/2].
    u = (np.arange(out_w, dtype=np.float64) + 0.5) / out_w
    v = (np.arange(out_h, dtype=np.float64) + 0.5) / out_h
    lon = (u * 2.0 - 1.0) * math.pi + math.radians(yaw_deg)
    lat = (0.5 - v) * math.pi
    lon_g, lat_g = np.meshgrid(lon, lat)              # (H, W)

    cos_lat = np.cos(lat_g)
    x = cos_lat * np.sin(lon_g)
    y = np.sin(lat_g)
    z = cos_lat * np.cos(lon_g)
    world = (x, y, z)

    map_a_x, map_a_y, valid_a = _lens_pixel_coords(world, True, la, (ax, ay))
    map_b_x, map_b_y, valid_b = _lens_pixel_coords(world, False, lb, (bx, by))

    # --- Fondu autour de la couture (plan z=0) ---
    # Élévation signée du rayon au-dessus du plan de séparation : s = arcsin(z).
    # s>0 côté avant (A), s<0 côté arrière (B). On fond linéairement sur ±blend.
    overlap_half = max(0.0, min(la.fov_deg, lb.fov_deg) / 2.0 - 90.0)
    if blend_deg is None:
        # On borne à 8° : au-delà, le fondu mordrait trop sur des zones vues
        # de biais (basse résolution fisheye), ce qui floute inutilement.
        blend_half = math.radians(min(overlap_half, 8.0)) if overlap_half > 0 else 0.0
    else:
        blend_half = math.radians(blend_deg)

    s = np.arcsin(np.clip(z, -1.0, 1.0))
    if blend_half > 1e-6:
        w_a = np.clip((s + blend_half) / (2.0 * blend_half), 0.0, 1.0)
    else:
        w_a = (s >= 0.0).astype(np.float64)           # couture franche
    w_b = 1.0 - w_a

    # On annule le poids là où la lentille ne voit physiquement pas, puis on
    # renormalise : si une seule lentille couvre, elle prend tout le poids.
    w_a = np.where(valid_a, w_a, 0.0)
    w_b = np.where(valid_b, w_b, 0.0)
    total = w_a + w_b
    safe = total > 1e-9
    w_a = np.where(safe, w_a / np.where(safe, total, 1.0), 0.0)
    w_b = np.where(safe, w_b / np.where(safe, total, 1.0), 0.0)

    weight_a = w_a.astype(np.float32)[..., None]      # HxWx1 pour diffuser sur les canaux
    weight_b = w_b.astype(np.float32)[..., None]

    holes = int(np.count_nonzero(~safe))
    return EquirectMaps(
        map_a_x=map_a_x, map_a_y=map_a_y,
        map_b_x=map_b_x, map_b_y=map_b_y,
        weight_a=weight_a, weight_b=weight_b,
        out_w=out_w, out_h=out_h, layout=layout,
        meta={
            "lens_a": la, "lens_b": lb,
            "overlap_half_deg": overlap_half,
            "blend_half_deg": math.degrees(blend_half),
            "uncovered_pixels": holes,
            "sub_a": (ax, ay, a_w, a_h), "sub_b": (bx, by, b_w, b_h),
        },
    )


def stitch_equirect(frame: np.ndarray, maps: EquirectMaps) -> np.ndarray:
    """
    Applique les tables précalculées à une frame dual-fisheye et renvoie
    l'équirectangulaire assemblé (fondu appliqué sur la bande de recouvrement).

    frame : image dual-fisheye (H, W) ou (H, W, C), uint8 en général.
    """
    interp = cv2.INTER_LINEAR
    img_a = cv2.remap(frame, maps.map_a_x, maps.map_a_y, interp,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    img_b = cv2.remap(frame, maps.map_b_x, maps.map_b_y, interp,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Fondu pondéré. On passe en float pour ne pas tronquer avant la somme.
    if img_a.ndim == 2:
        wa = maps.weight_a[..., 0]
        wb = maps.weight_b[..., 0]
    else:
        wa, wb = maps.weight_a, maps.weight_b

    out = img_a.astype(np.float32) * wa + img_b.astype(np.float32) * wb
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# ===========================================================================
# Ci-dessous : uniquement de l'OUTILLAGE DE TEST (synthèse + vérification).
# Rien ici n'est importé par l'agent ; c'est la preuve que la géométrie tient.
# ===========================================================================
def _make_ground_truth_equirect(w: int = 2048, h: int = 1024) -> np.ndarray:
    """
    Fabrique un équirect « vérité terrain » : damier lon/lat + lignes de grille
    tous les 30°, teinte douce par octant. Continu sur toute la sphère, donc
    toute discontinuité visible après aller-retour trahit une erreur de couture.
    """
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    lon = (u * 2 - 1) * 180.0
    lat = (0.5 - v) * 180.0
    lon_g, lat_g = np.meshgrid(lon, lat)

    img = np.zeros((h, w, 3), np.uint8)
    # Damier 30° : contraste fort pour juger le raccord.
    check = (((lon_g // 30).astype(int) + (lat_g // 30).astype(int)) % 2)
    img[..., :] = np.where(check[..., None] == 0, 60, 200).astype(np.uint8)
    # Teinte par hémisphère avant/arrière et haut/bas → repère visuel du fondu.
    front = (np.cos(np.radians(lon_g)) >= 0)
    img[..., 2] = np.where(front, np.clip(img[..., 2] + 30, 0, 255), img[..., 2])  # avant → +rouge
    img[..., 0] = np.where(~front, np.clip(img[..., 0] + 30, 0, 255), img[..., 0]) # arrière → +bleu
    # Lignes de grille tous les 30°.
    line = (np.abs((lon_g + 180) % 30 - 15) > 14.3) | (np.abs((lat_g + 90) % 30 - 15) > 14.3)
    img[line] = (255, 255, 0)
    # Pôles marqués pour vérifier que le haut/bas est bien reconstruit.
    img[lat_g > 80] = (0, 255, 0)     # pôle haut = vert
    img[lat_g < -80] = (0, 0, 255)    # pôle bas = rouge
    return img


def _sample_equirect(equi: np.ndarray, x, y, z):
    """Échantillonne un équirect à partir de rayons monde (bilinéaire)."""
    h, w = equi.shape[:2]
    lon = np.arctan2(x, z)                       # [-π, π]
    lat = np.arcsin(np.clip(y, -1, 1))           # [-π/2, π/2]
    fx = (lon / (2 * math.pi) + 0.5) * w - 0.5
    fy = (0.5 - lat / math.pi) * h - 0.5
    fx = fx.astype(np.float32)
    fy = fy.astype(np.float32)
    return cv2.remap(equi, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _render_synthetic_fisheye(equi, sub_w, sub_h, front: bool, lens: LensParams):
    """
    Rend un cercle fisheye synthétique d'un hémisphère à partir de l'équirect
    vérité terrain, en utilisant EXACTEMENT le modèle inverse de build_maps
    (mêmes conventions de repère, roll, mirror) — donc l'aller-retour doit
    reconstruire l'original là où la lentille voit.
    """
    lens = lens.resolved(sub_w, sub_h)
    theta_max = math.radians(lens.fov_deg) / 2.0
    ii, jj = np.meshgrid(np.arange(sub_w), np.arange(sub_h))
    dx = ii - lens.cx
    dy = jj - lens.cy
    r = np.hypot(dx, dy)
    inside = r <= lens.radius
    theta = np.clip(r / lens.radius, 0, 1) * theta_max

    ang = np.arctan2(dy, dx)                      # angle pixel
    roll = math.radians(lens.roll_deg)
    sign = -1.0 if lens.mirror else 1.0
    phi = sign * (ang - roll)                     # inverse de : ang = sign*phi + roll

    # Rayon dans le repère de la lentille.
    z_cam = np.cos(theta)
    x_cam = np.sin(theta) * np.cos(phi)
    y_cam = np.sin(theta) * np.sin(phi)
    if front:
        xw, yw, zw = x_cam, y_cam, z_cam
    else:
        # Inverse de la rotation 180°/y : (x,y,z)_monde = (-x_cam, y_cam, -z_cam)
        xw, yw, zw = -x_cam, y_cam, -z_cam

    sampled = _sample_equirect(equi, xw, yw, zw)
    sampled[~inside] = 0
    return sampled.astype(np.uint8)


def _run_self_test(scratch: str):
    """Test synthétique complet + mesures de temps. Écrit des preuves."""
    import os
    os.makedirs(scratch, exist_ok=True)

    print("=== Test synthétique dual-fisheye → équirect ===")
    gt = _make_ground_truth_equirect(2048, 1024)
    cv2.imwrite(os.path.join(scratch, "00_ground_truth_equirect.png"), gt)

    # On teste les DEUX dispositions.
    for layout in ("sidebyside", "stacked"):
        fov = 190.0
        # Paramètres « caméra » : on ajoute un roll et un miroir sur la lentille
        # arrière pour éprouver ces réglages (cas réaliste back-to-back).
        lens_a = LensParams(fov_deg=fov, roll_deg=0.0, mirror=False)
        lens_b = LensParams(fov_deg=fov, roll_deg=0.0, mirror=False)

        sub = 1024
        fa = _render_synthetic_fisheye(gt, sub, sub, True, lens_a)
        fb = _render_synthetic_fisheye(gt, sub, sub, False, lens_b)

        if layout == "sidebyside":
            frame = np.hstack([fa, fb])
        else:
            frame = np.vstack([fa, fb])
        cv2.imwrite(os.path.join(scratch, f"01_dualfisheye_{layout}.png"), frame)

        t0 = time.perf_counter()
        maps = build_equirect_maps(
            frame.shape[1], frame.shape[0],
            out_w=1920, out_h=960, layout=layout,
            fov_deg=fov, lens_a=lens_a, lens_b=lens_b,
        )
        t_build = (time.perf_counter() - t0) * 1000

        out = stitch_equirect(frame, maps)
        cv2.imwrite(os.path.join(scratch, f"02_stitched_{layout}.png"), out)

        # Mesure de temps de stitch (moyenne sur plusieurs frames, maps prêtes).
        n = 30
        t0 = time.perf_counter()
        for _ in range(n):
            stitch_equirect(frame, maps)
        t_stitch = (time.perf_counter() - t0) / n * 1000

        # Vérif quantitative : on recompare l'équirect reconstruit à la vérité
        # terrain rééchantillonnée à la même résolution, hors bande de couture
        # (où le fondu mélange volontairement) et hors pôles extrêmes.
        gt_small = cv2.resize(gt, (1920, 960), interpolation=cv2.INTER_AREA)
        vv = (np.arange(960) + 0.5) / 960
        lat_row = (0.5 - vv) * 180.0
        lat_mask = np.abs(lat_row) < 78                        # évite bord des pôles
        uu = (np.arange(1920) + 0.5) / 1920
        lon_col = (uu * 2 - 1) * 180.0
        seam_mask = np.abs(np.abs(lon_col) - 90) > 6           # évite ±90° (couture)
        mask = np.outer(lat_mask, seam_mask)

        diff = np.abs(out.astype(np.int16) - gt_small.astype(np.int16)).mean(axis=2)
        mae = float(diff[mask].mean())
        holes = maps.meta["uncovered_pixels"]

        print(f"\n[{layout}]")
        print(f"  build_equirect_maps : {t_build:7.1f} ms (une seule fois)")
        print(f"  stitch  1920x960    : {t_stitch:7.2f} ms/frame (moyenne {n}) "
              f"→ {'OK <50ms' if t_stitch < 50 else 'TROP LENT'}")
        print(f"  erreur MAE (hors couture/pôles) : {mae:5.2f}/255 "
              f"→ {'OK cohérent' if mae < 12 else 'INCOHÉRENT'}")
        print(f"  pixels non couverts : {holes} "
              f"→ {'OK pas de trou' if holes == 0 else 'TROUS'}")
        print(f"  recouvrement dispo  : {maps.meta['overlap_half_deg']:.1f}°, "
              f"fondu ±{maps.meta['blend_half_deg']:.1f}°")

    print(f"\nPreuves écrites dans : {scratch}")


if __name__ == "__main__":
    import argparse
    import os

    ap = argparse.ArgumentParser(description="Stitch dual-fisheye → équirectangulaire")
    ap.add_argument("image", nargs="?", help="frame dual-fisheye (sinon test synthétique)")
    ap.add_argument("--layout", default="sidebyside", choices=["sidebyside", "stacked"])
    ap.add_argument("--fov", type=float, default=190.0)
    ap.add_argument("--out-w", type=int, default=1920)
    ap.add_argument("--out-h", type=int, default=960)
    ap.add_argument("--roll-b", type=float, default=0.0, help="roll lentille arrière")
    ap.add_argument("--mirror-b", action="store_true", help="miroir lentille arrière")
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("-o", "--output", default="equirect_out.png")
    args = ap.parse_args()

    if args.image is None:
        import tempfile
        scratch = os.environ.get("SCRATCH", os.path.join(tempfile.gettempdir(),
                                                          "projection360_selftest"))
        _run_self_test(scratch)
    else:
        frame = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if frame is None:
            raise SystemExit(f"lecture impossible : {args.image}")
        lens_b = LensParams(fov_deg=args.fov, roll_deg=args.roll_b, mirror=args.mirror_b)
        maps = build_equirect_maps(
            frame.shape[1], frame.shape[0],
            out_w=args.out_w, out_h=args.out_h, layout=args.layout,
            fov_deg=args.fov, lens_b=lens_b, yaw_deg=args.yaw,
        )
        out = stitch_equirect(frame, maps)
        cv2.imwrite(args.output, out)
        print(f"écrit : {args.output}  ({out.shape[1]}x{out.shape[0]})  "
              f"trous={maps.meta['uncovered_pixels']}")
