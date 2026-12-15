# -*- coding: utf-8 -*-
r"""
Stage 4 (Plan A): Orthographic Barycentric UV Baker for 100% Pure-KKS Head Meshes.
Bakes onto `liangzai_solved_head_v18.npz` (zero vertex warp):
  1) `v18_iris_L.png` & `v18_iris_R.png` (split L/R iris, zero mirror offset)
  2) `v18_eyeline_up.png` (smooth upper lash + cat-eye wing)
  3) `v18_eyeline_low.png` (clean analytical C2 waterline/lash, zero speckles)
  4) `v18_eyebrow.png` (soft golden-camel brow)
  5) `v18_face_albedo.png` (calibrated Endfield skin + blush + double-eyelid crease +
     nose dot + single smile lip aligned directly onto the physical 3D mouth slit!)
"""
import os
import json
import math
import time
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, binary_dilation
from collections import Counter

t0 = time.time()

P_BALD     = os.path.expandvars(r"${KKS_REF_DIR}\头的素模型.jpeg")
TRUTH_JSON = r"work\kk_extracted\v9_truth_curves.json"
MASKS_NPZ  = r"work\kk_extracted\v9_truth_masks.npz"
PARAMS_JS  = os.path.expandvars(r"${KKS_MODEL_DIR}\liangzai_kk_face_params_v18.json")
SOLVED_NPZ = r"work\kk_extracted\liangzai_solved_head_v18.npz"
KKS_TEX    = os.path.abspath(r"work\kk_extracted\tex")
OUT_DIR    = os.path.expandvars(r"${KKS_MODEL_DIR}\endfield_renders\v18_textures")
os.makedirs(OUT_DIR, exist_ok=True)

with open(TRUTH_JSON, "r", encoding="utf-8") as f:
    TRUTH = json.load(f)
with open(PARAMS_JS, "r", encoding="utf-8") as f:
    PARAMS = json.load(f)

SOLVED = np.load(SOLVED_NPZ, allow_pickle=True)
MASKS  = np.load(MASKS_NPZ)
CAM    = PARAMS["bald_overlay_camera"]
PPM    = float(CAM["ppm_orig"])
REF_XC = float(CAM["ref_xc_orig"])
ZC     = float(CAM["center_z_m"])
CY     = float(CAM["crop_cy_orig"])

CURVES = TRUTH["curves"]
EYE_DX = np.array(CURVES["sclera_dx"], dtype=np.float64)
EYE_YT = np.array(CURVES["sclera_yt"], dtype=np.float64)
EYE_YB = np.array(CURVES["sclera_yb"], dtype=np.float64)
CR_DX  = np.array(CURVES["crease_dx"], dtype=np.float64)
CR_Y   = np.array(CURVES["crease_y"],  dtype=np.float64)
MO_DX  = np.array(CURVES["mouth_dx"],  dtype=np.float64)
MO_Y   = np.array(CURVES["mouth_y"],   dtype=np.float64)

img_bgr = cv2.imdecode(np.fromfile(P_BALD, dtype=np.uint8), cv2.IMREAD_COLOR)
img_rgb = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
H_b, W_b = img_rgb.shape[:2]

xs_mir = (2.0 * REF_XC - np.arange(W_b, dtype=np.float32))[None, :].repeat(H_b, axis=0)
ys_id  = np.arange(H_b, dtype=np.float32)[:, None].repeat(W_b, axis=1)
img_rgb_flip = cv2.remap(img_rgb, xs_mir, ys_id, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
img_sym = 0.5 * (img_rgb + img_rgb_flip)


def sym_mask(m_u8):
    mf = m_u8.astype(np.float32) / 255.0
    mf_flip = cv2.remap(mf, xs_mir, ys_id, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return np.clip(0.5 * (mf + mf_flip), 0.0, 1.0)


M_LASH_UP = sym_mask(MASKS["lash_up_full"])
M_BROW    = sym_mask(MASKS["brow_full"])


def bl_to_ref_px(v):
    px = REF_XC + v[:, 0] * PPM
    py = CY - (v[:, 2] - ZC) * PPM
    return px, py


def rasterize_uv_to_ref_px(verts_bl, uv0, tris, size, tri_mask=None, front_only=True):
    px_v, py_v = bl_to_ref_px(verts_bl)
    y_depth = verts_bl[:, 1]

    px_map = np.zeros((size, size), dtype=np.float32)
    py_map = np.zeros((size, size), dtype=np.float32)
    depth_map = np.full((size, size), 1e9, dtype=np.float32)
    valid = np.zeros((size, size), dtype=bool)

    ux = uv0[:, 0] * (size - 1.0)
    vy = (1.0 - uv0[:, 1]) * (size - 1.0)

    sel_tris = tris if tri_mask is None else tris[tri_mask]
    for a, b, c in sel_tris:
        if front_only and (y_depth[a] > 0.015 and y_depth[b] > 0.015 and y_depth[c] > 0.015):
            continue
        x0, y0 = ux[a], vy[a]
        x1, y1 = ux[b], vy[b]
        x2, y2 = ux[c], vy[c]

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue
        inv_d = 1.0 / denom

        min_x = max(0, int(math.floor(min(x0, x1, x2))) - 1)
        max_x = min(size - 1, int(math.ceil(max(x0, x1, x2))) + 1)
        min_y = max(0, int(math.floor(min(y0, y1, y2))) - 1)
        max_y = min(size - 1, int(math.ceil(max(y0, y1, y2))) + 1)
        if max_x < min_x or max_y < min_y:
            continue

        gx, gy = np.meshgrid(np.arange(min_x, max_x + 1, dtype=np.float64),
                             np.arange(min_y, max_y + 1, dtype=np.float64))
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_d
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_d
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -0.015) & (w1 >= -0.015) & (w2 >= -0.015)
        if not np.any(inside):
            continue

        d_sub = w0 * y_depth[a] + w1 * y_depth[b] + w2 * y_depth[c]
        sub_depth = depth_map[min_y:max_y + 1, min_x:max_x + 1]
        upd = inside & (d_sub < sub_depth)
        if not np.any(upd):
            continue

        px_sub = w0 * px_v[a] + w1 * px_v[b] + w2 * px_v[c]
        py_sub = w0 * py_v[a] + w1 * py_v[b] + w2 * py_v[c]

        sub_px = px_map[min_y:max_y + 1, min_x:max_x + 1]
        sub_py = py_map[min_y:max_y + 1, min_x:max_x + 1]
        sub_v  = valid[min_y:max_y + 1, min_x:max_x + 1]

        sub_px[upd] = px_sub[upd].astype(np.float32)
        sub_py[upd] = py_sub[upd].astype(np.float32)
        sub_depth[upd] = d_sub[upd].astype(np.float32)
        sub_v[upd] = True

    if np.any(valid) and not np.all(valid):
        cur_v = valid.copy()
        for _ in range(6):
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                sh_v = np.roll(np.roll(cur_v, dy, axis=0), dx, axis=1)
                fill = (~cur_v) & sh_v
                if np.any(fill):
                    px_map[fill] = np.roll(np.roll(px_map, dy, axis=0), dx, axis=1)[fill]
                    py_map[fill] = np.roll(np.roll(py_map, dy, axis=0), dx, axis=1)[fill]
                    cur_v[fill] = True
    return px_map, py_map, valid


def sample_image_at_ref_px(src_img, px_map, py_map):
    return cv2.remap(src_img, px_map.astype(np.float32), py_map.astype(np.float32), interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ======================== 1. SPLIT L/R IRIS TEXTURES ========================
print("[1/5] Baking v18_iris_L.png & v18_iris_R.png...")
IRIS_CX_DX = float(TRUTH["iris_cx_dx"])
IRIS_CY    = float(TRUTH["iris_cy"])
IRIS_RX    = float(TRUTH["iris_rx"])
IRIS_RY    = float(TRUTH["iris_ry"])

for side_tag, comp_nm, raw_fn in [("L", "o_iris_L", "iris_L"), ("R", "o_iris_R", "iris_R")]:
    raw = np.load(rf"work\kk_extracted\{raw_fn}.npz")
    v_bl = SOLVED[f"{comp_nm}__verts"].astype(np.float64)
    uv0  = raw["uv0"].astype(np.float64)
    tris = raw["tris"].astype(np.int32)

    S = 1024
    px_m, py_m, vld = rasterize_uv_to_ref_px(v_bl, uv0, tris, S, front_only=False)
    sampled = sample_image_at_ref_px(img_sym, px_m, py_m)

    cx_side = REF_XC + IRIS_CX_DX if side_tag == "L" else REF_XC - IRIS_CX_DX
    r_ell = np.sqrt(((px_m - cx_side) / (IRIS_RX * 1.03)) ** 2 + ((py_m - IRIS_CY) / (IRIS_RY * 1.03)) ** 2)
    scl_blend = np.clip((r_ell - 0.98) / 0.08, 0.0, 1.0)
    y_scl_top = np.interp(np.abs(px_m - REF_XC), EYE_DX, EYE_YT)
    top_sh = np.clip((py_m - y_scl_top) / 22.0, 0.0, 1.0)
    scl_col = np.zeros((S, S, 3), dtype=np.float32)
    scl_col[:, :, 0] = 0.86 + 0.12 * top_sh
    scl_col[:, :, 1] = 0.87 + 0.11 * top_sh
    scl_col[:, :, 2] = 0.90 + 0.08 * top_sh

    col_out = sampled * (1.0 - scl_blend[:, :, None]) + scl_col * scl_blend[:, :, None]
    col_out[~binary_dilation(vld, iterations=6)] = np.array([0.96, 0.96, 0.97], dtype=np.float32)

    out_p = os.path.join(OUT_DIR, f"v18_iris_{side_tag}.png")
    Image.fromarray((np.clip(col_out, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").save(out_p)
    print(f"  Saved {out_p}")


# ======================== 2. UPPER EYELASH + WING ========================
print("[2/5] Baking v18_eyeline_up.png...")
raw_up = np.load(r"work\kk_extracted\eyeline_up.npz")
v_up   = SOLVED["o_eyeline_up__verts"].astype(np.float64)
uv_up  = raw_up["uv0"].astype(np.float64)
tr_up  = raw_up["tris"].astype(np.int32)
tri_up_L = (v_up[tr_up[:, 0], 0] > 0.0) & (v_up[tr_up[:, 1], 0] > 0.0) & (v_up[tr_up[:, 2], 0] > 0.0)

S_LASH = 1024
px_u, py_u, vld_u = rasterize_uv_to_ref_px(v_up, uv_up, tr_up, S_LASH, tri_mask=tri_up_L, front_only=False)

luma_sym = 0.299 * img_sym[:, :, 0] + 0.587 * img_sym[:, :, 1] + 0.114 * img_sym[:, :, 2]
yy_b, xx_b = np.meshgrid(np.arange(H_b, dtype=np.float32), np.arange(W_b, dtype=np.float32), indexing="ij")
dx_b = np.abs(xx_b - REF_XC)
yup_b = np.interp(dx_b, EYE_DX, EYE_YT)
in_up_zone = (dx_b >= 74.0) & (dx_b <= 280.0) & (yy_b >= 618.0) & (yy_b <= yup_b + 5.0)
in_wing_zone = (dx_b >= 225.0) & (dx_b <= 280.0) & (yy_b >= 640.0) & (yy_b <= 728.0)
lash_photo_a = np.clip((0.52 - luma_sym) / 0.28, 0.0, 1.0) * (in_up_zone | in_wing_zone).astype(np.float32)
lash_up_ref = np.clip(np.maximum(lash_photo_a, M_LASH_UP * 0.92), 0.0, 1.0)
in_sclera_cut = (dx_b > EYE_DX[0] + 2.0) & (dx_b < EYE_DX[-1] - 2.0) & (yy_b > yup_b + 2.5)
lash_up_ref[in_sclera_cut] = 0.0

a_up = sample_image_at_ref_px(lash_up_ref, px_u, py_u)
a_up[~vld_u] = 0.0
a_up = np.clip(gaussian_filter(a_up, sigma=0.6), 0.0, 1.0)

col_up_s = sample_image_at_ref_px(img_sym, px_u, py_u)
rgba_up = np.zeros((S_LASH, S_LASH, 4), dtype=np.float32)
rgba_up[:, :, 0] = np.clip(col_up_s[:, :, 0] * 0.55 + 0.14 * 0.45, 0.08, 0.30)
rgba_up[:, :, 1] = np.clip(col_up_s[:, :, 1] * 0.55 + 0.08 * 0.45, 0.05, 0.20)
rgba_up[:, :, 2] = np.clip(col_up_s[:, :, 2] * 0.55 + 0.06 * 0.45, 0.04, 0.17)
rgba_up[:, :, 3] = a_up
p_up = os.path.join(OUT_DIR, "v18_eyeline_up.png")
Image.fromarray((np.clip(rgba_up, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA").save(p_up)
print(f"  Saved {p_up}")


# ======================== 3. LOWER EYELASH (PURE ANALYTICAL C2, ZERO SPECKLES!) ========================
print("[3/5] Baking clean C2 analytical v18_eyeline_low.png...")
raw_lo = np.load(r"work\kk_extracted\eyeline_low.npz")
v_lo   = SOLVED["o_eyeline_low__verts"].astype(np.float64)
uv_lo  = raw_lo["uv0"].astype(np.float64)
tr_lo  = raw_lo["tris"].astype(np.int32)
tri_lo_L = (v_lo[tr_lo[:, 0], 0] > 0.0) & (v_lo[tr_lo[:, 1], 0] > 0.0) & (v_lo[tr_lo[:, 2], 0] > 0.0)

px_l, py_l, vld_l = rasterize_uv_to_ref_px(v_lo, uv_lo, tr_lo, S_LASH, tri_mask=tri_lo_L, front_only=False)
ylo_b = np.interp(dx_b, EYE_DX, EYE_YB)
dist_lo_rim = np.abs(yy_b - (ylo_b + 1.6))
in_lo_span = (dx_b >= EYE_DX[0] + 10.0) & (dx_b <= EYE_DX[-1] - 8.0)
taper_lo = np.clip((dx_b - (EYE_DX[0] + 10.0)) / 24.0, 0.0, 1.0) * np.clip(((EYE_DX[-1] - 8.0) - dx_b) / 20.0, 0.0, 1.0)
lash_lo_ref = np.exp(-0.5 * (dist_lo_rim / 1.55) ** 2) * taper_lo * in_lo_span.astype(np.float32) * 0.48

a_lo = sample_image_at_ref_px(lash_lo_ref, px_l, py_l)
a_lo[~vld_l] = 0.0
a_lo = np.clip(gaussian_filter(a_lo, sigma=0.7), 0.0, 1.0)

rgba_lo = np.zeros((S_LASH, S_LASH, 4), dtype=np.float32)
rgba_lo[:, :, 0] = 0.34
rgba_lo[:, :, 1] = 0.22
rgba_lo[:, :, 2] = 0.18
rgba_lo[:, :, 3] = a_lo
p_lo = os.path.join(OUT_DIR, "v18_eyeline_low.png")
Image.fromarray((np.clip(rgba_lo, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA").save(p_lo)
print(f"  Saved {p_lo}")


# ======================== 4. EYEBROW ========================
print("[4/5] Baking v18_eyebrow.png...")
raw_br = np.load(r"work\kk_extracted\eyebrow.npz")
v_br   = SOLVED["o_eyebrow__verts"].astype(np.float64)
uv_br  = raw_br["uv0"].astype(np.float64)
tr_br  = raw_br["tris"].astype(np.int32)
tri_br_L = (v_br[tr_br[:, 0], 0] > 0.0) & (v_br[tr_br[:, 1], 0] > 0.0) & (v_br[tr_br[:, 2], 0] > 0.0)

S_BR = 512
px_b, py_b, vld_b = rasterize_uv_to_ref_px(v_br, uv_br, tr_br, S_BR, tri_mask=tri_br_L, front_only=False)

BROW_DX = np.array(CURVES["brow_dx"], dtype=np.float64)
BROW_YT = np.array(CURVES["brow_yt"], dtype=np.float64)
BROW_YB = np.array(CURVES["brow_yb"], dtype=np.float64)
brow_yt_b = np.interp(dx_b, BROW_DX, BROW_YT)
brow_yb_b = np.interp(dx_b, BROW_DX, BROW_YB)
brow_mid_b = 0.5 * (brow_yt_b + brow_yb_b)
brow_hh_b  = np.maximum(2.5, 0.5 * (brow_yb_b - brow_yt_b))
in_brow_x  = (dx_b >= BROW_DX[0]) & (dx_b <= BROW_DX[-1])
taper_br   = np.clip((dx_b - BROW_DX[0]) / 12.0, 0.0, 1.0) * np.clip((BROW_DX[-1] - dx_b) / 14.0, 0.0, 1.0)
brow_curve_a = np.clip((brow_hh_b + 1.2 - np.abs(yy_b - brow_mid_b)) / 2.2, 0.0, 1.0) * taper_br * in_brow_x.astype(np.float32) * 0.88
brow_ref_a = np.clip(np.maximum(brow_curve_a, M_BROW * 0.85), 0.0, 1.0)

a_br = sample_image_at_ref_px(brow_ref_a, px_b, py_b)
a_br[~vld_b] = 0.0
a_br = np.clip(gaussian_filter(a_br, sigma=0.7), 0.0, 1.0)

rgba_br = np.zeros((S_BR, S_BR, 4), dtype=np.float32)
rgba_br[:, :, 0] = 0.62
rgba_br[:, :, 1] = 0.44
rgba_br[:, :, 2] = 0.30
rgba_br[:, :, 3] = a_br
p_br = os.path.join(OUT_DIR, "v18_eyebrow.png")
Image.fromarray((np.clip(rgba_br, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA").save(p_br)
print(f"  Saved {p_br}")


# ======================== 5. FACE ALBEDO (ALIGNED TO PHYSICAL MOUTH SLIT!) ========================
print("[5/5] Baking v18_face_albedo.png (lip aligned directly onto physical 3D mouth slit)...")
raw_f = np.load(r"work\kk_extracted\face.npz")
v_f   = SOLVED["o_head__verts"].astype(np.float64)
uv_f  = raw_f["uv0"].astype(np.float64)
tr_f  = raw_f["tris"].astype(np.int32)

# Detect exact physical 34-vert mouth slit py(dx) on pure-KKS o_head so lip tint matches 100% (ZERO double mouth!)
px_hv, py_hv = bl_to_ref_px(v_f)
ec = Counter()
for a, b, c in tr_f:
    for u, w_v in ((a, b), (b, c), (c, a)):
        ec[(min(u, w_v), max(u, w_v))] += 1
adj = {}
for (u, w_v), cnt in ec.items():
    if cnt == 1:
        adj.setdefault(u, []).append(w_v); adj.setdefault(w_v, []).append(u)
vis = set(); mouth_loop = None
for u in adj:
    if u in vis: continue
    comp = []; q = [u]; vis.add(u)
    while q:
        cur = q.pop(); comp.append(cur)
        for nb in adj[cur]:
            if nb not in vis: vis.add(nb); q.append(nb)
    ca = np.array(comp)
    if len(ca) == 34:
        mouth_loop = ca
        break

if mouth_loop is not None:
    ml_dx = px_hv[mouth_loop] - REF_XC
    ml_py = py_hv[mouth_loop]
    dx_bins = np.linspace(-50.0, 50.0, 41)
    mo_phys_y = np.array([float(np.median(ml_py[np.abs(ml_dx - d) < 8.0])) if np.any(np.abs(ml_dx - d) < 8.0) else float(np.median(ml_py)) for d in dx_bins])
    mo_phys_y = 0.5 * (mo_phys_y + mo_phys_y[::-1])
    MO_USE_DX = dx_bins
    MO_USE_Y  = mo_phys_y
else:
    MO_USE_DX = MO_DX
    MO_USE_Y  = MO_Y

S_FACE = 2048
p_kks_face = os.path.join(KKS_TEX, "cf_face_00_t.png")
im_kf = Image.open(p_kks_face).convert("RGB").resize((S_FACE, S_FACE), Image.Resampling.LANCZOS)
kf_arr = np.asarray(im_kf, dtype=np.float32) / 255.0

fh_patch = img_sym[360:460, int(REF_XC - 80):int(REF_XC + 80), :]
skin_ref_rgb = np.median(fh_patch.reshape(-1, 3), axis=0)
skin_tint = np.clip(skin_ref_rgb * 0.96, 0.55, 0.96)
face_rgb = kf_arr * skin_tint[None, None, :]

px_f, py_f, vld_f = rasterize_uv_to_ref_px(v_f, uv_f, tr_f, S_FACE, front_only=True)
adx_f = np.abs(px_f - REF_XC)
vld_f_f = vld_f.astype(np.float32)

# Cheek blush
blush_cx = float(TRUTH["iris_cx_dx"]) + 28.0
blush_cy = float(TRUTH["eye_bot"]) + 38.0
d_bl = np.sqrt(((adx_f - blush_cx) / 68.0) ** 2 + ((py_f - blush_cy) / 36.0) ** 2)
m_blush = np.exp(-0.5 * (d_bl ** 2)) * 0.24 * vld_f_f
face_rgb = face_rgb * (1.0 - m_blush[:, :, None]) + np.array([0.96, 0.58, 0.55], dtype=np.float32)[None, None, :] * m_blush[:, :, None]

# Double-eyelid crease
cr_y_at_x = np.interp(adx_f, CR_DX, CR_Y)
in_cr_x = (adx_f >= CR_DX[0]) & (adx_f <= CR_DX[-1])
taper_cr = np.clip((adx_f - CR_DX[0]) / 16.0, 0.0, 1.0) * np.clip((CR_DX[-1] - adx_f) / 16.0, 0.0, 1.0)
m_crease = np.exp(-0.5 * ((py_f - cr_y_at_x) / 1.9) ** 2) * taper_cr * in_cr_x.astype(np.float32) * 0.52 * vld_f_f
face_rgb = face_rgb * (1.0 - m_crease[:, :, None]) + np.array([0.52, 0.34, 0.28], dtype=np.float32)[None, None, :] * m_crease[:, :, None]

# Nose dot
y_nose = float(TRUTH["y_nose"])
m_nose = np.exp(-0.5 * ((adx_f / 4.2) ** 2 + ((py_f - y_nose) / 5.2) ** 2)) * 0.34 * vld_f_f
face_rgb = face_rgb * (1.0 - m_nose[:, :, None]) + np.array([0.62, 0.41, 0.36], dtype=np.float32)[None, None, :] * m_nose[:, :, None]

# Single rosy lip tint centered right on the physical 3D mouth slit MO_USE_Y!
mo_dx_signed = px_f - REF_XC
mo_y_at_x = np.interp(mo_dx_signed, MO_USE_DX, MO_USE_Y)
in_mo_x = (mo_dx_signed >= MO_USE_DX[0]) & (mo_dx_signed <= MO_USE_DX[-1])
taper_mo = np.clip((mo_dx_signed - MO_USE_DX[0]) / 10.0, 0.0, 1.0) * np.clip((MO_USE_DX[-1] - mo_dx_signed) / 10.0, 0.0, 1.0)
m_lip = np.exp(-0.5 * ((py_f - mo_y_at_x) / 2.4) ** 2) * taper_mo * in_mo_x.astype(np.float32) * 0.46 * vld_f_f
face_rgb = face_rgb * (1.0 - m_lip[:, :, None]) + np.array([0.68, 0.36, 0.35], dtype=np.float32)[None, None, :] * m_lip[:, :, None]
m_lip_lo = np.exp(-0.5 * (((py_f - (mo_y_at_x + 6.5)) / 5.5) ** 2 + (mo_dx_signed / 32.0) ** 2)) * 0.22 * vld_f_f
face_rgb = face_rgb * (1.0 - m_lip_lo[:, :, None]) + np.array([0.92, 0.56, 0.55], dtype=np.float32)[None, None, :] * m_lip_lo[:, :, None]

p_face = os.path.join(OUT_DIR, "v18_face_albedo.png")
Image.fromarray((np.clip(face_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").save(p_face)
print(f"  Saved {p_face} in {time.time() - t0:.2f}s")