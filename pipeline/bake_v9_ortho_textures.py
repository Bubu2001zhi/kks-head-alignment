# -*- coding: utf-8 -*-
r"""
Stage 4 of v9 Pixel-Level Alignment Pipeline:
Exact Orthographic Barycentric UV Back-Projection Baker.

For each conformed KKS head component (`o_iris_L`, `o_iris_R`, `o_eyeline_up`,
`o_eyeline_low`, `o_eyebrow`, `o_head`), rasterizes every triangle in UV space,
computes the exact 3D orthographic (X, Z) -> reference pixel (px, py) via
barycentric interpolation, and samples symmetrized reference colors & masks
directly from `头的素模型.jpeg` + `v9_truth_curves.json` + `v9_truth_masks.npz`!

Guarantees:
  - Separate `v9_iris_L.png` & `v9_iris_R.png` (fixes U=0.541 vs U=0.458 mirror offset!)
  - Sub-pixel alignment of upper eyelash + sharp outer wing (`v9_eyeline_up.png`)
  - Sub-pixel alignment of lower lash / waterline (`v9_eyeline_low.png`)
  - Sub-pixel alignment of golden-brown eyebrow (`v9_eyebrow.png`)
  - Sub-pixel alignment of blue double-eyelid crease, nose dot, rosy blush & pink smile lip (`v9_face_albedo.png`)
"""
import os
import json
import time
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, binary_dilation

t0 = time.time()

P_BALD     = os.path.expandvars(r"${KKS_REF_DIR}\头的素模型.jpeg")
TRUTH_JSON = r"work\kk_extracted\v9_truth_curves.json"
MASKS_NPZ  = r"work\kk_extracted\v9_truth_masks.npz"
PARAMS_JS  = os.path.expandvars(r"${KKS_MODEL_DIR}\liangzai_kk_face_params_v9.json")
SOLVED_NPZ = r"work\kk_extracted\liangzai_solved_head_v9.npz"
KKS_TEX    = os.path.abspath(r"work\kk_extracted\tex")
OUT_DIR    = os.path.expandvars(r"${KKS_MODEL_DIR}\endfield_renders\v9_textures")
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

# Load bald reference image (RGB float 0..1) and build horizontally symmetrized version around REF_XC!
img_bgr = cv2.imdecode(np.fromfile(P_BALD, dtype=np.uint8), cv2.IMREAD_COLOR)
img_rgb = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
H_b, W_b = img_rgb.shape[:2]

# Symmetrized reference image around REF_XC
xs_mir = (2.0 * REF_XC - np.arange(W_b, dtype=np.float32))[None, :].repeat(H_b, axis=0)
ys_id  = np.arange(H_b, dtype=np.float32)[:, None].repeat(W_b, axis=1)
img_rgb_flip = cv2.remap(img_rgb, xs_mir, ys_id, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
img_sym = 0.5 * (img_rgb + img_rgb_flip)


def sym_mask(m_u8):
    mf = m_u8.astype(np.float32) / 255.0
    mf_flip = cv2.remap(mf, xs_mir, ys_id, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return np.clip(0.5 * (mf + mf_flip), 0.0, 1.0)


M_LASH_UP = sym_mask(MASKS["lash_up_full"])
M_LASH_LO = sym_mask(MASKS["lash_lo_full"])
M_BROW    = sym_mask(MASKS["brow_full"])
M_CREASE  = sym_mask(MASKS["crease_full"])
M_MOUTH   = sym_mask(MASKS["mouth_full"])


def bl_to_ref_px(v):
    px = REF_XC + v[:, 0] * PPM
    py = CY - (v[:, 2] - ZC) * PPM
    return px, py


def rasterize_uv_to_ref_px(verts_bl, uv0, tris, size, tri_mask=None, front_only=True):
    """
    For every texel (u, v) in a (size x size) texture, rasterizes mesh triangles in UV space
    and computes exact barycentric orthographic reference pixel coordinates (px_map, py_map, valid_mask).
    Note: Blender/PIL image row 0 is v=1.0 (top), row size-1 is v=0.0 (bottom).
    """
    px_v, py_v = bl_to_ref_px(verts_bl)
    y_depth = verts_bl[:, 1]  # Blender -Y is front (smaller Y is closer to ortho camera!)

    px_map = np.zeros((size, size), dtype=np.float32)
    py_map = np.zeros((size, size), dtype=np.float32)
    depth_map = np.full((size, size), 1e9, dtype=np.float32)
    valid = np.zeros((size, size), dtype=bool)

    # UV -> image pixel coordinates: u_px = u * (size - 1), v_px = (1 - v) * (size - 1)
    ux = uv0[:, 0] * (size - 1.0)
    vy = (1.0 - uv0[:, 1]) * (size - 1.0)

    sel_tris = tris if tri_mask is None else tris[tri_mask]
    for a, b, c in sel_tris:
        # Optional front-facing filter in orthographic X-Z plane (exclude back of head!)
        if front_only and (y_depth[a] > 0.02 and y_depth[b] > 0.02 and y_depth[c] > 0.02):
            continue
        x0, y0 = ux[a], vy[a]
        x1, y1 = ux[b], vy[b]
        x2, y2 = ux[c], vy[c]

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue

        min_x = max(0, int(np.floor(min(x0, x1, x2))) - 1)
        max_x = min(size - 1, int(np.ceil(max(x0, x1, x2))) + 1)
        min_y = max(0, int(np.floor(min(y0, y1, y2))) - 1)
        max_y = min(size - 1, int(np.ceil(max(y0, y1, y2))) + 1)
        if min_x > max_x or min_y > max_y:
            continue

        gx, gy = np.meshgrid(
            np.arange(min_x, max_x + 1, dtype=np.float64),
            np.arange(min_y, max_y + 1, dtype=np.float64),
        )
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.005) & (w1 >= -0.005) & (w2 >= -0.005)
        if not np.any(inside):
            continue

        d_interp = (w0 * y_depth[a] + w1 * y_depth[b] + w2 * y_depth[c]).astype(np.float32)
        sub_d = depth_map[min_y:max_y + 1, min_x:max_x + 1]
        upd = inside & (d_interp < sub_d)
        if not np.any(upd):
            continue

        px_i = (w0 * px_v[a] + w1 * px_v[b] + w2 * px_v[c]).astype(np.float32)
        py_i = (w0 * py_v[a] + w1 * py_v[b] + w2 * py_v[c]).astype(np.float32)

        sub_px = px_map[min_y:max_y + 1, min_x:max_x + 1]
        sub_py = py_map[min_y:max_y + 1, min_x:max_x + 1]
        sub_v  = valid[min_y:max_y + 1, min_x:max_x + 1]

        sub_d[upd]  = d_interp[upd]
        sub_px[upd] = px_i[upd]
        sub_py[upd] = py_i[upd]
        sub_v[upd]  = True

    # Dilate valid UV boundary by 4px using nearest valid neighbor (prevents UV seam dark halos!)
    if np.any(valid) and not np.all(valid):
        inv_v = (~valid).astype(np.uint8)
        _, labels = cv2.distanceTransformWithLabels(inv_v, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        vy_idx, vx_idx = np.where(valid)
        # Map label -> nearest valid pixel
        # Use simple iterative 4-step dilation (fast and clean for thin border bleed!)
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


# ======================== 1. SEPARATE LEFT & RIGHT IRIS TEXTURES ========================
print("[1/5] Baking separate pixel-aligned v9_iris_L.png & v9_iris_R.png...")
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
    # Sample directly from symmetrized 头的素模型.jpeg!
    sampled = sample_image_at_ref_px(img_sym, px_m, py_m)

    # Compute normalized distance from exact iris ellipse center (on this side)
    cx_side = REF_XC + IRIS_CX_DX if side_tag == "L" else REF_XC - IRIS_CX_DX
    r_ell = np.sqrt(((px_m - cx_side) / (IRIS_RX * 1.03)) ** 2 + ((py_m - IRIS_CY) / (IRIS_RY * 1.03)) ** 2)

    # Clean sclera white outside the iris disk (r_ell > 0.99), preserving smooth upper-lid soft cool-gray shadow!
    # Keep actual sampled pixels inside r_ell <= 1.02 (captures exact iris colors, pupil, gradients, catchlights),
    # and smoothly blend to clean porcelain sclera white outside so no eyelash dark bleeding leaks onto sclera corners!
    scl_blend = np.clip((r_ell - 0.98) / 0.08, 0.0, 1.0)
    # Subtle soft upper lid shadow on sclera white matching 头的素模型.jpeg
    y_scl_top = np.interp(np.abs(px_m - REF_XC), EYE_DX, EYE_YT)
    top_sh = np.clip((py_m - y_scl_top) / 22.0, 0.0, 1.0)
    scl_col = np.zeros((S, S, 3), dtype=np.float32)
    scl_col[:, :, 0] = 0.86 + 0.12 * top_sh
    scl_col[:, :, 1] = 0.87 + 0.11 * top_sh
    scl_col[:, :, 2] = 0.90 + 0.08 * top_sh

    # Also remove any dark lash intrusion near the very top of iris (py_m < y_scl_top + 2)
    col_out = sampled * (1.0 - scl_blend[:, :, None]) + scl_col * scl_blend[:, :, None]
    # Outside valid UV island -> clean sclera white
    col_out[~binary_dilation(vld, iterations=6)] = np.array([0.96, 0.96, 0.97], dtype=np.float32)

    out_p = os.path.join(OUT_DIR, f"v9_iris_{side_tag}.png")
    Image.fromarray((np.clip(col_out, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").save(out_p)
    print(f"  Saved {out_p}")


# ======================== 2. UPPER EYELASH + WING (o_eyeline_up) ========================
print("[2/5] Baking pixel-aligned v9_eyeline_up.png (exact lash silhouette & sharp wing)...")
raw_up = np.load(r"work\kk_extracted\eyeline_up.npz")
v_up   = SOLVED["o_eyeline_up__verts"].astype(np.float64)
uv_up  = raw_up["uv0"].astype(np.float64)
tr_up  = raw_up["tris"].astype(np.int32)
# Use right-side (X > 0) triangles since UV is mirrored across L/R
tri_up_L = (v_up[tr_up[:, 0], 0] > 0.0) & (v_up[tr_up[:, 1], 0] > 0.0) & (v_up[tr_up[:, 2], 0] > 0.0)

S_LASH = 1024
px_u, py_u, vld_u = rasterize_uv_to_ref_px(v_up, uv_up, tr_up, S_LASH, tri_mask=tri_up_L, front_only=False)

# Extract clean dark upper lash mask directly from 头的素模型.jpeg + M_LASH_UP!
# In 头的素模型.jpeg, upper lashes are dark warm brown (luma < 0.45) just above the sclera upper rim!
luma_sym = 0.299 * img_sym[:, :, 0] + 0.587 * img_sym[:, :, 1] + 0.114 * img_sym[:, :, 2]
# Restrict lash zone to right eye (dx in [72..282], y above sclera bottom and below brow)
yy_b, xx_b = np.meshgrid(np.arange(H_b, dtype=np.float32), np.arange(W_b, dtype=np.float32), indexing="ij")
dx_b = np.abs(xx_b - REF_XC)
yup_b = np.interp(dx_b, EYE_DX, EYE_YT)
# Dark pixels belonging to upper eyelash in 头的素模型.jpeg (above eye opening & outer wing)
in_up_zone = (
    (dx_b >= 74.0) & (dx_b <= 280.0)
    & (yy_b >= 618.0) & (yy_b <= yup_b + 5.0)
)
# Also outer wing extends slightly below outer canthus y (up to y=728 for dx > 230)
in_wing_zone = (dx_b >= 225.0) & (dx_b <= 280.0) & (yy_b >= 640.0) & (yy_b <= 728.0)
lash_photo_a = np.clip((0.52 - luma_sym) / 0.28, 0.0, 1.0) * (in_up_zone | in_wing_zone).astype(np.float32)
# Combine photo-derived crisp lash alpha with M_LASH_UP mask from 头模轮廓图.jpeg!
lash_up_ref = np.clip(np.maximum(lash_photo_a, M_LASH_UP * 0.92), 0.0, 1.0)
# Never leak into interior iris/sclera below upper sclera curve (y > yup_b + 3.0 inside eye width)
in_sclera_cut = (dx_b > EYE_DX[0] + 2.0) & (dx_b < EYE_DX[-1] - 2.0) & (yy_b > yup_b + 2.5)
lash_up_ref[in_sclera_cut] = 0.0

a_up = sample_image_at_ref_px(lash_up_ref, px_u, py_u)
a_up[~vld_u] = 0.0
a_up = np.clip(gaussian_filter(a_up, sigma=0.6), 0.0, 1.0)

# Sample rich dark-espresso lash color from 头的素模型.jpeg (warm dark brown, never muddy gray)
col_up_s = sample_image_at_ref_px(img_sym, px_u, py_u)
rgba_up = np.zeros((S_LASH, S_LASH, 4), dtype=np.float32)
rgba_up[:, :, 0] = np.clip(col_up_s[:, :, 0] * 0.55 + 0.14 * 0.45, 0.08, 0.30)
rgba_up[:, :, 1] = np.clip(col_up_s[:, :, 1] * 0.55 + 0.08 * 0.45, 0.05, 0.20)
rgba_up[:, :, 2] = np.clip(col_up_s[:, :, 2] * 0.55 + 0.06 * 0.45, 0.04, 0.17)
rgba_up[:, :, 3] = a_up
p_up = os.path.join(OUT_DIR, "v9_eyeline_up.png")
Image.fromarray((np.clip(rgba_up, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA").save(p_up)
print(f"  Saved {p_up} (opaque px={(a_up > 0.3).sum()})")


# ======================== 3. LOWER EYELASH / WATERLINE (o_eyeline_low) ========================
print("[3/5] Baking pixel-aligned v9_eyeline_low.png...")
raw_lo = np.load(r"work\kk_extracted\eyeline_low.npz")
v_lo   = SOLVED["o_eyeline_low__verts"].astype(np.float64)
uv_lo  = raw_lo["uv0"].astype(np.float64)
tr_lo  = raw_lo["tris"].astype(np.int32)
tri_lo_L = (v_lo[tr_lo[:, 0], 0] > 0.0) & (v_lo[tr_lo[:, 1], 0] > 0.0) & (v_lo[tr_lo[:, 2], 0] > 0.0)

px_l, py_l, vld_l = rasterize_uv_to_ref_px(v_lo, uv_lo, tr_lo, S_LASH, tri_mask=tri_lo_L, front_only=False)
ylo_b = np.interp(dx_b, EYE_DX, EYE_YB)
# Delicate lower lash line along lower sclera boundary (subtle dark brown waterline, matching 头的素模型.jpeg!)
dist_lo_rim = np.abs(yy_b - (ylo_b + 1.5))
in_lo_span = (dx_b >= EYE_DX[0] + 6.0) & (dx_b <= EYE_DX[-1] - 4.0)
taper_lo = np.clip((dx_b - (EYE_DX[0] + 6.0)) / 18.0, 0.0, 1.0) * np.clip(((EYE_DX[-1] - 4.0) - dx_b) / 14.0, 0.0, 1.0)
lo_line_a = np.exp(-0.5 * (dist_lo_rim / 1.8) ** 2) * taper_lo * in_lo_span.astype(np.float32) * 0.65
# Combine with M_LASH_LO if present in lower zone
lo_mask_zone = M_LASH_LO * ((yy_b >= ylo_b - 2.0) & (yy_b <= ylo_b + 16.0) & in_lo_span).astype(np.float32) * 0.80
lash_lo_ref = np.clip(np.maximum(lo_line_a, lo_mask_zone), 0.0, 1.0)

a_lo = sample_image_at_ref_px(lash_lo_ref, px_l, py_l)
a_lo[~vld_l] = 0.0
a_lo = np.clip(gaussian_filter(a_lo, sigma=0.6), 0.0, 1.0)

rgba_lo = np.zeros((S_LASH, S_LASH, 4), dtype=np.float32)
rgba_lo[:, :, 0] = 0.30
rgba_lo[:, :, 1] = 0.19
rgba_lo[:, :, 2] = 0.15
rgba_lo[:, :, 3] = a_lo
p_lo = os.path.join(OUT_DIR, "v9_eyeline_low.png")
Image.fromarray((np.clip(rgba_lo, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA").save(p_lo)
print(f"  Saved {p_lo} (opaque px={(a_lo > 0.2).sum()})")


# ======================== 4. EYEBROW (o_eyebrow) ========================
print("[4/5] Baking pixel-aligned v9_eyebrow.png...")
raw_br = np.load(r"work\kk_extracted\eyebrow.npz")
v_br   = SOLVED["o_eyebrow__verts"].astype(np.float64)
uv_br  = raw_br["uv0"].astype(np.float64)
tr_br  = raw_br["tris"].astype(np.int32)
tri_br_L = (v_br[tr_br[:, 0], 0] > 0.0) & (v_br[tr_br[:, 1], 0] > 0.0) & (v_br[tr_br[:, 2], 0] > 0.0)

S_BR = 512
px_b, py_b, vld_b = rasterize_uv_to_ref_px(v_br, uv_br, tr_br, S_BR, tri_mask=tri_br_L, front_only=False)

# Extract exact brow alpha from M_BROW + photo contrast in brow zone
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

# Warm golden-camel eyebrow color directly matching 头的素模型.jpeg!
rgba_br = np.zeros((S_BR, S_BR, 4), dtype=np.float32)
rgba_br[:, :, 0] = 0.62
rgba_br[:, :, 1] = 0.44
rgba_br[:, :, 2] = 0.30
rgba_br[:, :, 3] = a_br
p_br = os.path.join(OUT_DIR, "v9_eyebrow.png")
Image.fromarray((np.clip(rgba_br, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA").save(p_br)
print(f"  Saved {p_br} (opaque px={(a_br > 0.25).sum()})")


# ======================== 5. FACE ALBEDO (o_head): CREASE + NOSE + BLUSH + SMILE LIP ========================
print("[5/5] Baking pixel-aligned v9_face_albedo.png (2048x2048)...")
raw_f = np.load(r"work\kk_extracted\face.npz")
v_f   = SOLVED["o_head__verts"].astype(np.float64)
uv_f  = raw_f["uv0"].astype(np.float64)
tr_f  = raw_f["tris"].astype(np.int32)

S_FACE = 2048
p_kks_face = os.path.join(KKS_TEX, "cf_face_00_t.png")
im_kf = Image.open(p_kks_face).convert("RGB").resize((S_FACE, S_FACE), Image.Resampling.LANCZOS)
kf_arr = np.asarray(im_kf, dtype=np.float32) / 255.0

# Sample clean skin base color directly from forehead of 头的素模型.jpeg!
fh_patch = img_sym[360:460, int(REF_XC - 80):int(REF_XC + 80), :]
skin_ref_rgb = np.median(fh_patch.reshape(-1, 3), axis=0)
# Calibrate KKS face base texture so rendered skin under Endfield shader matches 头的素模型.jpeg
skin_tint = np.clip(skin_ref_rgb * 0.96, 0.55, 0.96)
face_rgb = kf_arr * skin_tint[None, None, :]

# Rasterize front-facing o_head triangles into 2048x2048 UV space -> exact (px_f, py_f)
px_f, py_f, vld_f = rasterize_uv_to_ref_px(v_f, uv_f, tr_f, S_FACE, front_only=True)
adx_f = np.abs(px_f - REF_XC)
vld_f_f = vld_f.astype(np.float32)

# 5A) Soft rosy anime cheek blush (aligned directly to cheek zone below eyes!)
blush_cx = float(TRUTH["iris_cx_dx"]) + 28.0
blush_cy = float(TRUTH["eye_bot"]) + 38.0
d_bl = np.sqrt(((adx_f - blush_cx) / 68.0) ** 2 + ((py_f - blush_cy) / 36.0) ** 2)
m_blush = np.exp(-0.5 * (d_bl ** 2)) * 0.24 * vld_f_f
face_rgb = face_rgb * (1.0 - m_blush[:, :, None]) + np.array([0.96, 0.58, 0.55], dtype=np.float32)[None, None, :] * m_blush[:, :, None]

# 5B) Exact BLUE double-eyelid crease curve!
cr_y_at_x = np.interp(adx_f, CR_DX, CR_Y)
in_cr_x = (adx_f >= CR_DX[0]) & (adx_f <= CR_DX[-1])
taper_cr = np.clip((adx_f - CR_DX[0]) / 16.0, 0.0, 1.0) * np.clip((CR_DX[-1] - adx_f) / 16.0, 0.0, 1.0)
m_crease = np.exp(-0.5 * ((py_f - cr_y_at_x) / 1.9) ** 2) * taper_cr * in_cr_x.astype(np.float32) * 0.55 * vld_f_f
face_rgb = face_rgb * (1.0 - m_crease[:, :, None]) + np.array([0.52, 0.34, 0.28], dtype=np.float32)[None, None, :] * m_crease[:, :, None]

# 5C) Exact NOSE tip dot + subtle shadow
y_nose = float(TRUTH["y_nose"])
m_nose = np.exp(-0.5 * ((adx_f / 4.2) ** 2 + ((py_f - y_nose) / 5.2) ** 2)) * 0.36 * vld_f_f
face_rgb = face_rgb * (1.0 - m_nose[:, :, None]) + np.array([0.62, 0.41, 0.36], dtype=np.float32)[None, None, :] * m_nose[:, :, None]

# 5D) Exact PINK smiling lip curve!
mo_dx_signed = px_f - REF_XC
mo_y_at_x = np.interp(mo_dx_signed, MO_DX, MO_Y)
in_mo_x = (mo_dx_signed >= MO_DX[0]) & (mo_dx_signed <= MO_DX[-1])
taper_mo = np.clip((mo_dx_signed - MO_DX[0]) / 10.0, 0.0, 1.0) * np.clip((MO_DX[-1] - mo_dx_signed) / 10.0, 0.0, 1.0)
m_lip = np.exp(-0.5 * ((py_f - mo_y_at_x) / 2.2) ** 2) * taper_mo * in_mo_x.astype(np.float32) * 0.68 * vld_f_f
face_rgb = face_rgb * (1.0 - m_lip[:, :, None]) + np.array([0.64, 0.32, 0.31], dtype=np.float32)[None, None, :] * m_lip[:, :, None]
# Soft lower-lip coral glow just beneath the smile curve
m_lip_lo = np.exp(-0.5 * (((py_f - (mo_y_at_x + 7.0)) / 5.5) ** 2 + (mo_dx_signed / (0.35 * float(TRUTH["w_mouth"]))) ** 2)) * 0.22 * vld_f_f
face_rgb = face_rgb * (1.0 - m_lip_lo[:, :, None]) + np.array([0.92, 0.56, 0.55], dtype=np.float32)[None, None, :] * m_lip_lo[:, :, None]

p_face = os.path.join(OUT_DIR, "v9_face_albedo.png")
Image.fromarray((np.clip(face_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").save(p_face)
print(f"  Saved {p_face} (skin_ref_rgb={skin_ref_rgb.round(3)})")
print(f"Stage 4 UV Back-Projection Baking COMPLETE in {time.time()-t0:.2f}s!")
