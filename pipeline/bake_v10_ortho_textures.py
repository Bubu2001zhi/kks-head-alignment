# -*- coding: utf-8 -*-
r"""
Stage 4 of v10 Dual-View Pixel-Level Alignment Pipeline:
Exact Orthographic Barycentric UV Back-Projection Baker for v10 Meshes.

Key v10 texture fixes directly addressing user close-up QA (`image_b000cd.jpg`):
  1) Clean C2 analytical lower eyelash / waterline (`v10_eyeline_low.png`) tightly
     hugging `EYE_YLO_TGT` — eliminates noisy black speckles from JPEG pixel thresholding!
  2) Warm rose-pink smile lip (`v10_face_albedo.png`) baked directly onto the aligned
     3D physical mouth seam (`MO_DX, MO_Y`) — eliminates double-mouth ghosting!
  3) Split `v10_iris_L.png` & `v10_iris_R.png` (zero U=0.541 vs 0.458 mirror offset).
  4) Pixel-locked `v10_eyeline_up.png` (with cat-eye wing) & `v10_eyebrow.png`.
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
PARAMS_JS  = os.path.expandvars(r"${KKS_MODEL_DIR}\liangzai_kk_face_params_v10.json")
SOLVED_NPZ = r"work\kk_extracted\liangzai_solved_head_v10.npz"
KKS_TEX    = os.path.abspath(r"work\kk_extracted\tex")
OUT_DIR    = os.path.expandvars(r"${KKS_MODEL_DIR}\endfield_renders\v10_textures")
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

    return px_map, py_map, valid


def dilate_rgb_border(rgb, valid, iters=10):
    out = rgb.copy()
    v = valid.copy()
    for _ in range(iters):
        v_next = binary_dilation(v)
        ring = v_next & (~v)
        if not np.any(ring):
            break
        for ch in range(3):
            c_pad = np.pad(out[:, :, ch] * v, 1, mode="edge")
            v_pad = np.pad(v.astype(np.float32), 1, mode="edge")
            num = (c_pad[:-2, :-2] + c_pad[:-2, 1:-1] + c_pad[:-2, 2:] +
                   c_pad[1:-1, :-2] + c_pad[1:-1, 1:-1] + c_pad[1:-1, 2:] +
                   c_pad[2:, :-2] + c_pad[2:, 1:-1] + c_pad[2:, 2:])
            den = (v_pad[:-2, :-2] + v_pad[:-2, 1:-1] + v_pad[:-2, 2:] +
                   v_pad[1:-1, :-2] + v_pad[1:-1, 1:-1] + v_pad[1:-1, 2:] +
                   v_pad[2:, :-2] + v_pad[2:, 1:-1] + v_pad[2:, 2:])
            out[:, :, ch][ring] = (num / np.maximum(1.0, den))[ring]
        v = v_next
    return out


import math

# ======================== 1. SPLIT L/R IRIS (1024x1024 RGB) ========================
print("[1/5] Baking split v10_iris_L.png & v10_iris_R.png...")
iris_cx_dx = float(TRUTH["iris_cx_dx"])
iris_cy    = float(TRUTH["iris_cy"])
iris_rx    = float(TRUTH["iris_rx"])
iris_ry    = float(TRUTH["iris_ry"])

S_IRIS = 1024
for side, bl_nm, npz_nm, out_name in [
    ("L", "o_iris_L", "iris_L", "v10_iris_L.png"),
    ("R", "o_iris_R", "iris_R", "v10_iris_R.png"),
]:
    raw = np.load(rf"work\kk_extracted\{npz_nm}.npz")
    v_bl = SOLVED[f"{bl_nm}__verts"].astype(np.float64)
    uv   = raw["uv0"].astype(np.float64)
    tris = raw["tris"].astype(np.int32)

    px_m, py_m, vld = rasterize_uv_to_ref_px(v_bl, uv, tris, S_IRIS, front_only=False)
    adx_m = np.abs(px_m - REF_XC)
    yt_lim = np.interp(adx_m, EYE_DX, EYE_YT) + 3.5
    yb_lim = np.interp(adx_m, EYE_DX, EYE_YB) - 2.0
    py_samp = np.clip(py_m, yt_lim, yb_lim).astype(np.float32)

    samp = cv2.remap(img_sym, px_m.astype(np.float32), py_samp, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    r_ell = np.sqrt(((adx_m - iris_cx_dx) / max(1.0, iris_rx)) ** 2 + ((py_m - iris_cy) / max(1.0, iris_ry)) ** 2)
    iris_mask = np.clip((1.03 - r_ell) / 0.06, 0.0, 1.0)[:, :, None].astype(np.float32)

    above_lid = np.clip((yt_lim - py_m) / 14.0, 0.0, 1.0)[:, :, None].astype(np.float32)
    samp = samp * (1.0 - 0.24 * above_lid)

    sclera_bg = np.array([0.96, 0.95, 0.95], dtype=np.float32)[None, None, :]
    iris_rgb = sclera_bg * (1.0 - iris_mask) + samp * iris_mask
    iris_rgb[~vld] = sclera_bg[0, 0]
    iris_rgb = dilate_rgb_border(iris_rgb, vld, iters=12)

    p_out = os.path.join(OUT_DIR, out_name)
    Image.fromarray((np.clip(iris_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").save(p_out)
    print(f"  Saved {p_out}")


# ======================== 2. UPPER EYELASH + CAT-EYE WING (1024x1024 RGBA) ========================
print("[2/5] Baking pixel-aligned v10_eyeline_up.png...")
raw_lu = np.load(r"work\kk_extracted\eyeline_up.npz")
v_lu   = SOLVED["o_eyeline_up__verts"].astype(np.float64)
uv_lu  = raw_lu["uv0"].astype(np.float64)
tr_lu  = raw_lu["tris"].astype(np.int32)
right_tri_lu = (v_lu[tr_lu[:, 0], 0] > 0.0) & (v_lu[tr_lu[:, 1], 0] > 0.0) & (v_lu[tr_lu[:, 2], 0] > 0.0)

S_LASH = 1024
px_lu, py_lu, vld_lu = rasterize_uv_to_ref_px(v_lu, uv_lu, tr_lu, S_LASH, tri_mask=right_tri_lu, front_only=False)
a_lu = cv2.remap(M_LASH_UP, px_lu, py_lu, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
a_lu[~vld_lu] = 0.0
a_lu = np.clip(gaussian_filter(a_lu, sigma=0.45) * 1.15, 0.0, 1.0)

rgba_lu = np.zeros((S_LASH, S_LASH, 4), dtype=np.float32)
rgba_lu[:, :, 0] = 0.21; rgba_lu[:, :, 1] = 0.12; rgba_lu[:, :, 2] = 0.10; rgba_lu[:, :, 3] = a_lu
p_lu = os.path.join(OUT_DIR, "v10_eyeline_up.png")
Image.fromarray((np.clip(rgba_lu, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA").save(p_lu)
print(f"  Saved {p_lu} (opaque px={(a_lu > 0.35).sum()})")


# ======================== 3. CLEAN SMOOTH LOWER LASH / WATERLINE (NO SPECKLES!) ========================
print("[3/5] Baking clean C2 analytical v10_eyeline_low.png (zero black speckles)...")
raw_ll = np.load(r"work\kk_extracted\eyeline_low.npz")
v_ll   = SOLVED["o_eyeline_low__verts"].astype(np.float64)
uv_ll  = raw_ll["uv0"].astype(np.float64)
tr_ll  = raw_ll["tris"].astype(np.int32)
right_tri_ll = (v_ll[tr_ll[:, 0], 0] > 0.0) & (v_ll[tr_ll[:, 1], 0] > 0.0) & (v_ll[tr_ll[:, 2], 0] > 0.0)

px_ll, py_ll, vld_ll = rasterize_uv_to_ref_px(v_ll, uv_ll, tr_ll, S_LASH, tri_mask=right_tri_ll, front_only=False)
adx_ll = np.abs(px_ll - REF_XC)
yb_ref = np.interp(adx_ll, EYE_DX, EYE_YB)

# Pure smooth C2 lower waterline hugging EYE_YB (+0.8px below lower sclera rim, 1.6px half-width)
# Completely eliminates noisy JPEG pixel speckles!
in_ll_x = (adx_ll >= EYE_DX[0] + 10.0) & (adx_ll <= EYE_DX[-1] - 8.0)
taper_ll = np.clip((adx_ll - (EYE_DX[0] + 10.0)) / 24.0, 0.0, 1.0) * np.clip(((EYE_DX[-1] - 8.0) - adx_ll) / 22.0, 0.0, 1.0)
a_ll = np.exp(-0.5 * ((py_ll - (yb_ref + 1.0)) / 1.55) ** 2) * taper_ll * in_ll_x.astype(np.float32) * 0.56
a_ll[~vld_ll] = 0.0
a_ll = gaussian_filter(a_ll, sigma=0.55)

rgba_ll = np.zeros((S_LASH, S_LASH, 4), dtype=np.float32)
rgba_ll[:, :, 0] = 0.34; rgba_ll[:, :, 1] = 0.21; rgba_ll[:, :, 2] = 0.18; rgba_ll[:, :, 3] = a_ll
p_ll = os.path.join(OUT_DIR, "v10_eyeline_low.png")
Image.fromarray((np.clip(rgba_ll, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA").save(p_ll)
print(f"  Saved {p_ll} (smooth alpha px={(a_ll > 0.15).sum()})")


# ======================== 4. EYEBROW (1024x1024 RGBA) ========================
print("[4/5] Baking pixel-aligned v10_eyebrow.png...")
raw_br = np.load(r"work\kk_extracted\eyebrow.npz")
v_br   = SOLVED["o_eyebrow__verts"].astype(np.float64)
uv_br  = raw_br["uv0"].astype(np.float64)
tr_br  = raw_br["tris"].astype(np.int32)
right_tri_br = (v_br[tr_br[:, 0], 0] > 0.0) & (v_br[tr_br[:, 1], 0] > 0.0) & (v_br[tr_br[:, 2], 0] > 0.0)

px_br, py_br, vld_br = rasterize_uv_to_ref_px(v_br, uv_br, tr_br, S_LASH, tri_mask=right_tri_br, front_only=False)
a_br = cv2.remap(M_BROW, px_br, py_br, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
a_br[~vld_br] = 0.0
a_br = np.clip(gaussian_filter(a_br, sigma=0.55) * 0.88, 0.0, 1.0)

rgba_br = np.zeros((S_LASH, S_LASH, 4), dtype=np.float32)
rgba_br[:, :, 0] = 0.56; rgba_br[:, :, 1] = 0.43; rgba_br[:, :, 2] = 0.34; rgba_br[:, :, 3] = a_br
p_br = os.path.join(OUT_DIR, "v10_eyebrow.png")
Image.fromarray((np.clip(rgba_br, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA").save(p_br)
print(f"  Saved {p_br} (opaque px={(a_br > 0.25).sum()})")


# ======================== 5. FACE ALBEDO (2048x2048 RGB) — SINGLE UNIFIED SMILE LIP! ========================
print("[5/5] Baking pixel-aligned v10_face_albedo.png (single unified smile on physical lip seam)...")
raw_f = np.load(r"work\kk_extracted\face.npz")
v_f   = SOLVED["o_head__verts"].astype(np.float64)
uv_f  = raw_f["uv0"].astype(np.float64)
tr_f  = raw_f["tris"].astype(np.int32)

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

# 5A) Rosy cheek blush
blush_cx = float(TRUTH["iris_cx_dx"]) + 28.0
blush_cy = float(TRUTH["eye_bot"]) + 38.0
d_bl = np.sqrt(((adx_f - blush_cx) / 68.0) ** 2 + ((py_f - blush_cy) / 36.0) ** 2)
m_blush = np.exp(-0.5 * (d_bl ** 2)) * 0.24 * vld_f_f
face_rgb = face_rgb * (1.0 - m_blush[:, :, None]) + np.array([0.96, 0.58, 0.55], dtype=np.float32)[None, None, :] * m_blush[:, :, None]

# 5B) Double-eyelid crease curve
cr_y_at_x = np.interp(adx_f, CR_DX, CR_Y)
in_cr_x = (adx_f >= CR_DX[0]) & (adx_f <= CR_DX[-1])
taper_cr = np.clip((adx_f - CR_DX[0]) / 16.0, 0.0, 1.0) * np.clip((CR_DX[-1] - adx_f) / 16.0, 0.0, 1.0)
m_crease = np.exp(-0.5 * ((py_f - cr_y_at_x) / 1.9) ** 2) * taper_cr * in_cr_x.astype(np.float32) * 0.52 * vld_f_f
face_rgb = face_rgb * (1.0 - m_crease[:, :, None]) + np.array([0.52, 0.34, 0.28], dtype=np.float32)[None, None, :] * m_crease[:, :, None]

# 5C) Nose tip dot
y_nose = float(TRUTH["y_nose"])
m_nose = np.exp(-0.5 * ((adx_f / 4.2) ** 2 + ((py_f - y_nose) / 5.2) ** 2)) * 0.34 * vld_f_f
face_rgb = face_rgb * (1.0 - m_nose[:, :, None]) + np.array([0.62, 0.41, 0.36], dtype=np.float32)[None, None, :] * m_nose[:, :, None]

# 5D) SINGLE UNIFIED SMILING LIP LINE centered right on the aligned 3D physical lip seam!
mo_dx_signed = px_f - REF_XC
mo_y_at_x = np.interp(mo_dx_signed, MO_DX, MO_Y)
in_mo_x = (mo_dx_signed >= MO_DX[0]) & (mo_dx_signed <= MO_DX[-1])
taper_mo = np.clip((mo_dx_signed - MO_DX[0]) / 10.0, 0.0, 1.0) * np.clip((MO_DX[-1] - mo_dx_signed) / 10.0, 0.0, 1.0)
m_lip = np.exp(-0.5 * ((py_f - mo_y_at_x) / 2.1) ** 2) * taper_mo * in_mo_x.astype(np.float32) * 0.64 * vld_f_f
face_rgb = face_rgb * (1.0 - m_lip[:, :, None]) + np.array([0.65, 0.33, 0.32], dtype=np.float32)[None, None, :] * m_lip[:, :, None]
m_lip_lo = np.exp(-0.5 * (((py_f - (mo_y_at_x + 6.5)) / 5.0) ** 2 + (mo_dx_signed / (0.34 * float(TRUTH["w_mouth"]))) ** 2)) * 0.20 * vld_f_f
face_rgb = face_rgb * (1.0 - m_lip_lo[:, :, None]) + np.array([0.92, 0.56, 0.55], dtype=np.float32)[None, None, :] * m_lip_lo[:, :, None]

p_face = os.path.join(OUT_DIR, "v10_face_albedo.png")
Image.fromarray((np.clip(face_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").save(p_face)
print(f"  Saved {p_face}")
print(f"Stage 4 v10 UV Baking COMPLETE in {time.time() - t0:.2f}s!")
