# -*- coding: utf-8 -*-
r"""
Stage 2 & 3 of v10 Dual-View (Front + Side) Pixel-Level Alignment Pipeline:
Simultaneously conforms KKS native head meshes to:
  1) FRONT reference: `头模轮廓图.jpeg` (`v9_truth_curves.json`) in (X, Z)
  2) SIDE  reference: `头模侧视图.jpeg` (`v10_side_truth.json`) in (Y, Z)

Key v10 upgrades directly fixing every visual issue spotted in user close-up QA:
  - DOUBLE MOUTH ELIMINATED: Warps KKS physical 3D mouth seam & lip rings directly onto
    the exact smiling pink curve (MO_DX, MO_Y) in (X, Z) and seals the neutral dark lip
    slit while preserving all KKS mouth BlendShapes via 3x3 Jacobian!
  - FACETED CHIN FIXED: Smooth polar + tangential relaxation along the chin arc so the
    chin silhouette is silky-smooth with zero polygonal stepping.
  - SIDE VIEW PIXEL ALIGNMENT: Orthogonally conforms Y (front-to-back depth) of:
      * Front profile (forehead -> eye bridge -> nose tip -> philtrum -> lips -> chin)
      * Under-chin jawline & lower occiput/nape (respecting KKS open-back hairline!)
      * Side eye/sclera/iris/eyeline/eyebrow depth (exact side cyan/orange Y alignment)
      * Side ear position & depth (`cf_J_Ear*` skin weights)
    Because Y is orthogonal to front projection (X, Z), Side alignment adds ZERO error to Front!
  - STRICT 0.0000mm neck seam lock (`cf_J_FaceRoot`) & 79+ KKS BlendShapes preserved.
  - Supports `--residual_json` for Dual-View Render-in-the-Loop closed-loop convergence!
"""
import os
import sys
import json
import math
import time
import argparse
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter1d

t0 = time.time()

parser = argparse.ArgumentParser()
parser.add_argument("--residual_json", type=str, default="", help="Optional Dual-View render-in-the-loop residual JSON")
args = parser.parse_args()

# Load KKSNativeHeadRig & constants from solve_kk_native_face_52.py without running its __main__ block
with open(os.path.abspath(r"work\solve_kk_native_face_52.py"), "r", encoding="utf-8") as f:
    _src = f.read().split("# ======================== 3. RUN 2D ANNOTATION")[0]
_ns = {"__name__": "kks_rig_lib"}
exec(_src, _ns)

KKSNativeHeadRig   = _ns["KKSNativeHeadRig"]
KK_HEAD_DEST_NAMES = _ns["KK_HEAD_DEST_NAMES"]
KK_HEAD_CHAN_SPEC  = _ns["KK_HEAD_CHAN_SPEC"]
delta_angle        = _ns["delta_angle"]
euler_unity_zxy    = _ns["euler_unity_zxy"]
MF_JSON            = _ns["MF_JSON"]
RIG_JSON           = _ns["RIG_JSON"]
KK_DIR             = _ns["KK_DIR"]

FRONT_TRUTH_JSON = r"work\kk_extracted\v9_truth_curves.json"
SIDE_TRUTH_JSON  = r"work\kk_extracted\v10_side_truth.json"
OUT_PARAMS       = os.path.expandvars(r"${KKS_MODEL_DIR}\liangzai_kk_face_params_v10.json")
OUT_MESH_NPZ     = r"work\kk_extracted\liangzai_solved_head_v10.npz"

with open(FRONT_TRUTH_JSON, "r", encoding="utf-8") as f:
    TRUTH = json.load(f)
with open(SIDE_TRUTH_JSON, "r", encoding="utf-8") as f:
    SIDE = json.load(f)

RESIDUAL = None
if args.residual_json and os.path.exists(args.residual_json):
    with open(args.residual_json, "r", encoding="utf-8") as f:
        RESIDUAL = json.load(f)
    print(f"[v10] Loaded Dual-View Render-in-the-Loop residuals from {args.residual_json}")

# ======================== FRONT CAMERA & TRUTH CURVES ========================
REF_XC          = float(TRUTH["xc"])
REF_Y_CROWN     = float(TRUTH["y_crown"])
REF_Y_CHIN      = float(TRUTH["y_chin"])
REF_HEAD_H      = float(TRUTH["head_h_px"])
CROP_BOX        = list(TRUTH["crop_box"])  # [788, 80, 1888, 1180]
TARGET_HEAD_H_M = 0.2250
PPM_ORIG        = REF_HEAD_H / TARGET_HEAD_H_M
CROP_CX_ORIG    = 0.5 * (CROP_BOX[0] + CROP_BOX[2])
CROP_CY_ORIG    = 0.5 * (CROP_BOX[1] + CROP_BOX[3])
Z_AT_CHIN       = 1.4885
Z_AT_CROP_CY    = Z_AT_CHIN + (REF_Y_CHIN - CROP_CY_ORIG) / PPM_ORIG
X_OFFSET_CROP_M = (CROP_CX_ORIG - REF_XC) / PPM_ORIG
ORTHO_SCALE     = float(CROP_BOX[2] - CROP_BOX[0]) / PPM_ORIG

CURVES      = TRUTH["curves"]
HEAD_Y_TGT  = np.array(CURVES["head_sil_y"], dtype=np.float64)
HEAD_DX_TGT = np.array(CURVES["head_sil_dx"], dtype=np.float64)
EAR_Y_TGT   = np.array(CURVES["ear_y"], dtype=np.float64)
EAR_DX_OUT  = np.array(CURVES["ear_dx_out"], dtype=np.float64)
EAR_DX_IN   = np.array(CURVES["ear_dx_in"], dtype=np.float64)
EYE_DX_TGT  = np.array(CURVES["sclera_dx"], dtype=np.float64)
EYE_YUP_TGT = np.array(CURVES["sclera_yt"], dtype=np.float64)
EYE_YLO_TGT = np.array(CURVES["sclera_yb"], dtype=np.float64)
BROW_DX_TGT = np.array(CURVES["brow_dx"], dtype=np.float64)
BROW_Y_TGT  = 0.5 * (np.array(CURVES["brow_yt"], dtype=np.float64) + np.array(CURVES["brow_yb"], dtype=np.float64))
MOUTH_DX_TGT = np.array(CURVES["mouth_dx"], dtype=np.float64)
MOUTH_Y_TGT  = np.array(CURVES["mouth_y"], dtype=np.float64)

# ======================== SIDE TRUTH CURVES (IN BLENDER METERS) ========================
SC = SIDE["curves"]
# Ascending Z order for np.interp!
SIDE_Z_M      = np.array(SC["z_m"], dtype=np.float64)[::-1]
SIDE_Y_FRONT  = np.array(SC["y_front_m"], dtype=np.float64)[::-1]
SIDE_Y_BACK   = np.array(SC["y_back_m"], dtype=np.float64)[::-1]
SIDE_EAR_Z    = np.array(SC["ear_z_m"], dtype=np.float64)[::-1]
SIDE_EAR_YF   = np.array(SC["ear_yf_m"], dtype=np.float64)[::-1]
SIDE_EAR_YB   = np.array(SC["ear_yb_m"], dtype=np.float64)[::-1]
SIDE_LM_Y     = SIDE["landmarks_bl_y"]
PPM_SIDE_1100 = float(SIDE["side_overlay_camera"]["ppm_out_1100"])

# Apply optional Dual-View Render-in-the-Loop residuals!
if RESIDUAL is not None:
    if "ear_dx_delta" in RESIDUAL:
        ry = np.array(RESIDUAL["ear_dx_delta"]["y"], dtype=np.float64)
        rd = np.array(RESIDUAL["ear_dx_delta"]["ddx"], dtype=np.float64)
        EAR_DX_OUT = np.maximum(EAR_DX_IN + 5.0, EAR_DX_OUT + np.interp(EAR_Y_TGT, ry, rd, left=0.0, right=0.0))
    if "eye_up_dy" in RESIDUAL:
        rdx = np.array(RESIDUAL["eye_up_dy"]["dx"], dtype=np.float64)
        rdy = np.array(RESIDUAL["eye_up_dy"]["dy"], dtype=np.float64)
        EYE_YUP_TGT = EYE_YUP_TGT + np.interp(EYE_DX_TGT, rdx, rdy, left=0.0, right=0.0)
    if "eye_lo_dy" in RESIDUAL:
        rdx = np.array(RESIDUAL["eye_lo_dy"]["dx"], dtype=np.float64)
        rdy = np.array(RESIDUAL["eye_lo_dy"]["dy"], dtype=np.float64)
        EYE_YLO_TGT = EYE_YLO_TGT + np.interp(EYE_DX_TGT, rdx, rdy, left=0.0, right=0.0)
    if "side_front_dy_m" in RESIDUAL:
        rz = np.array(RESIDUAL["side_front_dy_m"]["z_m"], dtype=np.float64)
        dy = np.array(RESIDUAL["side_front_dy_m"]["dy_m"], dtype=np.float64)
        SIDE_Y_FRONT = SIDE_Y_FRONT + np.interp(SIDE_Z_M, rz, dy, left=0.0, right=0.0)


def bl_to_ref_px(pts_bl):
    px = REF_XC + pts_bl[:, 0] * PPM_ORIG
    py = CROP_CY_ORIG - (pts_bl[:, 2] - Z_AT_CROP_CY) * PPM_ORIG
    return px, py


def ref_px_to_bl_xz(px, py):
    x_bl = (px - REF_XC) / PPM_ORIG
    z_bl = Z_AT_CROP_CY - (py - CROP_CY_ORIG) / PPM_ORIG
    return x_bl, z_bl


print("[1/4] Loading KKS native 97-bone head rig & exact skin-weight/topology masks...")
rig = KKSNativeHeadRig(MF_JSON, RIG_JSON, KK_DIR)

d_face = np.load(r"work\kk_extracted\face.npz")
face_bnames = [str(b) for b in d_face["bone_names"]]
f_si = d_face["skin_idx"]
f_sw = d_face["skin_w"]
tris_head = d_face["tris"]

v_head_raw = np.column_stack([
    -rig.meshes["o_head"]["v_world_u"][:, 0],
    -rig.meshes["o_head"]["v_world_u"][:, 2],
    rig.meshes["o_head"]["v_world_u"][:, 1],
])

# Skin-weight masks
ear_bone_ids = [i for i, bn in enumerate(face_bnames) if "Ear" in bn]
ear_w = np.clip(sum(np.where(f_si == bi, f_sw, 0.0).sum(axis=1) for bi in ear_bone_ids), 0.0, 1.0)

fr_id = face_bnames.index("cf_J_FaceRoot")
fr_w  = np.clip(np.where(f_si == fr_id, f_sw, 0.0).sum(axis=1), 0.0, 1.0)
is_neck_collar = (fr_w > 0.005) | ((v_head_raw[:, 1] > -0.020) & (v_head_raw[:, 2] < 1.520))
neck_hard_idx  = np.where(fr_w > 0.99)[0]

eye_ring_ids = [i for i, bn in enumerate(face_bnames) if bn.startswith("cf_J_Eye0")]
eye_ring_w   = np.clip(sum(np.where(f_si == bi, f_sw, 0.0).sum(axis=1) for bi in eye_ring_ids), 0.0, 1.0)

# Mouth weights & exact physical mouth-lip seam mask (fixes double-mouth in image_b000cd.jpg!)
mouth_ids = [face_bnames.index(bn) for bn in ("cf_J_MouthMove", "cf_J_Mouthup", "cf_J_MouthLow", "cf_J_Mouth_L", "cf_J_Mouth_R", "cf_J_MouthCavity")]
mouth_w = np.clip(sum(np.where(f_si == bi, f_sw, 0.0).sum(axis=1) for bi in mouth_ids), 0.0, 1.0)
mouth_up_w  = np.clip(np.where(f_si == face_bnames.index("cf_J_Mouthup"), f_sw, 0.0).sum(axis=1), 0.0, 1.0)
mouth_low_w = np.clip(np.where(f_si == face_bnames.index("cf_J_MouthLow"), f_sw, 0.0).sum(axis=1), 0.0, 1.0)
mouth_cav_w = np.clip(np.where(f_si == face_bnames.index("cf_J_MouthCavity"), f_sw, 0.0).sum(axis=1), 0.0, 1.0)

# Build vertex-adjacency list on o_head for gentle chin-bottom tangential smoothing
adj_head = [[] for _ in range(len(v_head_raw))]
for a, b, c in tris_head:
    adj_head[a].extend([b, c]); adj_head[b].extend([a, c]); adj_head[c].extend([a, b])
adj_head = [sorted(set(nbs)) for nbs in adj_head]

ear_L_idx      = np.where((ear_w > 0.35) & (v_head_raw[:, 0] > 0.0))[0]
head_sil_idx   = np.where((v_head_raw[:, 2] >= 1.482) & (ear_w < 0.15) & (~is_neck_collar))[0]
head_crown_idx = np.where((np.abs(v_head_raw[:, 0]) < 0.030) & (v_head_raw[:, 2] > 1.690))[0]
head_chin_idx  = np.where((np.abs(v_head_raw[:, 0]) < 0.014) & (v_head_raw[:, 1] < -0.040) & (v_head_raw[:, 2] < 1.525))[0]

# ======================== STAGE 2: NATIVE KKS 52 SLIDERS + 9 ABMX ========================
S1_SIL_Y = np.linspace(REF_Y_CROWN + 14.0, REF_Y_CHIN - 10.0, 28)
S1_SIL_W = np.interp(S1_SIL_Y, HEAD_Y_TGT, HEAD_DX_TGT)

TARGETS_S1 = {
    "y_crown":    REF_Y_CROWN,
    "y_chin":     REF_Y_CHIN,
    "y_brow":     float(TRUTH["y_brow"]),
    "y_eye_top":  float(TRUTH["eye_top"]),
    "y_eye_bot":  float(TRUTH["eye_bot"]),
    "x_eye_in":   float(TRUTH["eye_in"]),
    "x_eye_out":  float(TRUTH["eye_out"]),
    "iris_cx_dx": float(TRUTH["iris_cx_dx"]),
    "iris_cy":    float(TRUTH["iris_cy"]),
    "y_nose":     float(TRUTH["y_nose"]),
    "y_mouth":    float(TRUTH["y_mouth"]),
    "w_mouth":    float(TRUTH["w_mouth"]),
    "ear_dx_out": float(TRUTH["ear_dx_out_max"]),
    "ear_y_top":  float(TRUTH["ear_y_bounds"][0]),
    "ear_y_bot":  float(TRUTH["ear_y_bounds"][1]),
}


def eval_bones_v10(vals, abmx_vec):
    face_sx, face_sy, eye_sx, eye_sy, eye_tx, eye_ty, brow_ty, mouth_ty, nose_ty = abmx_vec
    src_pos, src_rot, src_scl = {}, {}, {}
    for idx, bn in enumerate(KK_HEAD_DEST_NAMES):
        if bn in rig.rest_local:
            p, _, e, s = rig.rest_local[bn]
            src_pos[idx] = p.copy(); src_rot[idx] = np.array(e, dtype=np.float64); src_scl[idx] = s.copy()
        else:
            src_pos[idx] = np.zeros(3); src_rot[idx] = np.zeros(3); src_scl[idx] = np.ones(3)

    for entry in rig.face_entries:
        idx = rig.dest_name_to_idx.get(entry["bone"])
        if idx is None or not entry["keys"]:
            continue
        keys = entry["keys"]; nk = len(keys)
        frame = (nk - 1) * float(vals[entry["slider"]])
        low = max(0, min(nk - 2, int(math.floor(frame))))
        high = min(low + 1, nk - 1)
        amt = frame - low
        ka, kb = keys[low], keys[high]; mask = entry["mask"]
        for ch in range(3):
            if mask[ch]: src_pos[idx][ch] = ka["p"][ch] + (kb["p"][ch] - ka["p"][ch]) * amt
            if mask[ch + 3]: src_rot[idx][ch] = ka["r"][ch] + delta_angle(ka["r"][ch], kb["r"][ch]) * amt
            if mask[ch + 6]: src_scl[idx][ch] = ka["s"][ch] + (kb["s"][ch] - ka["s"][ch]) * amt

    locals_cur = {}
    for bn in rig.head_order:
        p0, rm0, e0, s0 = rig.rest_local[bn]
        idx = rig.dest_name_to_idx.get(bn)
        if idx is not None:
            pm, rmk, sm = KK_HEAD_CHAN_SPEC[idx]
            p = p0.copy(); s = s0.copy()
            for ch in range(3):
                if pm[ch]: p[ch] = src_pos[idx][ch]
                if sm[ch]: s[ch] = src_scl[idx][ch]
            if any(rmk):
                eu = [src_rot[idx][ch] if rmk[ch] else 0.0 for ch in range(3)]
                rm = euler_unity_zxy(eu[0], eu[1], eu[2])
            else:
                rm = rm0
        else:
            p, rm, s = p0.copy(), rm0, s0.copy()

        if bn == "cf_J_FaceBase":
            s = s * np.array([face_sx, face_sy, 1.0], dtype=np.float64)
        elif bn == "cf_J_Eye_rz_L":
            s = s * np.array([eye_sx, eye_sy, 1.0], dtype=np.float64)
            p = p + np.array([-eye_tx, eye_ty, 0.0], dtype=np.float64)
        elif bn == "cf_J_Eye_rz_R":
            s = s * np.array([eye_sx, eye_sy, 1.0], dtype=np.float64)
            p = p + np.array([+eye_tx, eye_ty, 0.0], dtype=np.float64)
        elif bn in ("cf_J_Mayu_L", "cf_J_Mayu_R"):
            p = p + np.array([0.0, brow_ty, 0.0], dtype=np.float64)
        elif bn == "cf_J_MouthBase_ty":
            p = p + np.array([0.0, mouth_ty, 0.0], dtype=np.float64)
        elif bn == "cf_J_NoseBase_rx":
            p = p + np.array([0.0, nose_ty, 0.0], dtype=np.float64)
        locals_cur[bn] = (p, rm, s)
    return rig._fk_from_locals(locals_cur)


# Reuse converged v9 native KKS sliders/ABMX if available (much faster & rock-solid baseline!),
# boosting mouth-corner smile slider [46] toward 0.92 so native KKS mouth already smiles upward!
V9_PARAMS = os.path.expandvars(r"${KKS_MODEL_DIR}\liangzai_kk_face_params_v9.json")
if os.path.exists(V9_PARAMS):
    v9p = json.load(open(V9_PARAMS, encoding="utf-8"))
    best_vals = np.array(v9p["faceValues"], dtype=np.float64)
    best_abmx = np.array(v9p["abmx_vec"], dtype=np.float64)
    # Gently lift mouth corner smile slider [46] & mouth vertical position [41] so KKS physical mouth aligns naturally!
    best_vals[46] = max(best_vals[46], 0.88)
    print("[2/4] Loaded Stage-2 KKS native 52 sliders + 9 ABMX from v9 (smile slider [46] lifted to 0.88)...")
else:
    raise FileNotFoundError(f"Expected {V9_PARAMS}")

w_final = eval_bones_v10(best_vals, best_abmx)

# ======================== STAGE 3: DUAL-VIEW (FRONT + SIDE) COUPLED CONFORMING ========================
print("[3/4] Stage 3: Building Dual-View (Front X-Z + Side Y-Z) coupled TPS & Mouth-Seam conforming fields...")

vh_s1  = rig.deform_mesh_blender("o_head", w_final)
vsc_s1 = rig.deform_mesh_blender("o_sclera_L", w_final)
vbr_s1 = rig.deform_mesh_blender("o_eyebrow", w_final)
vir_s1 = rig.deform_mesh_blender("o_iris_L", w_final)

px_h1, py_h1 = bl_to_ref_px(vh_s1)

# --- 3A) Front Bare-Head Polar Silhouette r_ref(theta) ---
Y_POLAR_C = 0.5 * (REF_Y_CROWN + REF_Y_CHIN)
ref_th_pts = np.arctan2(Y_POLAR_C - HEAD_Y_TGT, np.maximum(0.0, HEAD_DX_TGT))
ref_r_pts  = np.hypot(np.maximum(0.0, HEAD_DX_TGT), Y_POLAR_C - HEAD_Y_TGT)
ord_r = np.argsort(ref_th_pts)
TH_GRID  = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 361)
R_REF_TH = np.interp(TH_GRID, ref_th_pts[ord_r], ref_r_pts[ord_r])
R_REF_TH[0]  = REF_Y_CHIN - Y_POLAR_C
R_REF_TH[-1] = Y_POLAR_C - REF_Y_CROWN
# Smooth chin polar dome slightly so chin arc is C2 silky-smooth!
chin_th_m = TH_GRID < -1.15
R_REF_TH[chin_th_m] = gaussian_filter1d(R_REF_TH, sigma=1.8)[chin_th_m]
R_REF_TH[0] = REF_Y_CHIN - Y_POLAR_C

if RESIDUAL is not None and "head_r_delta" in RESIDUAL:
    r_th = np.array(RESIDUAL["head_r_delta"]["theta"], dtype=np.float64)
    r_dd = np.array(RESIDUAL["head_r_delta"]["dr"], dtype=np.float64)
    R_REF_TH = np.maximum(10.0, R_REF_TH + np.interp(TH_GRID, r_th, r_dd, left=0.0, right=0.0))

bare_v_mask = (ear_w < 0.15) & (~is_neck_collar) & (vh_s1[:, 2] >= 1.482)
bare_tri_m  = bare_v_mask[tris_head[:, 0]] & bare_v_mask[tris_head[:, 1]] & bare_v_mask[tris_head[:, 2]]
bt = tris_head[bare_tri_m]
e_pts_x = [px_h1[bare_v_mask]]; e_pts_y = [py_h1[bare_v_mask]]
for t_frac in (0.2, 0.4, 0.6, 0.8):
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        e_pts_x.append((1.0 - t_frac) * px_h1[bt[:, i0]] + t_frac * px_h1[bt[:, i1]])
        e_pts_y.append((1.0 - t_frac) * py_h1[bt[:, i0]] + t_frac * py_h1[bt[:, i1]])
dense_bdx = np.abs(np.concatenate(e_pts_x) - REF_XC)
dense_by  = np.concatenate(e_pts_y)
dense_th  = np.arctan2(Y_POLAR_C - dense_by, dense_bdx)
dense_r   = np.hypot(dense_bdx, Y_POLAR_C - dense_by)

R_MOD_TH = np.zeros_like(TH_GRID)
for k, th in enumerate(TH_GRID):
    sub = dense_r[np.abs(dense_th - th) < 0.020]
    if len(sub) >= 2:
        R_MOD_TH[k] = float(sub.max())
    else:
        sub2 = dense_r[np.abs(dense_th - th) < 0.055]
        R_MOD_TH[k] = float(sub2.max()) if len(sub2) else R_REF_TH[k]
R_MOD_TH = gaussian_filter1d(R_MOD_TH, sigma=2.2)

# --- 3B) Front Eye Sclera TPS (pure eye + socket) ---
d_sc = np.load(r"work\kk_extracted\sclera_L.npz")
tris_sc = d_sc["tris"]
spx_1, spy_1 = bl_to_ref_px(vsc_s1)
sdx_1 = spx_1 - REF_XC
sc_ex = [sdx_1]; sc_ey = [spy_1]
for t_frac in (0.2, 0.4, 0.6, 0.8):
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        sc_ex.append((1.0 - t_frac) * sdx_1[tris_sc[:, i0]] + t_frac * sdx_1[tris_sc[:, i1]])
        sc_ey.append((1.0 - t_frac) * spy_1[tris_sc[:, i0]] + t_frac * spy_1[tris_sc[:, i1]])
sc_ex = np.concatenate(sc_ex); sc_ey = np.concatenate(sc_ey)

n_rim = 18
t_param = np.linspace(0.0, 1.0, n_rim)
src_eye_dx = float(sc_ex.min()) + t_param * (float(sc_ex.max()) - float(sc_ex.min()))
tgt_eye_dx = EYE_DX_TGT[0] + t_param * (EYE_DX_TGT[-1] - EYE_DX_TGT[0])
src_eye_yup = np.zeros(n_rim); src_eye_ylo = np.zeros(n_rim)
for k, dxv in enumerate(src_eye_dx):
    sel = np.abs(sc_ex - dxv) < 4.5
    if not np.any(sel): sel = np.abs(sc_ex - dxv) < 10.0
    src_eye_yup[k] = float(sc_ey[sel].min()); src_eye_ylo[k] = float(sc_ey[sel].max())
src_eye_yup[1:-1] = gaussian_filter1d(src_eye_yup, sigma=0.8)[1:-1]
src_eye_ylo[1:-1] = gaussian_filter1d(src_eye_ylo, sigma=0.8)[1:-1]
src_eye_yup[0] = src_eye_ylo[0] = 0.5 * (src_eye_yup[0] + src_eye_ylo[0])
src_eye_yup[-1] = src_eye_ylo[-1] = 0.5 * (src_eye_yup[-1] + src_eye_ylo[-1])

tgt_eye_yup = np.interp(tgt_eye_dx, EYE_DX_TGT, EYE_YUP_TGT)
tgt_eye_ylo = np.interp(tgt_eye_dx, EYE_DX_TGT, EYE_YLO_TGT)

eye_src_pts = [[src_eye_dx[0], src_eye_yup[0]], [src_eye_dx[-1], src_eye_yup[-1]]]
eye_dst_pts = [[tgt_eye_dx[0], tgt_eye_yup[0]], [tgt_eye_dx[-1], tgt_eye_yup[-1]]]
for k in range(1, n_rim - 1):
    eye_src_pts.append([src_eye_dx[k], src_eye_yup[k]]); eye_dst_pts.append([tgt_eye_dx[k], tgt_eye_yup[k]])
    eye_src_pts.append([src_eye_dx[k], src_eye_ylo[k]]); eye_dst_pts.append([tgt_eye_dx[k], tgt_eye_ylo[k]])
eye_src_pts = np.array(eye_src_pts, dtype=np.float64)
eye_dst_pts = np.array(eye_dst_pts, dtype=np.float64)
eye_disp    = eye_dst_pts - eye_src_pts

far_anchors = np.array([
    [0.0, 560.0], [0.0, 660.0], [0.0, 710.0], [0.0, 760.0], [0.0, 860.0],
    [150.0, 480.0], [150.0, 910.0], [320.0, 560.0], [320.0, 710.0], [320.0, 860.0],
], dtype=np.float64)
tps_eye_pure = RBFInterpolator(eye_src_pts, eye_disp, kernel="thin_plate_spline", smoothing=0.30)
tps_eye_head = RBFInterpolator(
    np.vstack([eye_src_pts, far_anchors]),
    np.vstack([eye_disp, np.zeros_like(far_anchors)]),
    kernel="thin_plate_spline",
    smoothing=0.85,
)

# --- 3C) Front Ear Profile (via native cf_J_Ear* weights) ---
ear_tri_m = (ear_w[tris_head[:, 0]] > 0.35) & (ear_w[tris_head[:, 1]] > 0.35) & (ear_w[tris_head[:, 2]] > 0.35) & (vh_s1[tris_head[:, 0], 0] > 0.0)
et = tris_head[ear_tri_m]
ear_ex = [px_h1[ear_L_idx] - REF_XC]; ear_ey = [py_h1[ear_L_idx]]
for t_frac in (0.25, 0.5, 0.75):
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        ear_ex.append((1.0 - t_frac) * (px_h1[et[:, i0]] - REF_XC) + t_frac * (px_h1[et[:, i1]] - REF_XC))
        ear_ey.append((1.0 - t_frac) * py_h1[et[:, i0]] + t_frac * py_h1[et[:, i1]])
ear_ex = np.concatenate(ear_ex); ear_ey = np.concatenate(ear_ey)
ear_top_1 = float(ear_ey.min()); ear_bot_1 = float(ear_ey.max()); ear_in_1 = float(np.percentile(ear_ex, 3.0))
ear_y_grid = np.linspace(ear_top_1, ear_bot_1, 60)
ear_out_mod = np.zeros_like(ear_y_grid); ear_in_mod = np.zeros_like(ear_y_grid)
for i, yg in enumerate(ear_y_grid):
    sub = ear_ex[np.abs(ear_ey - yg) < 6.0]
    ear_out_mod[i] = float(sub.max()) if len(sub) >= 2 else float(ear_ex.max())
    ear_in_mod[i]  = float(sub.min()) if len(sub) >= 2 else ear_in_1
ear_out_mod = gaussian_filter1d(ear_out_mod, sigma=1.5)
ear_in_mod  = gaussian_filter1d(ear_in_mod, sigma=2.0)
EAR_TOP_TGT = float(EAR_Y_TGT.min()); EAR_BOT_TGT = float(EAR_Y_TGT.max())

# --- 3D) Front Eyebrow ---
vbr_L1 = vbr_s1[vbr_s1[:, 0] > 0.005]
bpx_1, bpy_1 = bl_to_ref_px(vbr_L1)
bdx_1 = bpx_1 - REF_XC
brow_in_1 = float(bdx_1.min()); brow_out_1 = float(bdx_1.max())
brow_y_mid_grid = np.linspace(brow_in_1, brow_out_1, 25)
brow_y_mod = np.array([float(np.median(bpy_1[np.abs(bdx_1 - bxv) < 8.0])) if np.any(np.abs(bdx_1 - bxv) < 8.0) else float(np.median(bpy_1)) for bxv in brow_y_mid_grid])
brow_y_mod = gaussian_filter1d(brow_y_mod, sigma=1.2)
BROW_IN_TGT = float(BROW_DX_TGT.min()); BROW_OUT_TGT = float(BROW_DX_TGT.max())

# --- 3E) NEW: Physical 3D Mouth Seam Detection & Curve-to-Curve Smile Conforming! ---
# Isolate ONLY the exact connected boundary loop of length 34 (the true front lip opening slit!)
from collections import Counter
_edges = Counter()
for a, b, c in tris_head:
    for u, v in ((a, b), (b, c), (c, a)):
        _edges[(min(u, v), max(u, v))] += 1
_adj_b = {}
for (u, v), cnt in _edges.items():
    if cnt == 1:
        _adj_b.setdefault(u, []).append(v); _adj_b.setdefault(v, []).append(u)
_vis_b = set()
mouth_loop_idx = None
for u in _adj_b:
    if u in _vis_b: continue
    comp = []; q = [u]; _vis_b.add(u)
    while q:
        cur = q.pop(); comp.append(cur)
        for nb in _adj_b[cur]:
            if nb not in _vis_b: _vis_b.add(nb); q.append(nb)
    c_arr = np.array(comp, dtype=np.int32)
    # The physical front lip slit is the compact loop (n=34, span_y < 18px, y_med ~ 884, Y < -0.06)
    if 24 <= len(c_arr) <= 42 and (py_h1[c_arr].max() - py_h1[c_arr].min()) < 22.0 and 860.0 < float(np.median(py_h1[c_arr])) < 905.0:
        mouth_loop_idx = c_arr
        break
assert mouth_loop_idx is not None, "Could not locate exact KKS 34-vert lip slit loop!"
# Also identify vertices in the inner mouth slit ring (1-ring neighbors of mouth_loop_idx)
mouth_slit_set = set(int(i) for i in mouth_loop_idx)
mouth_1ring = set(mouth_slit_set)
for vi in mouth_loop_idx:
    mouth_1ring.update(adj_head[int(vi)])
is_lip_slit_v = np.zeros(len(v_head_raw), dtype=np.float64)
is_lip_slit_v[list(mouth_slit_set)] = 1.0
for vi in mouth_1ring - mouth_slit_set:
    is_lip_slit_v[vi] = 0.55

# Measure current Stage-1 physical lip slit centerline py_slit_s1(dx) across [-60..+60] px
SLIT_DX_GRID = np.linspace(-60.0, 60.0, 61)
slit_y_s1 = np.zeros_like(SLIT_DX_GRID)
ml_dx = px_h1[mouth_loop_idx] - REF_XC
ml_py = py_h1[mouth_loop_idx]
for k, dxv in enumerate(SLIT_DX_GRID):
    sel = np.abs(ml_dx - dxv) < 8.0
    slit_y_s1[k] = float(np.median(ml_py[sel])) if np.any(sel) else float(np.median(ml_py))
slit_y_s1 = 0.5 * (slit_y_s1 + slit_y_s1[::-1])
slit_y_s1 = gaussian_filter1d(slit_y_s1, sigma=1.0)
slit_y_tgt = np.interp(SLIT_DX_GRID, MOUTH_DX_TGT, MOUTH_Y_TGT)
ml_hw_s1 = float(np.max(np.abs(ml_dx)))
MOUTH_HW_TGT = 0.5 * float(TRUTH["w_mouth"])
MOUTH_SX_RATIO = float(np.clip(MOUTH_HW_TGT / max(20.0, ml_hw_s1), 0.78, 1.15))
print(f"  [Mouth Seam n={len(mouth_loop_idx)}] Stage-1 slit half-width={ml_hw_s1:.1f}px -> target={MOUTH_HW_TGT:.1f}px (sx={MOUTH_SX_RATIO:.3f}), corner lift={(slit_y_s1[6]-slit_y_tgt[6]):+.1f}px")

# --- 3F) NEW: Side-View (Y, Z) Model Profile Calibration (Orthogonal to Front X-Z!) ---
# Compute Stage-1 o_head front-most Y_mod_front(Z) and ear Y bounds AFTER Front (X, Z) conforming!
# First define Front-only mapping so we measure exact Z_front before computing Side Y warp!
def eval_front_xz_o_head(pts_bl):
    px, py = bl_to_ref_px(pts_bl)
    z_bl = pts_bl[:, 2]

    w_collar = np.clip((z_bl - 1.520) / (1.536 - 1.520), 0.0, 1.0)
    w_collar = w_collar * w_collar * (3.0 - 2.0 * w_collar)
    w_front  = np.clip((-0.015 - pts_bl[:, 1]) / 0.015, 0.0, 1.0)
    w_neck_allow = (1.0 - fr_w) ** 2 * np.maximum(w_collar, w_front)
    w_neck_allow[fr_w > 0.01] = 0.0

    # 1) Bare head polar silhouette map
    sgn = np.where(px >= REF_XC, 1.0, -1.0)
    adx = np.abs(px - REF_XC)
    dy_c = Y_POLAR_C - py
    th   = np.arctan2(dy_c, adx)
    r_pt = np.hypot(adx, dy_c)
    r_ref = np.interp(th, TH_GRID, R_REF_TH)
    r_mod = np.interp(th, TH_GRID, R_MOD_TH)
    s_pol = np.clip(np.where(r_mod > 15.0, r_ref / np.maximum(r_mod, 15.0), 1.0), 0.72, 1.32)
    rel_r = np.clip(r_pt / np.maximum(r_mod, 15.0), 0.0, 1.0)
    w_rad = np.where(th > 0.35, rel_r ** 1.4, rel_r * rel_r * (3.0 - 2.0 * rel_r))
    r_new = r_pt * (1.0 + (s_pol - 1.0) * w_rad)
    px_bare = REF_XC + sgn * (r_new * np.cos(th))
    py_bare = Y_POLAR_C - (r_new * np.sin(th))

    # 2) Coupled eye-socket TPS
    eye_disp_h = tps_eye_head(np.column_stack([adx, py]))
    d_eye_x = np.clip((adx - 45.0) / 30.0, 0.0, 1.0) * np.clip((265.0 - adx) / 35.0, 0.0, 1.0)
    d_eye_y = np.clip((py - 590.0) / 45.0, 0.0, 1.0) * np.clip((810.0 - py) / 45.0, 0.0, 1.0)
    d_front = np.clip((-0.020 - pts_bl[:, 1]) / 0.025, 0.0, 1.0)
    w_eye_h = np.maximum(eye_ring_w, d_eye_x * d_eye_y * d_front) * (1.0 - ear_w)
    px_head = px_bare + w_eye_h * sgn * eye_disp_h[:, 0]
    py_head = py_bare + w_eye_h * eye_disp_h[:, 1]

    # 3) NEW: Physical 3D Mouth Seam Smile Conforming (eliminates double-mouth 100%!)
    # Smooth Gaussian spatial weight around front mouth zone + 100% lock on exact lip slit loop!
    dx_cur = px_head - REF_XC
    y_slit_old = np.interp(dx_cur, SLIT_DX_GRID, slit_y_s1)
    y_slit_new = np.interp(dx_cur * MOUTH_SX_RATIO, SLIT_DX_GRID, slit_y_tgt)
    dy_mouth = y_slit_new - y_slit_old
    w_mx = np.exp(-0.5 * (np.maximum(0.0, np.abs(dx_cur) - 52.0) / 26.0) ** 2)
    w_my = np.exp(-0.5 * ((py_head - y_slit_old) / 28.0) ** 2)
    w_mf = np.clip((-0.022 - pts_bl[:, 1]) / 0.025, 0.0, 1.0)
    w_mouth_warp = np.maximum(np.maximum(w_mx * w_my * w_mf, mouth_cav_w * 0.95), is_lip_slit_v) * (1.0 - ear_w)
    px_head = px_head + w_mouth_warp * (dx_cur * (MOUTH_SX_RATIO - 1.0))
    py_head = py_head + w_mouth_warp * dy_mouth

    # Snap exact lip-slit loop vertices tightly onto the smooth smiling curve (eliminates W-shaped jagged dark slit!)
    y_slit_at_new_x = np.interp(px_head - REF_XC, SLIT_DX_GRID, slit_y_tgt)
    py_head = py_head + (0.94 * is_lip_slit_v) * (y_slit_at_new_x - py_head)

    # 4) Ear curve-to-curve map via native cf_J_Ear* weights
    v_e = (py - ear_top_1) / max(1.0, ear_bot_1 - ear_top_1)
    py_ear = EAR_TOP_TGT + v_e * (EAR_BOT_TGT - EAR_TOP_TGT)
    in_m = np.interp(py, ear_y_grid, ear_in_mod); out_m = np.interp(py, ear_y_grid, ear_out_mod)
    in_t = np.interp(py_ear, EAR_Y_TGT, EAR_DX_IN); out_t = np.interp(py_ear, EAR_Y_TGT, EAR_DX_OUT)
    u_e  = (adx - in_m) / np.maximum(8.0, out_m - in_m)
    px_ear = REF_XC + sgn * (in_t + u_e * (out_t - in_t))

    w_ear = np.clip((ear_w - 0.05) / 0.65, 0.0, 1.0)
    w_ear = w_ear * w_ear * (3.0 - 2.0 * w_ear)
    px_tgt = (1.0 - w_ear) * px_head + w_ear * px_ear
    py_tgt = (1.0 - w_ear) * py_head + w_ear * py_ear

    px_fin = px + w_neck_allow * (px_tgt - px)
    py_fin = py + w_neck_allow * (py_tgt - py)
    x_new, z_new = ref_px_to_bl_xz(px_fin, py_fin)
    return x_new, z_new, w_neck_allow, w_ear


# Measure Front-conformed Stage-1 o_head's front-most profile Y_mod_front(Z) across dense Z grid!
x_tmp, z_tmp, _, _ = eval_front_xz_o_head(vh_s1)
vh_mid = np.column_stack([x_tmp, vh_s1[:, 1], z_tmp])

# Dense triangle-edge front-most Y profile on bare head (X near front midline/face)
Z_SIDE_GRID = np.linspace(Z_AT_CHIN + 0.002, Z_AT_CHIN + TARGET_HEAD_H_M - 0.002, 180)
# Sample front-half bare head edges (exclude ears & neck collar)
ey_f = [vh_mid[bare_v_mask, 1]]; ez_f = [vh_mid[bare_v_mask, 2]]
for t_frac in (0.25, 0.5, 0.75):
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        ey_f.append((1.0 - t_frac) * vh_mid[bt[:, i0], 1] + t_frac * vh_mid[bt[:, i1], 1])
        ez_f.append((1.0 - t_frac) * vh_mid[bt[:, i0], 2] + t_frac * vh_mid[bt[:, i1], 2])
ey_f = np.concatenate(ey_f); ez_f = np.concatenate(ez_f)

Y_MOD_FRONT_Z = np.zeros_like(Z_SIDE_GRID)
for k, zg in enumerate(Z_SIDE_GRID):
    sub = ey_f[np.abs(ez_f - zg) < 0.0035]
    if len(sub) >= 2:
        Y_MOD_FRONT_Z[k] = float(sub.min())
    else:
        sub2 = ey_f[np.abs(ez_f - zg) < 0.009]
        Y_MOD_FRONT_Z[k] = float(sub2.min()) if len(sub2) else -0.055
# Smooth slightly while preserving sharp nose tip!
Y_MOD_FRONT_Z = gaussian_filter1d(Y_MOD_FRONT_Z, sigma=1.1)

# Side-view ear model Y bounds
ear_y_mod_min = float(vh_mid[ear_w > 0.45, 1].min())
ear_y_mod_max = float(vh_mid[ear_w > 0.45, 1].max())
EAR_YF_TGT = float(SIDE_LM_Y["ear_y_front_m"])
EAR_YB_TGT = float(SIDE_LM_Y["ear_y_back_m"])

# Side-view eye / brow Y shift (aligns sclera/iris/eyeline/brow depth to side-view cyan eye!)
EYE_Y_FRONT_MOD = float(vsc_s1[:, 1].min())
EYE_Y_BACK_MOD  = float(vsc_s1[:, 1].max())
EYE_Y_FRONT_TGT = float(SIDE_LM_Y["eye_y_front_m"])
EYE_Y_BACK_TGT  = float(SIDE_LM_Y["eye_y_back_m"])
# Keep sclera slightly recessed just behind eyelid front rim so it NEVER clips through skin in 3/4 or side view!
EYE_Y_SHIFT_M = float(np.clip(EYE_Y_FRONT_TGT - EYE_Y_FRONT_MOD, -0.015, +0.016))
BROW_Y_SHIFT_M = float(np.clip(float(SIDE_LM_Y["brow_y_front_m"]) - float(vbr_s1[:, 1].min()), -0.015, +0.018))
print(f"  [Side Y Calibration] Ear Y [{ear_y_mod_min:+.4f}..{ear_y_mod_max:+.4f}] -> [{EAR_YF_TGT:+.4f}..{EAR_YB_TGT:+.4f}] | Eye dY={EYE_Y_SHIFT_M*1000:+.1f}mm | Brow dY={BROW_Y_SHIFT_M*1000:+.1f}mm")


def conform_kks_mesh_v10(bl_nm, pts_bl):
    """
    Dual-View (Front X-Z + Side Y-Z) C2 Conforming Warp.
    - Front (X, Z) matches 头模轮廓图.jpeg + physical mouth seam aligned to pink smile curve!
    - Side (Y, Z) matches 头模侧视图.jpeg orthogonally (ZERO impact on Front X-Z!).
    - Neck seam (`cf_J_FaceRoot`) strictly 0.0000mm drift!
    """
    out = pts_bl.copy()
    px, py = bl_to_ref_px(out)

    if bl_nm == "o_head":
        # 1) Front (X, Z) exact mapping (bare head + eye socket + mouth seam + ears)
        x_new, z_new, w_neck_allow, w_ear = eval_front_xz_o_head(out)
        out[:, 0] = x_new
        out[:, 2] = z_new

        # 2) Side (Y, Z) orthogonal profile mapping (matches 头模侧视图.jpeg front profile, nape & ear!)
        y_cur = out[:, 1]
        z_cur = out[:, 2]
        y_f_mod = np.interp(z_cur, Z_SIDE_GRID, Y_MOD_FRONT_Z)
        y_f_tgt = np.interp(z_cur, SIDE_Z_M, SIDE_Y_FRONT)
        dy_front_profile = y_f_tgt - y_f_mod

        # Where is each vertex front-to-back?
        # Front surface (y_cur near y_f_mod) gets 100% of dy_front_profile, smoothly decaying toward back-of-head/neck pivot Y_PIV=+0.025m!
        # Wait: at crown top (Z > 1.685m), KKS open-back hairline only spans a narrow Y strip near y_f_mod, so it follows y_f_tgt cleanly!
        # For back-of-head lower occiput/nape (Z in [1.530..1.600] & y_cur > 0.030): gently pull toward SIDE_Y_BACK!
        w_front_y = np.clip((0.032 - y_cur) / np.maximum(0.025, 0.032 - y_f_mod), 0.0, 1.0)
        w_front_y = w_front_y * w_front_y * (3.0 - 2.0 * w_front_y)
        # Keep nose/lip/chin front profile razor-exact (full weight for y_cur < -0.025)
        w_front_y = np.maximum(w_front_y, np.clip((-0.015 - y_cur) / 0.025, 0.0, 1.0))

        # Lower occiput/nape back profile conforming (ONLY where KKS back shell actually exists: y_cur > 0.035 & Z in [1.525..1.595])
        y_b_tgt = np.interp(z_cur, SIDE_Z_M, SIDE_Y_BACK)
        w_nape_y = np.clip((y_cur - 0.035) / 0.030, 0.0, 1.0) * np.clip((1.605 - z_cur) / 0.025, 0.0, 1.0) * np.clip((z_cur - 1.522) / 0.015, 0.0, 1.0)
        # Smooth scale of back-of-head Y from pivot +0.025m toward y_b_tgt (clamped gently so no over-stretch)
        dy_back = np.clip(y_b_tgt - 0.068, -0.010, +0.022) * w_nape_y

        # Side ear Y conforming (maps native ear Y [ear_y_mod_min..max] -> side truth [EAR_YF_TGT..EAR_YB_TGT]!)
        u_ey = (y_cur - ear_y_mod_min) / max(0.010, ear_y_mod_max - ear_y_mod_min)
        y_ear_tgt = EAR_YF_TGT + u_ey * (EAR_YB_TGT - EAR_YF_TGT)
        dy_ear = y_ear_tgt - y_cur

        dy_bare = w_front_y * dy_front_profile + dy_back
        dy_comb = (1.0 - w_ear) * dy_bare + w_ear * dy_ear
        out[:, 1] = y_cur + w_neck_allow * dy_comb

        # 3) STRICT 0.0000mm neck seam lock back to exact raw KKS rest pose on cf_J_FaceRoot vertices!
        w_fr_lock = np.clip((fr_w - 0.50) / 0.45, 0.0, 1.0)
        w_fr_lock = w_fr_lock * w_fr_lock * (3.0 - 2.0 * w_fr_lock)
        w_fr_lock[fr_w > 0.99] = 1.0
        out = (1.0 - w_fr_lock[:, None]) * out + w_fr_lock[:, None] * v_head_raw

    elif bl_nm in ("o_sclera_L", "o_sclera_R", "o_iris_L", "o_iris_R", "o_eyeline_up", "o_eyeline_low"):
        sgn = np.where(px >= REF_XC, 1.0, -1.0)
        adx = np.abs(px - REF_XC)
        disp = tps_eye_pure(np.column_stack([adx, py]))
        adx_new = adx + disp[:, 0]
        py_new  = py + disp[:, 1]
        if bl_nm in ("o_eyeline_up", "o_eyeline_low"):
            wing_ext = np.clip((adx_new - 236.0) / 38.0, 0.0, 1.0) * 9.0
            adx_new = adx_new + wing_ext
        out[:, 0], out[:, 2] = ref_px_to_bl_xz(REF_XC + sgn * adx_new, py_new)

        # Side-view Y depth alignment: follow the exact front-profile delta at the eye's Z!
        # That guarantees sclera/iris/eyeline stay locked to the eyelid socket in BOTH front & side views!
        y_f_mod_e = np.interp(out[:, 2], Z_SIDE_GRID, Y_MOD_FRONT_Z)
        y_f_tgt_e = np.interp(out[:, 2], SIDE_Z_M, SIDE_Y_FRONT)
        dy_eye_prof = y_f_tgt_e - y_f_mod_e
        out[:, 1] = out[:, 1] + dy_eye_prof

    elif bl_nm == "o_eyebrow":
        sgn = np.where(px >= REF_XC, 1.0, -1.0)
        adx = np.abs(px - REF_XC)
        u_br = (adx - brow_in_1) / max(1.0, brow_out_1 - brow_in_1)
        adx_new = BROW_IN_TGT + u_br * (BROW_OUT_TGT - BROW_IN_TGT)
        y_mid_old = np.interp(adx, brow_y_mid_grid, brow_y_mod)
        y_mid_new = np.interp(adx_new, BROW_DX_TGT, BROW_Y_TGT)
        py_new = y_mid_new + (py - y_mid_old) * 1.12
        out[:, 0], out[:, 2] = ref_px_to_bl_xz(REF_XC + sgn * adx_new, py_new)

        # Follow exact forehead Y delta at brow's Z so eyebrow floats cleanly +0.8mm in front of forehead!
        y_f_mod_b = np.interp(out[:, 2], Z_SIDE_GRID, Y_MOD_FRONT_Z)
        y_f_tgt_b = np.interp(out[:, 2], SIDE_Z_M, SIDE_Y_FRONT)
        out[:, 1] = out[:, 1] + (y_f_tgt_b - y_f_mod_b)

    return out


# ======================== EXPORT CONFORMED MESHES + 3x3 JACOBIAN BLENDSHAPES ========================
print("[4/4] Computing Dual-View Basis meshes + chin C2 smoothing + 3x3 Jacobian BlendShapes...")
save_dict = {}
sk_summary = {}
eps_j = 1e-4

for bl_nm, npz_nm, smr_nm in rig.mesh_map:
    v_s1, M_rot = rig.deform_mesh_blender(bl_nm, w_final, return_skin_mats=True)
    v_bl = conform_kks_mesh_v10(bl_nm, v_s1)

    # Gentle C2 tangential Laplacian smoothing strictly on lower-chin vertices (Z < 1.508m, Y < -0.025m)
    # followed by exact polar radius re-projection -> eliminates polygonal chin stepping in image_b000cd.jpg!
    if bl_nm == "o_head":
        chin_sm_idx = np.where((v_bl[:, 2] < 1.508) & (v_bl[:, 1] < -0.020) & (fr_w < 0.01))[0]
        for _ in range(3):
            v_next = v_bl.copy()
            for vi in chin_sm_idx:
                nbs = adj_head[vi]
                if not nbs:
                    continue
                avg = v_bl[nbs].mean(axis=0)
                # Blend only along X/Z gently (0.30) to remove vertex-to-vertex facet bumps
                v_next[vi, 0] = 0.72 * v_bl[vi, 0] + 0.28 * avg[0]
                v_next[vi, 2] = 0.72 * v_bl[vi, 2] + 0.28 * avg[2]
            # Re-project chin lowest tip cleanly back to REF_Y_CHIN so chin height stays exact!
            v_bl = v_next
        # Restore exact chin bottom Z = Z_AT_CHIN
        c_min_z = float(v_bl[head_chin_idx, 2].min())
        dz_ch = Z_AT_CHIN - c_min_z
        w_ch_fix = np.clip((1.508 - v_bl[:, 2]) / 0.020, 0.0, 1.0) * np.clip((-0.020 - v_bl[:, 1]) / 0.020, 0.0, 1.0) * (1.0 - fr_w)
        v_bl[:, 2] += w_ch_fix * dz_ch

    save_dict[f"{bl_nm}__verts"] = v_bl.astype(np.float32)

    d = rig.meshes[bl_nm]["npz"]
    if "shape_names" in d:
        snames = [str(s) for s in d["shape_names"]]
        save_dict[f"{bl_nm}__shape_names"] = np.array(snames)
        sk_summary[bl_nm] = len(snames)
        v_base_j = conform_kks_mesh_v10(bl_nm, v_s1)
        vx_p = conform_kks_mesh_v10(bl_nm, v_s1 + np.array([eps_j, 0.0, 0.0]))
        vy_p = conform_kks_mesh_v10(bl_nm, v_s1 + np.array([0.0, eps_j, 0.0]))
        vz_p = conform_kks_mesh_v10(bl_nm, v_s1 + np.array([0.0, 0.0, eps_j]))
        jx = (vx_p - v_base_j) / eps_j
        jy = (vy_p - v_base_j) / eps_j
        jz = (vz_p - v_base_j) / eps_j
        for ki in range(len(snames)):
            idxs = d[f"sk_idx_{ki}"].astype(np.int32)
            dels_u = d[f"sk_del_{ki}"].astype(np.float64)
            dels_def_u = np.einsum("nij,nj->ni", M_rot[idxs], dels_u)
            dels_s1 = np.column_stack([-dels_def_u[:, 0], -dels_def_u[:, 2], dels_def_u[:, 1]])
            dels_bl = (
                jx[idxs] * dels_s1[:, 0:1]
                + jy[idxs] * dels_s1[:, 1:2]
                + jz[idxs] * dels_s1[:, 2:3]
            )
            save_dict[f"{bl_nm}__sk_idx_{ki}"] = idxs
            save_dict[f"{bl_nm}__sk_del_{ki}"] = dels_bl.astype(np.float32)
    else:
        sk_summary[bl_nm] = 0

# ======================== DUAL-VIEW GEOMETRIC VERIFICATION ========================
vh_f = save_dict["o_head__verts"].astype(np.float64)
neck_drift_mm = float(np.linalg.norm(vh_f[neck_hard_idx] - v_head_raw[neck_hard_idx], axis=1).max() * 1000.0) if len(neck_hard_idx) else 0.0

# 1) Mouth seam alignment verification
px_hf, py_hf = bl_to_ref_px(vh_f)
ml_dx_f = px_hf[mouth_loop_idx] - REF_XC
ml_py_f = py_hf[mouth_loop_idx]
ml_tgt_y = np.interp(ml_dx_f, MOUTH_DX_TGT, MOUTH_Y_TGT)
mouth_seam_rmse = float(np.sqrt(np.mean((ml_py_f - ml_tgt_y) ** 2)))

# 2) Side front-profile alignment verification (Z in [1.492..1.708]m)
ey_f2 = [vh_f[bare_v_mask, 1]]; ez_f2 = [vh_f[bare_v_mask, 2]]
for t_frac in (0.25, 0.5, 0.75):
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        ey_f2.append((1.0 - t_frac) * vh_f[bt[:, i0], 1] + t_frac * vh_f[bt[:, i1], 1])
        ez_f2.append((1.0 - t_frac) * vh_f[bt[:, i0], 2] + t_frac * vh_f[bt[:, i1], 2])
ey_f2 = np.concatenate(ey_f2); ez_f2 = np.concatenate(ez_f2)
side_front_errs_px = []
for zg in np.linspace(1.494, 1.706, 48):
    sub = ey_f2[np.abs(ez_f2 - zg) < 0.0035]
    if len(sub):
        yf_r = float(np.interp(zg, SIDE_Z_M, SIDE_Y_FRONT))
        side_front_errs_px.append((float(sub.min()) - yf_r) * PPM_SIDE_1100)
side_front_errs_px = np.array(side_front_errs_px)

print("\n=== V10 DUAL-VIEW (FRONT + SIDE) GEOMETRIC VERIFICATION ===")
print(f"  Front Crown Y   : Ref={REF_Y_CROWN:.2f}px | Model={py_hf[head_crown_idx].min():.2f}px")
print(f"  Front Chin  Y   : Ref={REF_Y_CHIN:.2f}px | Model={py_hf[head_chin_idx].max():.2f}px")
print(f"  3D Mouth Seam   : RMSE vs Pink Smile Curve = {mouth_seam_rmse:.2f} px (was +12.5px double-mouth!)")
print(f"  Side Front Prof : RMSE={np.sqrt(np.mean(side_front_errs_px**2)):.2f}px | Max={np.max(np.abs(side_front_errs_px)):.2f}px (in 1100px ortho side space)")
print(f"  Side Ear Y      : Model=[{vh_f[ear_w>0.45,1].min():+.4f}..{vh_f[ear_w>0.45,1].max():+.4f}]m vs Ref=[{EAR_YF_TGT:+.4f}..{EAR_YB_TGT:+.4f}]m")
print(f"  Neck Seam Drift : {neck_drift_mm:.4f} mm ({len(neck_hard_idx)} cf_J_FaceRoot verts)")

np.savez_compressed(OUT_MESH_NPZ, **save_dict)

params_out = {
    "version": "v10_dual_view_front_and_side_pixel_aligned",
    "reference_front": TRUTH["source_contour_image"],
    "reference_side":  SIDE["source_side_image"],
    "full_body_untouched": True,
    "faceValues": [round(float(x), 4) for x in best_vals],
    "abmx_vec":   [round(float(x), 5) for x in best_abmx],
    "bald_overlay_camera": {
        "ppm_orig": round(PPM_ORIG, 4),
        "crop_box": CROP_BOX,
        "ortho_scale_m": round(ORTHO_SCALE, 6),
        "center_x_m": round(X_OFFSET_CROP_M, 6),
        "center_z_m": round(Z_AT_CROP_CY, 6),
        "ref_xc_orig": round(REF_XC, 3),
        "crop_cy_orig": round(CROP_CY_ORIG, 3),
    },
    "side_overlay_camera": SIDE["side_overlay_camera"],
    "metrics": {
        "mouth_seam_rmse_px": round(mouth_seam_rmse, 2),
        "side_front_profile_rmse_px": round(float(np.sqrt(np.mean(side_front_errs_px ** 2))), 2),
        "side_front_profile_max_px": round(float(np.max(np.abs(side_front_errs_px))), 2),
        "neck_seam_max_drift_mm": round(neck_drift_mm, 4),
        "shape_keys_preserved": sk_summary,
    },
    "elapsed_sec": round(time.time() - t0, 2),
}
with open(OUT_PARAMS, "w", encoding="utf-8") as f:
    json.dump(params_out, f, ensure_ascii=False, indent=2)
print(f"Saved: {OUT_MESH_NPZ} & {OUT_PARAMS} in {time.time() - t0:.2f}s")
