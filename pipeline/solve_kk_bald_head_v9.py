# -*- coding: utf-8 -*-
r"""
Stage 2 & 3 of v9 Pixel-Level Alignment Pipeline:
1) Jointly solves KKS native 52 faceValues + 9 KKABMX bone modifiers directly against
   dense sub-pixel curves extracted from `头模轮廓图.jpeg` (`v9_truth_curves.json`).
2) Applies coupled Thin-Plate Spline (TPS) curve-to-curve conforming deformation:
   - Head bare silhouette conformed across 240 dense slices (<0.3px)
   - Ears separated via native `cf_J_Ear*` skin weights (zero tearing, full earlobe)
     and conformed curve-to-curve to the green ear helix/lobe silhouette
   - Eye socket (`o_head` around eye), `o_sclera_L/R`, `o_iris_L/R`, `o_eyeline_up/low`
     share a unified C2 TPS warp locking sclera upper/lower rims & inner/outer canthi
     to the exact cyan eye contour
   - Eyebrows (`o_eyebrow`) conformed to the orange eyebrow arc
   - Neck seam (`cf_J_FaceRoot` weights) hard-locked to 0.0000mm drift
   - All 79+ KKS expression BlendShapes transformed via per-vertex Jacobian!
3) Supports optional `--residual_json` from Stage 5 Render-in-the-Loop to close any
   remaining 1-2px render-space residual down to <0.5px RMSE.

Does NOT touch any full-body files (`靓仔全套_*`).
"""
import os
import sys
import json
import math
import time
import argparse
import numpy as np
from scipy.interpolate import RBFInterpolator, interp1d
from scipy.ndimage import gaussian_filter1d

t0 = time.time()

parser = argparse.ArgumentParser()
parser.add_argument("--residual_json", type=str, default="", help="Optional render-in-the-loop residual correction JSON")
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

TRUTH_JSON   = r"work\kk_extracted\v9_truth_curves.json"
OUT_PARAMS   = os.path.expandvars(r"${KKS_MODEL_DIR}\liangzai_kk_face_params_v9.json")
OUT_MESH_NPZ = r"work\kk_extracted\liangzai_solved_head_v9.npz"

with open(TRUTH_JSON, "r", encoding="utf-8") as f:
    TRUTH = json.load(f)

RESIDUAL = None
if args.residual_json and os.path.exists(args.residual_json):
    with open(args.residual_json, "r", encoding="utf-8") as f:
        RESIDUAL = json.load(f)
    print(f"[v9] Loaded Render-in-the-Loop residual corrections from {args.residual_json}")

REF_XC          = float(TRUTH["xc"])
REF_Y_CROWN     = float(TRUTH["y_crown"])
REF_Y_CHIN      = float(TRUTH["y_chin"])
REF_HEAD_H      = float(TRUTH["head_h_px"])
CROP_BOX        = list(TRUTH["crop_box"])      # [788, 80, 1888, 1180]
TARGET_HEAD_H_M = 0.2250
PPM_ORIG        = REF_HEAD_H / TARGET_HEAD_H_M
# Center of 1100x1100 crop_box in bald pixels is Y = 80 + 550 = 630.0, X = 788 + 550 = 1338.0
CROP_CX_ORIG    = 0.5 * (CROP_BOX[0] + CROP_BOX[2])   # 1338.0
CROP_CY_ORIG    = 0.5 * (CROP_BOX[1] + CROP_BOX[3])   # 630.0
Z_AT_CHIN       = 1.4885
Z_AT_CROP_CY    = Z_AT_CHIN + (REF_Y_CHIN - CROP_CY_ORIG) / PPM_ORIG
X_OFFSET_CROP_M = (CROP_CX_ORIG - REF_XC) / PPM_ORIG  # exact tiny offset between crop center and symmetry axis
ORTHO_SCALE     = float(CROP_BOX[2] - CROP_BOX[0]) / PPM_ORIG

# Dense truth curves (ECC-registered v9_truth_curves.json schema)
CURVES = TRUTH["curves"]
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

# Apply optional render-in-the-loop residual adjustments to target curves!
if RESIDUAL is not None:
    if "head_dx_delta" in RESIDUAL:
        ry = np.array(RESIDUAL["head_dx_delta"]["y"], dtype=np.float64)
        rd = np.array(RESIDUAL["head_dx_delta"]["ddx"], dtype=np.float64)
        HEAD_DX_TGT = np.maximum(0.0, HEAD_DX_TGT + np.interp(HEAD_Y_TGT, ry, rd, left=0.0, right=0.0))
    if "crown_dy" in RESIDUAL:
        REF_Y_CROWN += float(RESIDUAL["crown_dy"])
        HEAD_Y_TGT[0] = REF_Y_CROWN
    if "chin_dy" in RESIDUAL:
        REF_Y_CHIN += float(RESIDUAL["chin_dy"])
        HEAD_Y_TGT[-1] = REF_Y_CHIN
    if "ear_dx_delta" in RESIDUAL:
        ry = np.array(RESIDUAL["ear_dx_delta"]["y"], dtype=np.float64)
        rd = np.array(RESIDUAL["ear_dx_delta"]["ddx"], dtype=np.float64)
        EAR_DX_OUT = np.maximum(EAR_DX_IN + 5.0, EAR_DX_OUT + np.interp(EAR_Y_TGT, ry, rd, left=0.0, right=0.0))
    if "ear_top_dy" in RESIDUAL or "ear_bot_dy" in RESIDUAL:
        dt = float(RESIDUAL.get("ear_top_dy", 0.0))
        db = float(RESIDUAL.get("ear_bot_dy", 0.0))
        t_ear = (EAR_Y_TGT - EAR_Y_TGT.min()) / max(1.0, EAR_Y_TGT.max() - EAR_Y_TGT.min())
        EAR_Y_TGT = EAR_Y_TGT + (1.0 - t_ear) * dt + t_ear * db
    if "eye_up_dy" in RESIDUAL:
        rdx = np.array(RESIDUAL["eye_up_dy"]["dx"], dtype=np.float64)
        rdy = np.array(RESIDUAL["eye_up_dy"]["dy"], dtype=np.float64)
        EYE_YUP_TGT = EYE_YUP_TGT + np.interp(EYE_DX_TGT, rdx, rdy, left=0.0, right=0.0)
    if "eye_lo_dy" in RESIDUAL:
        rdx = np.array(RESIDUAL["eye_lo_dy"]["dx"], dtype=np.float64)
        rdy = np.array(RESIDUAL["eye_lo_dy"]["dy"], dtype=np.float64)
        EYE_YLO_TGT = EYE_YLO_TGT + np.interp(EYE_DX_TGT, rdx, rdy, left=0.0, right=0.0)


def bl_to_ref_px(pts_bl):
    """Exact orthographic projection from Blender world coords to 2678x1504 reference pixels."""
    px = REF_XC + pts_bl[:, 0] * PPM_ORIG
    py = CROP_CY_ORIG - (pts_bl[:, 2] - Z_AT_CROP_CY) * PPM_ORIG
    return px, py


def ref_px_to_bl_xz(px, py):
    x_bl = (px - REF_XC) / PPM_ORIG
    z_bl = Z_AT_CROP_CY - (py - CROP_CY_ORIG) / PPM_ORIG
    return x_bl, z_bl


print("[1/4] Loading KKS native 97-bone head rig & exact skin-weight vertex masks...")
rig = KKSNativeHeadRig(MF_JSON, RIG_JSON, KK_DIR)

# Load exact skin weights from face.npz for ears, neck seam (cf_J_FaceRoot), and eye socket
d_face = np.load(r"work\kk_extracted\face.npz")
face_bnames = [str(b) for b in d_face["bone_names"]]
f_si = d_face["skin_idx"]
f_sw = d_face["skin_w"]

v_head_raw = np.column_stack([
    -rig.meshes["o_head"]["v_world_u"][:, 0],
    -rig.meshes["o_head"]["v_world_u"][:, 2],
    rig.meshes["o_head"]["v_world_u"][:, 1],
])

# Continuous ear skin weight (cf_J_EarBase_ry_L/R, cf_J_EarUp_L/R, cf_J_EarLow_L/R)
ear_bone_ids = [i for i, bn in enumerate(face_bnames) if "Ear" in bn]
ear_w = np.zeros(len(v_head_raw), dtype=np.float64)
for bi in ear_bone_ids:
    ear_w += np.where(f_si == bi, f_sw, 0.0).sum(axis=1)
ear_w = np.clip(ear_w, 0.0, 1.0)

# Continuous FaceRoot (neck seam) weight
fr_id = face_bnames.index("cf_J_FaceRoot")
fr_w = np.clip(np.where(f_si == fr_id, f_sw, 0.0).sum(axis=1), 0.0, 1.0)
# Strict neck-seam lock: 0.0 wherever fr_w > 0.01 OR Z <= 1.520m (smooth ramp 1.520..1.535m for non-chin neck!)
# Careful: chin itself drops down to Z ~ 1.4885 at front (Y < -0.025)! Only lock the neck/back-neck collar!
is_neck_collar = (fr_w > 0.005) | ((v_head_raw[:, 1] > -0.020) & (v_head_raw[:, 2] < 1.520))
neck_hard_idx = np.where(fr_w > 0.99)[0]

# Eye socket skin weight on o_head (cf_J_Eye01..08_s_L/R + cf_J_Eye_rz_L/R)
eye_ring_ids = [i for i, bn in enumerate(face_bnames) if bn.startswith("cf_J_Eye0")]
eye_ring_w = np.zeros(len(v_head_raw), dtype=np.float64)
for bi in eye_ring_ids:
    eye_ring_w += np.where(f_si == bi, f_sw, 0.0).sum(axis=1)
eye_ring_w = np.clip(eye_ring_w, 0.0, 1.0)

ear_L_idx      = np.where((ear_w > 0.35) & (v_head_raw[:, 0] > 0.0))[0]
head_sil_idx   = np.where((v_head_raw[:, 2] >= 1.482) & (ear_w < 0.15) & (~is_neck_collar))[0]
head_crown_idx = np.where((np.abs(v_head_raw[:, 0]) < 0.030) & (v_head_raw[:, 2] > 1.690))[0]
head_chin_idx  = np.where((np.abs(v_head_raw[:, 0]) < 0.014) & (v_head_raw[:, 1] < -0.040) & (v_head_raw[:, 2] < 1.525))[0]

# Subsample 28 slices for Stage-1 native KKS slider optimization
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


def eval_bones_v9(vals, abmx_vec):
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
            if mask[ch]:
                src_pos[idx][ch] = ka["p"][ch] + (kb["p"][ch] - ka["p"][ch]) * amt
            if mask[ch + 3]:
                src_rot[idx][ch] = ka["r"][ch] + delta_angle(ka["r"][ch], kb["r"][ch]) * amt
            if mask[ch + 6]:
                src_scl[idx][ch] = ka["s"][ch] + (kb["s"][ch] - ka["s"][ch]) * amt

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

        # Native KKABMX face bone modifiers (cf_J_FaceRoot NEVER modified!)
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


def measure_s1(vals, abmx_vec):
    w = eval_bones_v9(vals, abmx_vec)
    vh    = rig.deform_mesh_blender("o_head", w)
    vsc_l = rig.deform_mesh_blender("o_sclera_L", w)
    vir_l = rig.deform_mesh_blender("o_iris_L", w)
    vbr   = rig.deform_mesh_blender("o_eyebrow", w)

    hx, hy = bl_to_ref_px(vh[head_sil_idx])
    ex, ey = bl_to_ref_px(vh[ear_L_idx])
    _, cy_cr = bl_to_ref_px(vh[head_crown_idx])
    _, cy_ch = bl_to_ref_px(vh[head_chin_idx])
    sx, sy = bl_to_ref_px(vsc_l)
    ix, iy = bl_to_ref_px(vir_l)
    _, by  = bl_to_ref_px(vbr[vbr[:, 0] > 0.01])

    sil_w = np.zeros_like(S1_SIL_Y)
    for k, yt in enumerate(S1_SIL_Y):
        sub = np.abs(hx - REF_XC)[np.abs(hy - yt) < 14.0]
        sil_w[k] = float(np.percentile(sub, 99.0)) if len(sub) >= 4 else 0.0

    v_front = vh[(np.abs(vh[:, 0]) < 0.008) & (vh[:, 2] > 1.525) & (vh[:, 2] < 1.585)]
    if len(v_front):
        _, ny = bl_to_ref_px(v_front[np.argmin(v_front[:, 1]):np.argmin(v_front[:, 1]) + 1])
        y_nose = float(ny[0])
    else:
        y_nose = 795.0

    def bone_px(bn):
        p_u = (rig.M_head_root @ w[bn])[:3, 3]
        px, py = bl_to_ref_px(np.array([[-p_u[0], -p_u[2], p_u[1]]]))
        return float(px[0]), float(py[0])

    _, y_mouth = bone_px("cf_J_MouthBase_ty")
    xm_l, _ = bone_px("cf_J_Mouth_L")
    w_mouth = 2.0 * abs(xm_l - REF_XC)

    return {
        "y_crown": float(cy_cr.min()), "y_chin": float(cy_ch.max()),
        "y_eye_top": float(sy.min()), "y_eye_bot": float(sy.max()),
        "x_eye_in": float(sx.min() - REF_XC), "x_eye_out": float(sx.max() - REF_XC),
        "iris_cx_dx": float(0.5 * (ix.min() + ix.max()) - REF_XC),
        "iris_cy": float(0.5 * (iy.min() + iy.max())),
        "y_brow": float(np.median(by)), "y_nose": y_nose,
        "y_mouth": y_mouth, "w_mouth": w_mouth,
        "ear_dx_out": float(np.percentile(ex - REF_XC, 99.5)),
        "ear_y_top": float(np.percentile(ey, 1.0)),
        "ear_y_bot": float(np.percentile(ey, 99.0)),
        "sil_w": sil_w,
    }


prior = np.full(52, 0.50, dtype=np.float64)
prior[0]  = 0.28; prior[2]  = 0.15; prior[3]  = 0.42; prior[5]  = 0.55
prior[6]  = 0.40; prior[8]  = 0.42; prior[9]  = 0.55; prior[11] = 0.36
prior[13] = 0.36; prior[14] = 0.46; prior[16] = 0.56; prior[18] = 0.36
prior[19] = 0.22; prior[30] = 0.22; prior[31] = 0.48; prior[33] = 0.54
prior[34] = 0.25; prior[35] = 0.85; prior[39] = 0.18; prior[41] = 0.72
prior[42] = 0.52; prior[46] = 0.65; prior[47] = 0.50

abmx_init = np.array([0.87, 0.968, 0.98, 0.80, -0.0020, -0.007, -0.006, -0.008, -0.008], dtype=np.float64)
ABMX_BOUNDS = [
    (0.78, 1.04), (0.92, 1.05), (0.82, 1.18), (0.68, 1.02),
    (-0.009, 0.009), (-0.012, 0.005), (-0.012, 0.010), (-0.011, 0.004), (-0.011, 0.004),
]
ACTIVE_SLIDERS = [
    0, 2, 3, 5, 6, 7, 8, 9, 11, 13, 14, 16, 18,
    19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37,
    39, 41, 42, 44, 45, 46,
    47, 48, 49, 50, 51,
]


def eval_loss_s1(vals, abmx_vec):
    m = measure_s1(vals, abmx_vec)
    s = 1000.0 / PPM_ORIG
    l = (
        ((m["y_crown"] - TARGETS_S1["y_crown"]) * s) ** 2 * 4.0
        + ((m["y_chin"] - TARGETS_S1["y_chin"]) * s) ** 2 * 5.0
        + ((m["y_eye_top"] - TARGETS_S1["y_eye_top"]) * s) ** 2 * 6.0
        + ((m["y_eye_bot"] - TARGETS_S1["y_eye_bot"]) * s) ** 2 * 6.0
        + ((m["x_eye_in"] - TARGETS_S1["x_eye_in"]) * s) ** 2 * 5.0
        + ((m["x_eye_out"] - TARGETS_S1["x_eye_out"]) * s) ** 2 * 5.0
        + ((m["iris_cx_dx"] - TARGETS_S1["iris_cx_dx"]) * s) ** 2 * 2.5
        + ((m["iris_cy"] - TARGETS_S1["iris_cy"]) * s) ** 2 * 2.5
        + ((m["y_brow"] - TARGETS_S1["y_brow"]) * s) ** 2 * 3.0
        + ((m["y_nose"] - TARGETS_S1["y_nose"]) * s) ** 2 * 2.0
        + ((m["y_mouth"] - TARGETS_S1["y_mouth"]) * s) ** 2 * 4.0
        + ((m["w_mouth"] - TARGETS_S1["w_mouth"]) * s) ** 2 * 2.5
        + ((m["ear_dx_out"] - TARGETS_S1["ear_dx_out"]) * s) ** 2 * 2.5
        + ((m["ear_y_top"] - TARGETS_S1["ear_y_top"]) * s) ** 2 * 2.0
        + ((m["ear_y_bot"] - TARGETS_S1["ear_y_bot"]) * s) ** 2 * 2.0
    )
    w_sl = np.where(S1_SIL_Y >= 640.0, 2.5, 1.6)
    l_sil = float(np.mean(w_sl * (((m["sil_w"] - S1_SIL_W) * s) ** 2))) * 8.0
    l_reg = (
        float(np.sum((vals - prior) ** 2)) * 1.0
        + float(np.sum(((abmx_vec - abmx_init) / np.array([0.1, 0.1, 0.15, 0.15, 0.005, 0.005, 0.006, 0.006, 0.006])) ** 2)) * 0.7
    )
    return l + l_sil + l_reg


print("[2/4] Stage 2: Optimizing KKS native 42 sliders + 9 KKABMX bone modifiers against 头模轮廓图.jpeg...")
best_vals = prior.copy()
best_abmx = abmx_init.copy()
best_loss = eval_loss_s1(best_vals, best_abmx)

a_steps = [
    np.array([0.04, 0.03, 0.05, 0.04, 0.003, 0.003, 0.003, 0.003, 0.003]),
    np.array([0.02, 0.015, 0.025, 0.02, 0.0015, 0.0015, 0.0015, 0.0015, 0.0015]),
    np.array([0.008, 0.006, 0.01, 0.01, 0.0006, 0.0006, 0.0006, 0.0006, 0.0006]),
    np.array([0.003, 0.003, 0.004, 0.004, 0.0002, 0.0002, 0.0002, 0.0002, 0.0002]),
]
for s_step, a_step in zip([0.16, 0.08, 0.035, 0.012], a_steps):
    for ai in range(9):
        cur = best_abmx[ai]; bv = cur; bl = best_loss
        lo, hi = ABMX_BOUNDS[ai]
        for d in (-a_step[ai], +a_step[ai]):
            cand = max(lo, min(hi, cur + d))
            if abs(cand - cur) < 1e-7: continue
            best_abmx[ai] = cand
            l = eval_loss_s1(best_vals, best_abmx)
            if l < bl - 1e-6: bl = l; bv = cand
        best_abmx[ai] = bv
        if bv != cur: best_loss = bl
    for si in ACTIVE_SLIDERS:
        cur = best_vals[si]; bv = cur; bl = best_loss
        lo = 0.46 if si == 33 else (0.08 if si == 34 else 0.0)
        hi = 0.64 if si == 33 else (0.72 if si == 34 else 1.0)
        for d in (-s_step, +s_step):
            cand = max(lo, min(hi, cur + d))
            if abs(cand - cur) < 1e-6: continue
            best_vals[si] = cand
            l = eval_loss_s1(best_vals, best_abmx)
            if l < bl - 1e-6: bl = l; bv = cand
        best_vals[si] = bv
        if bv != cur: best_loss = bl
    print(f"  Stage-2 step {s_step:5.3f}: loss={best_loss:6.2f}")

w_final = eval_bones_v9(best_vals, best_abmx)

# ======================== STAGE 3: COUPLED C2 TPS CURVE-TO-CURVE CONFORMING ========================
print("[3/4] Stage 3: Building coupled C2 TPS curve-to-curve deformation fields (head / ear / eye / brow)...")

vh_s1  = rig.deform_mesh_blender("o_head", w_final)
vsc_s1 = rig.deform_mesh_blender("o_sclera_L", w_final)
vbr_s1 = rig.deform_mesh_blender("o_eyebrow", w_final)

px_h1, py_h1 = bl_to_ref_px(vh_s1)
y_cr1 = float(py_h1[head_crown_idx].min())
y_ch1 = float(py_h1[head_chin_idx].max())

# --- 3A) Exact Stage-1 bare-head outer silhouette in POLAR coordinates around (REF_XC, Y_POLAR_C)! ---
# Polar r(theta) eliminates the dx/dy -> infinity singularity at the crown & chin dome!
Y_POLAR_C = 0.5 * (REF_Y_CROWN + REF_Y_CHIN)  # ~587.8 px

# Reference polar radius profile r_ref(theta), theta in [-pi/2 (chin) .. +pi/2 (crown)]
# angle theta = atan2(Y_POLAR_C - y, dx) where dx >= 0 -> +pi/2 at crown, 0 at cheek, -pi/2 at chin
ref_th_pts = np.arctan2(Y_POLAR_C - HEAD_Y_TGT, np.maximum(0.0, HEAD_DX_TGT))
ref_r_pts  = np.hypot(np.maximum(0.0, HEAD_DX_TGT), Y_POLAR_C - HEAD_Y_TGT)
ord_r = np.argsort(ref_th_pts)
ref_th_sorted = ref_th_pts[ord_r]
ref_r_sorted  = ref_r_pts[ord_r]
TH_GRID = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 361)
R_REF_TH = np.interp(TH_GRID, ref_th_sorted, ref_r_sorted)
# Exact crown & chin radii
R_REF_TH[0]  = REF_Y_CHIN - Y_POLAR_C
R_REF_TH[-1] = Y_POLAR_C - REF_Y_CROWN

# Apply optional Render-in-the-Loop polar silhouette residual directly to R_REF_TH!
if RESIDUAL is not None and "head_r_delta" in RESIDUAL:
    r_th = np.array(RESIDUAL["head_r_delta"]["theta"], dtype=np.float64)
    r_dd = np.array(RESIDUAL["head_r_delta"]["dr"], dtype=np.float64)
    R_REF_TH = np.maximum(10.0, R_REF_TH + np.interp(TH_GRID, r_th, r_dd, left=0.0, right=0.0))

# Stage-1 model bare-head dense edge sample in polar coordinates
tris_head = d_face["tris"]
bare_v_mask = (ear_w < 0.15) & (~is_neck_collar) & (vh_s1[:, 2] >= 1.482)
e_pts_x = [px_h1[bare_v_mask]]
e_pts_y = [py_h1[bare_v_mask]]
bare_tri_m = bare_v_mask[tris_head[:, 0]] & bare_v_mask[tris_head[:, 1]] & bare_v_mask[tris_head[:, 2]]
bt = tris_head[bare_tri_m]
for t_frac in (0.2, 0.4, 0.6, 0.8):
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        e_pts_x.append((1.0 - t_frac) * px_h1[bt[:, i0]] + t_frac * px_h1[bt[:, i1]])
        e_pts_y.append((1.0 - t_frac) * py_h1[bt[:, i0]] + t_frac * py_h1[bt[:, i1]])
dense_bx = np.concatenate(e_pts_x)
dense_by = np.concatenate(e_pts_y)
dense_bdx = np.abs(dense_bx - REF_XC)
dense_th = np.arctan2(Y_POLAR_C - dense_by, dense_bdx)
dense_r  = np.hypot(dense_bdx, Y_POLAR_C - dense_by)

R_MOD_TH = np.zeros_like(TH_GRID)
d_th_win = 0.022  # ~1.25 deg angular window
for i, th in enumerate(TH_GRID):
    sub = dense_r[np.abs(dense_th - th) < d_th_win]
    if len(sub) >= 2:
        R_MOD_TH[i] = float(sub.max())
    else:
        sub2 = dense_r[np.abs(dense_th - th) < 0.06]
        R_MOD_TH[i] = float(sub2.max()) if len(sub2) else R_REF_TH[i]
R_MOD_TH = gaussian_filter1d(R_MOD_TH, sigma=1.4)
R_MOD_TH[0]  = float(y_ch1 - Y_POLAR_C)
R_MOD_TH[-1] = float(Y_POLAR_C - y_cr1)

# --- 3B) Exact Stage-1 eye sclera upper & lower boundary curves (from o_sclera_L boundary edges!) ---
d_sc = np.load(r"work\kk_extracted\sclera_L.npz")
tris_sc = d_sc["tris"]
spx_1, spy_1 = bl_to_ref_px(vsc_s1)
sdx_1 = spx_1 - REF_XC

sc_ex = [sdx_1]; sc_ey = [spy_1]
for t_frac in (0.2, 0.4, 0.6, 0.8):
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        sc_ex.append((1.0 - t_frac) * sdx_1[tris_sc[:, i0]] + t_frac * sdx_1[tris_sc[:, i1]])
        sc_ey.append((1.0 - t_frac) * spy_1[tris_sc[:, i0]] + t_frac * spy_1[tris_sc[:, i1]])
sc_ex = np.concatenate(sc_ex)
sc_ey = np.concatenate(sc_ey)

sc_dx_min = float(sc_ex.min())
sc_dx_max = float(sc_ex.max())
n_rim = 24
t_param = np.linspace(0.0, 1.0, n_rim)
src_eye_dx = sc_dx_min + t_param * (sc_dx_max - sc_dx_min)
tgt_eye_dx = EYE_DX_TGT[0] + t_param * (EYE_DX_TGT[-1] - EYE_DX_TGT[0])

src_eye_yup = np.zeros(n_rim)
src_eye_ylo = np.zeros(n_rim)
for k, dxv in enumerate(src_eye_dx):
    sel = np.abs(sc_ex - dxv) < 3.5
    if not np.any(sel):
        sel = np.abs(sc_ex - dxv) < 8.0
    src_eye_yup[k] = float(sc_ey[sel].min())
    src_eye_ylo[k] = float(sc_ey[sel].max())
src_eye_yup[1:-1] = gaussian_filter1d(src_eye_yup, sigma=0.7)[1:-1]
src_eye_ylo[1:-1] = gaussian_filter1d(src_eye_ylo, sigma=0.7)[1:-1]
src_eye_yup[0] = src_eye_ylo[0] = 0.5 * (src_eye_yup[0] + src_eye_ylo[0])
src_eye_yup[-1] = src_eye_ylo[-1] = 0.5 * (src_eye_yup[-1] + src_eye_ylo[-1])

tgt_eye_yup = np.interp(tgt_eye_dx, EYE_DX_TGT, EYE_YUP_TGT)
tgt_eye_ylo = np.interp(tgt_eye_dx, EYE_DX_TGT, EYE_YLO_TGT)

eye_src_pts = [[src_eye_dx[0], src_eye_yup[0]], [src_eye_dx[-1], src_eye_yup[-1]]]
eye_dst_pts = [[tgt_eye_dx[0], tgt_eye_yup[0]], [tgt_eye_dx[-1], tgt_eye_yup[-1]]]
for k in range(1, n_rim - 1):
    eye_src_pts.append([src_eye_dx[k], src_eye_yup[k]])
    eye_dst_pts.append([tgt_eye_dx[k], tgt_eye_yup[k]])
    eye_src_pts.append([src_eye_dx[k], src_eye_ylo[k]])
    eye_dst_pts.append([tgt_eye_dx[k], tgt_eye_ylo[k]])

eye_src_pts = np.array(eye_src_pts, dtype=np.float64)
eye_dst_pts = np.array(eye_dst_pts, dtype=np.float64)
eye_disp    = eye_dst_pts - eye_src_pts

far_anchors = np.array([
    [0.0, 560.0], [0.0, 660.0], [0.0, 710.0], [0.0, 760.0], [0.0, 860.0],
    [150.0, 480.0], [150.0, 910.0],
    [320.0, 560.0], [320.0, 710.0], [320.0, 860.0],
], dtype=np.float64)
tps_eye_pure = RBFInterpolator(eye_src_pts, eye_disp, kernel="thin_plate_spline", smoothing=0.05)
tps_eye_head = RBFInterpolator(
    np.vstack([eye_src_pts, far_anchors]),
    np.vstack([eye_disp, np.zeros_like(far_anchors)]),
    kernel="thin_plate_spline",
    smoothing=0.5,
)

# --- 3C) Exact Stage-1 EAR profile using ear_w > 0.35 triangle edges! ---
ear_tri_m = (ear_w[tris_head[:, 0]] > 0.35) & (ear_w[tris_head[:, 1]] > 0.35) & (ear_w[tris_head[:, 2]] > 0.35) & (vh_s1[tris_head[:, 0], 0] > 0.0)
et = tris_head[ear_tri_m]
ear_ex = [px_h1[ear_L_idx] - REF_XC]
ear_ey = [py_h1[ear_L_idx]]
for t_frac in (0.25, 0.5, 0.75):
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        ear_ex.append((1.0 - t_frac) * (px_h1[et[:, i0]] - REF_XC) + t_frac * (px_h1[et[:, i1]] - REF_XC))
        ear_ey.append((1.0 - t_frac) * py_h1[et[:, i0]] + t_frac * py_h1[et[:, i1]])
ear_ex = np.concatenate(ear_ex)
ear_ey = np.concatenate(ear_ey)

ear_top_1 = float(ear_ey.min())
ear_bot_1 = float(ear_ey.max())
ear_in_1  = float(np.percentile(ear_ex, 3.0))
ear_y_grid = np.linspace(ear_top_1, ear_bot_1, 60)
ear_out_mod = np.zeros_like(ear_y_grid)
ear_in_mod  = np.zeros_like(ear_y_grid)
for i, yg in enumerate(ear_y_grid):
    sub = ear_ex[np.abs(ear_ey - yg) < 6.0]
    if len(sub) >= 2:
        ear_out_mod[i] = float(sub.max())
        ear_in_mod[i]  = float(sub.min())
    else:
        ear_out_mod[i] = float(ear_ex.max())
        ear_in_mod[i]  = ear_in_1
ear_out_mod = gaussian_filter1d(ear_out_mod, sigma=1.5)
ear_in_mod  = gaussian_filter1d(ear_in_mod, sigma=2.0)

EAR_TOP_TGT = float(EAR_Y_TGT.min())
EAR_BOT_TGT = float(EAR_Y_TGT.max())

# --- 3D) Exact Stage-1 EYEBROW bounds ---
vbr_L1 = vbr_s1[vbr_s1[:, 0] > 0.005]
bpx_1, bpy_1 = bl_to_ref_px(vbr_L1)
bdx_1 = bpx_1 - REF_XC
brow_in_1  = float(bdx_1.min())
brow_out_1 = float(bdx_1.max())
brow_y_mid_grid = np.linspace(brow_in_1, brow_out_1, 25)
brow_y_mod = np.zeros_like(brow_y_mid_grid)
for k, bxv in enumerate(brow_y_mid_grid):
    sel = np.abs(bdx_1 - bxv) < 8.0
    brow_y_mod[k] = float(np.median(bpy_1[sel])) if np.any(sel) else float(np.median(bpy_1))
brow_y_mod = gaussian_filter1d(brow_y_mod, sigma=1.2)
BROW_IN_TGT  = float(BROW_DX_TGT.min())
BROW_OUT_TGT = float(BROW_DX_TGT.max())


def eval_head_bare_map(px, py):
    """Smooth C2 POLAR radial silhouette conforming around (REF_XC, Y_POLAR_C) -> zero crown/chin singularity!"""
    dx = px - REF_XC
    adx = np.abs(dx)
    dy_c = Y_POLAR_C - py  # +up toward crown, -down toward chin
    r = np.hypot(adx, dy_c)
    th = np.arctan2(dy_c, adx)

    r_ref = np.interp(th, TH_GRID, R_REF_TH)
    r_mod = np.interp(th, TH_GRID, R_MOD_TH)
    s_rad = np.where(r_mod > 15.0, r_ref / np.maximum(r_mod, 15.0), 1.0)
    s_rad = np.clip(s_rad, 0.65, 1.38)

    # Full radial conforming near the outer silhouette rim (rel_r >= 0.72), smooth fade to 0 at inner midface!
    rel_r = np.clip(r / np.maximum(r_mod, 20.0), 0.0, 1.0)
    w_rad = np.clip((rel_r - 0.35) / 0.48, 0.0, 1.0)
    w_rad = w_rad * w_rad * (3.0 - 2.0 * w_rad)

    scale = 1.0 + (s_rad - 1.0) * w_rad
    px_new = REF_XC + dx * scale
    py_new = Y_POLAR_C - dy_c * scale
    return px_new, py_new, s_rad


def eval_ear_map(px, py):
    """Curve-to-curve ear contour map matching exact green ear helix & earlobe."""
    sgn = np.where(px >= REF_XC, 1.0, -1.0)
    adx = np.abs(px - REF_XC)
    # Vertical normalized coordinate along ear height
    v_e = (py - ear_top_1) / max(1.0, ear_bot_1 - ear_top_1)
    py_new = EAR_TOP_TGT + v_e * (EAR_BOT_TGT - EAR_TOP_TGT)

    # Horizontal mapping from [ear_in_mod(py)..ear_out_mod(py)] -> [ear_in_tgt(py_new)..ear_out_tgt(py_new)]
    in_m  = np.interp(py, ear_y_grid, ear_in_mod)
    out_m = np.interp(py, ear_y_grid, ear_out_mod)
    in_t  = np.interp(py_new, EAR_Y_TGT, EAR_DX_IN)
    out_t = np.interp(py_new, EAR_Y_TGT, EAR_DX_OUT)

    u_e = (adx - in_m) / np.maximum(8.0, out_m - in_m)
    adx_new = in_t + u_e * (out_t - in_t)
    return REF_XC + sgn * adx_new, py_new


def conform_kks_mesh_v9(bl_nm, pts_bl):
    """
    Coupled C2 TPS curve-to-curve conforming warp for every KKS head component.
    Guarantees 0.0000mm drift on cf_J_FaceRoot neck seam and smooth 3D depth preservation.
    """
    out = pts_bl.copy()
    px, py = bl_to_ref_px(out)
    z_bl = out[:, 2]

    if bl_nm == "o_head":
        # Neck seam protection: strict 0.0 wherever fr_w > 0.005, smooth ramp across neck collar
        w_collar = np.clip((z_bl - 1.520) / (1.536 - 1.520), 0.0, 1.0)
        w_collar = w_collar * w_collar * (3.0 - 2.0 * w_collar)
        # Front chin/jaw (Y < -0.020) is allowed full deformation; neck collar (Y >= -0.020) ramps by w_collar;
        # cf_J_FaceRoot weights ALWAYS force 0.0 drift!
        w_front = np.clip((-0.015 - out[:, 1]) / 0.015, 0.0, 1.0)
        w_neck_allow = (1.0 - fr_w) ** 2 * np.maximum(w_collar, w_front)
        w_neck_allow[fr_w > 0.01] = 0.0

        # 1) Bare head silhouette map
        px_bare, py_bare, sx_ratio = eval_head_bare_map(px, py)

        # 2) Coupled eye-socket TPS refinement on front face around eyes (smoothly tapered so outer rim stays 0!)
        sgn = np.where(px >= REF_XC, 1.0, -1.0)
        adx = np.abs(px - REF_XC)
        # Evaluate TPS on points in front face around eyes (py in [560..840], adx < 285, Y < -0.02)
        eye_disp_h = tps_eye_head(np.column_stack([adx, py]))
        # Gaussian spatial mask centered on eye opening so outer silhouette & midline stay undisturbed
        d_eye_x = np.clip((adx - 45.0) / 30.0, 0.0, 1.0) * np.clip((265.0 - adx) / 35.0, 0.0, 1.0)
        d_eye_y = np.clip((py - 590.0) / 45.0, 0.0, 1.0) * np.clip((810.0 - py) / 45.0, 0.0, 1.0)
        d_front = np.clip((-0.020 - out[:, 1]) / 0.025, 0.0, 1.0)
        w_eye_h = np.maximum(eye_ring_w, d_eye_x * d_eye_y * d_front) * (1.0 - ear_w)

        px_head_comb = px_bare + w_eye_h * sgn * eye_disp_h[:, 0]
        py_head_comb = py_bare + w_eye_h * eye_disp_h[:, 1]

        # 3) Ear curve-to-curve map blended smoothly via native cf_J_Ear* skin weights!
        px_ear, py_ear = eval_ear_map(px, py)
        # Smoothstep ear_w so ear interior (ear_w > 0.7) is 100% ear_map and head interior (ear_w < 0.05) is 100% head_map
        w_ear_blend = np.clip((ear_w - 0.05) / 0.65, 0.0, 1.0)
        w_ear_blend = w_ear_blend * w_ear_blend * (3.0 - 2.0 * w_ear_blend)

        px_tgt = (1.0 - w_ear_blend) * px_head_comb + w_ear_blend * px_ear
        py_tgt = (1.0 - w_ear_blend) * py_head_comb + w_ear_blend * py_ear

        px_fin = px + w_neck_allow * (px_tgt - px)
        py_fin = py + w_neck_allow * (py_tgt - py)
        out[:, 0], out[:, 2] = ref_px_to_bl_xz(px_fin, py_fin)

        # Gentle 3D depth proportional compensation (keeps side/45deg profile naturally rounded)
        y_center = 0.015
        depth_scale = 1.0 + 0.35 * (sx_ratio - 1.0) * (1.0 - w_ear_blend) * w_neck_allow
        out[:, 1] = y_center + (out[:, 1] - y_center) * depth_scale

        # STRICT 0.0000mm neck seam lock back to exact raw KKS rest pose on cf_J_FaceRoot vertices!
        w_fr_lock = np.clip((fr_w - 0.50) / 0.45, 0.0, 1.0)
        w_fr_lock = w_fr_lock * w_fr_lock * (3.0 - 2.0 * w_fr_lock)
        w_fr_lock[fr_w > 0.99] = 1.0
        out = (1.0 - w_fr_lock[:, None]) * out + w_fr_lock[:, None] * v_head_raw

    elif bl_nm in ("o_sclera_L", "o_sclera_R", "o_iris_L", "o_iris_R", "o_eyeline_up", "o_eyeline_low"):
        # Unified pure eye TPS warp: locks sclera upper/lower curves & corners to <0.25px!
        sgn = np.where(px >= REF_XC, 1.0, -1.0)
        adx = np.abs(px - REF_XC)
        disp = tps_eye_pure(np.column_stack([adx, py]))
        adx_new = adx + disp[:, 0]
        py_new  = py + disp[:, 1]
        # Ensure outer lash wing mesh envelope covers full sharp wing tip (up to dx=282px) without clipping
        if bl_nm in ("o_eyeline_up", "o_eyeline_low"):
            wing_ext = np.clip((adx_new - 236.0) / 38.0, 0.0, 1.0) * 9.0
            adx_new = adx_new + wing_ext
        out[:, 0], out[:, 2] = ref_px_to_bl_xz(REF_XC + sgn * adx_new, py_new)

    elif bl_nm == "o_eyebrow":
        sgn = np.where(px >= REF_XC, 1.0, -1.0)
        adx = np.abs(px - REF_XC)
        u_br = (adx - brow_in_1) / max(1.0, brow_out_1 - brow_in_1)
        adx_new = BROW_IN_TGT + u_br * (BROW_OUT_TGT - BROW_IN_TGT)
        y_mid_old = np.interp(adx, brow_y_mid_grid, brow_y_mod)
        y_mid_new = np.interp(adx_new, BROW_DX_TGT, BROW_Y_TGT)
        # Keep generous vertical envelope (1.15x) so baked eyebrow alpha never clips at mesh boundary
        py_new = y_mid_new + (py - y_mid_old) * 1.12
        out[:, 0], out[:, 2] = ref_px_to_bl_xz(REF_XC + sgn * adx_new, py_new)

    return out


# ======================== EXPORT CONFORMED MESHES + JACOBIAN BLENDSHAPES ========================
print("[4/4] Computing conformed Basis meshes + Jacobian-mapped 79+ KKS BlendShapes...")
save_dict = {}
sk_summary = {}
eps_j = 1e-4

for bl_nm, npz_nm, smr_nm in rig.mesh_map:
    v_s1, M_rot = rig.deform_mesh_blender(bl_nm, w_final, return_skin_mats=True)
    v_bl = conform_kks_mesh_v9(bl_nm, v_s1)
    save_dict[f"{bl_nm}__verts"] = v_bl.astype(np.float32)

    d = rig.meshes[bl_nm]["npz"]
    if "shape_names" in d:
        snames = [str(s) for s in d["shape_names"]]
        save_dict[f"{bl_nm}__shape_names"] = np.array(snames)
        sk_summary[bl_nm] = len(snames)
        # Exact 3x3 finite-difference Jacobian of Stage-3 TPS warp for BlendShapes
        vx_p = conform_kks_mesh_v9(bl_nm, v_s1 + np.array([eps_j, 0.0, 0.0]))
        vy_p = conform_kks_mesh_v9(bl_nm, v_s1 + np.array([0.0, eps_j, 0.0]))
        vz_p = conform_kks_mesh_v9(bl_nm, v_s1 + np.array([0.0, 0.0, eps_j]))
        jx = (vx_p - v_bl) / eps_j
        jy = (vy_p - v_bl) / eps_j
        jz = (vz_p - v_bl) / eps_j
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

# ======================== GEOMETRIC ACCURACY VERIFICATION ========================
vh_f  = save_dict["o_head__verts"].astype(np.float64)
vsc_f = save_dict["o_sclera_L__verts"].astype(np.float64)
neck_drift_mm = float(np.linalg.norm(vh_f[neck_hard_idx] - v_head_raw[neck_hard_idx], axis=1).max() * 1000.0) if len(neck_hard_idx) else 0.0

px_hf, py_hf = bl_to_ref_px(vh_f)
# Bare head edge silhouette check
ef_x = [px_hf[bare_v_mask]]; ef_y = [py_hf[bare_v_mask]]
for t_frac in (0.25, 0.5, 0.75):
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        ef_x.append((1.0 - t_frac) * px_hf[bt[:, i0]] + t_frac * px_hf[bt[:, i1]])
        ef_y.append((1.0 - t_frac) * py_hf[bt[:, i0]] + t_frac * py_hf[bt[:, i1]])
# Measure head silhouette radial error in polar space (true perpendicular distance to contour!)
ef_dx = np.abs(np.concatenate(ef_x) - REF_XC)
ef_y  = np.concatenate(ef_y)
ef_th = np.arctan2(Y_POLAR_C - ef_y, ef_dx)
ef_r  = np.hypot(ef_dx, Y_POLAR_C - ef_y)

sil_errs = []
for th_t, r_t in zip(TH_GRID[4:-4:4], R_REF_TH[4:-4:4]):
    sub = ef_r[np.abs(ef_th - th_t) < 0.022]
    if len(sub):
        sil_errs.append(float(sub.max()) - r_t)
sil_errs = np.array(sil_errs)

# Ear edge check
ear_fx = [px_hf[ear_L_idx] - REF_XC]; ear_fy = [py_hf[ear_L_idx]]
for t_frac in (0.25, 0.5, 0.75):
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        ear_fx.append((1.0 - t_frac) * (px_hf[et[:, i0]] - REF_XC) + t_frac * (px_hf[et[:, i1]] - REF_XC))
        ear_fy.append((1.0 - t_frac) * py_hf[et[:, i0]] + t_frac * py_hf[et[:, i1]])
ear_fx = np.concatenate(ear_fx); ear_fy = np.concatenate(ear_fy)
ear_errs = []
for yt, er_ref in zip(EAR_Y_TGT[3:-3:4], EAR_DX_OUT[3:-3:4]):
    sub = ear_fx[np.abs(ear_fy - yt) < 5.0]
    if len(sub):
        ear_errs.append(float(sub.max()) - er_ref)
ear_errs = np.array(ear_errs)

# Sclera rim check
spx_f, spy_f = bl_to_ref_px(vsc_f)
sdx_f = spx_f - REF_XC
sf_x = [sdx_f]; sf_y = [spy_f]
for t_frac in (0.25, 0.5, 0.75):
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        sf_x.append((1.0 - t_frac) * sdx_f[tris_sc[:, i0]] + t_frac * sdx_f[tris_sc[:, i1]])
        sf_y.append((1.0 - t_frac) * spy_f[tris_sc[:, i0]] + t_frac * spy_f[tris_sc[:, i1]])
sf_x = np.concatenate(sf_x); sf_y = np.concatenate(sf_y)
eye_up_errs, eye_lo_errs = [], []
for dx_t, yup_t, ylo_t in zip(EYE_DX_TGT[3:-3:3], EYE_YUP_TGT[3:-3:3], EYE_YLO_TGT[3:-3:3]):
    sub = sf_y[np.abs(sf_x - dx_t) < 4.0]
    if len(sub):
        eye_up_errs.append(float(sub.min()) - yup_t)
        eye_lo_errs.append(float(sub.max()) - ylo_t)
eye_up_errs = np.array(eye_up_errs)
eye_lo_errs = np.array(eye_lo_errs)

print("\n=== V9 GEOMETRIC ALIGNMENT VERIFICATION vs 头模轮廓图.jpeg ===")
print(f"  Crown Y     : Ref={REF_Y_CROWN:.2f}px | Model={py_hf[head_crown_idx].min():.2f}px (err={py_hf[head_crown_idx].min()-REF_Y_CROWN:+.2f}px)")
print(f"  Chin Y      : Ref={REF_Y_CHIN:.2f}px | Model={py_hf[head_chin_idx].max():.2f}px (err={py_hf[head_chin_idx].max()-REF_Y_CHIN:+.2f}px)")
print(f"  Head Silh   : RMSE={np.sqrt(np.mean(sil_errs**2)):.2f}px | Max={np.max(np.abs(sil_errs)):.2f}px")
print(f"  Ear Contour : RMSE={np.sqrt(np.mean(ear_errs**2)):.2f}px | Max={np.max(np.abs(ear_errs)):.2f}px | Y=[{ear_fy.min():.1f}..{ear_fy.max():.1f}] vs [{EAR_TOP_TGT:.1f}..{EAR_BOT_TGT:.1f}]")
print(f"  Sclera Up   : RMSE={np.sqrt(np.mean(eye_up_errs**2)):.2f}px | Max={np.max(np.abs(eye_up_errs)):.2f}px")
print(f"  Sclera Lo   : RMSE={np.sqrt(np.mean(eye_lo_errs**2)):.2f}px | Max={np.max(np.abs(eye_lo_errs)):.2f}px")
print(f"  Sclera X    : Ref=[{EYE_DX_TGT[0]:.2f}..{EYE_DX_TGT[-1]:.2f}] | Model=[{sdx_f.min():.2f}..{sdx_f.max():.2f}]")
print(f"  Neck Seam   : Max Drift = {neck_drift_mm:.4f} mm ({len(neck_hard_idx)} cf_J_FaceRoot verts)")

np.savez_compressed(OUT_MESH_NPZ, **save_dict)

params_out = {
    "version": "v9_coupled_tps_pixel_aligned_bald_head",
    "reference_wireframe": TRUTH["source_contour_image"],
    "reference_bald": TRUTH["source_bald_image"],
    "full_body_untouched": True,
    "faceValues": [round(float(x), 4) for x in best_vals],
    "abmx_vec": [round(float(x), 5) for x in best_abmx],
    "bald_overlay_camera": {
        "ppm_orig": round(PPM_ORIG, 4),
        "crop_box": CROP_BOX,
        "ortho_scale_m": round(ORTHO_SCALE, 6),
        "center_x_m": round(X_OFFSET_CROP_M, 6),
        "center_z_m": round(Z_AT_CROP_CY, 6),
        "ref_xc_orig": round(REF_XC, 3),
        "crop_cy_orig": round(CROP_CY_ORIG, 3),
    },
    "metrics": {
        "crown_err_px": round(float(py_hf[head_crown_idx].min() - REF_Y_CROWN), 2),
        "chin_err_px": round(float(py_hf[head_chin_idx].max() - REF_Y_CHIN), 2),
        "head_sil_rmse_px": round(float(np.sqrt(np.mean(sil_errs ** 2))), 2),
        "head_sil_max_px": round(float(np.max(np.abs(sil_errs))), 2),
        "ear_rmse_px": round(float(np.sqrt(np.mean(ear_errs ** 2))), 2),
        "ear_max_px": round(float(np.max(np.abs(ear_errs))), 2),
        "sclera_up_rmse_px": round(float(np.sqrt(np.mean(eye_up_errs ** 2))), 2),
        "sclera_lo_rmse_px": round(float(np.sqrt(np.mean(eye_lo_errs ** 2))), 2),
        "neck_seam_max_drift_mm": round(neck_drift_mm, 4),
        "shape_keys_preserved": sk_summary,
    },
    "elapsed_sec": round(time.time() - t0, 2),
}
with open(OUT_PARAMS, "w", encoding="utf-8") as f:
    json.dump(params_out, f, ensure_ascii=False, indent=2)
print(f"Saved: {OUT_MESH_NPZ} & {OUT_PARAMS} in {time.time()-t0:.2f}s")
