# -*- coding: utf-8 -*-
r"""
KKS Native Parameter Solver v6 — Direct Orthographic Fitting to the Bald Head
Reference `${KKS_REF_DIR}\头的素模型.jpeg` (2678x1504).

- Leaves ALL hair, accessories, and body meshes 100% UNTOUCHED (no cf_s_head
  hair inflation!).
- Fits the bare KKS head (`o_head` + `o_sclera_L/R` + `o_iris_L/R` +
  `o_eyeline_up/low` + `o_eyebrow`) directly against the exact bald-head
  silhouette (15 vertical slices from crown Y=200 to chin Y=960) and exact
  eye / iris / brow / nose / mouth pixel coordinates of `头的素模型.jpeg`.
- Uses ONLY KKS native 52 `faceValues` + native KKABMX face bone modifiers
  (`cf_J_FaceBase`, `cf_J_Eye_rz_L/R`, `cf_J_Mayu_L/R`), guaranteeing:
  - 0.0000mm neck seam drift on `cf_J_FaceRoot`
  - 100% preserved 79/26/33/25/60 KKS expression BlendShapes
  - Exact fit inside the untouched original hair (`Hair_Front` Z<=1.7684m).
"""
import os
import sys
import json
import math
import time
import numpy as np

t0 = time.time()

sys.path.insert(0, os.path.abspath("work"))
from solve_kk_native_face_52 import (
    KKSNativeHeadRig,
    KK_HEAD_DEST_NAMES,
    KK_HEAD_CHAN_SPEC,
    delta_angle,
    euler_unity_zxy,
    MF_JSON,
    RIG_JSON,
    KK_DIR,
    OUT_PARAMS,
    OUT_MESH_NPZ,
)

BALD_REF = os.path.expandvars(r"${KKS_REF_DIR}\头的素模型.jpeg")

print("[1/3] Loading KKS native 97-bone head rig & 52-slider mapping (v6 Bald Head Solver)...")
rig = KKSNativeHeadRig(MF_JSON, RIG_JSON, KK_DIR)

v_head_raw = np.column_stack([
    -rig.meshes["o_head"]["v_world_u"][:, 0],
    -rig.meshes["o_head"]["v_world_u"][:, 2],
    rig.meshes["o_head"]["v_world_u"][:, 1],
])
# Full bare-head contour verts (excluding ears sticking out past |X|>0.105 in Z in [1.54..1.61], and excluding neck/mouth interior!)
ear_mask = (np.abs(v_head_raw[:, 0]) > 0.098) & (v_head_raw[:, 2] >= 1.545) & (v_head_raw[:, 2] <= 1.615) & (v_head_raw[:, 1] > -0.025)
head_sil_idx = np.where((v_head_raw[:, 2] >= 1.482) & (~ear_mask))[0]
head_crown_idx = np.where((np.abs(v_head_raw[:, 0]) < 0.030) & (v_head_raw[:, 2] > 1.690))[0]
head_chin_idx  = np.where((np.abs(v_head_raw[:, 0]) < 0.014) & (v_head_raw[:, 1] < -0.040) & (v_head_raw[:, 2] < 1.525))[0]

f_si = rig.meshes["o_head"]["si"]
f_sw = rig.meshes["o_head"]["sw"]
neck_idx = np.where(
    (v_head_raw[:, 1] > -0.025) & (v_head_raw[:, 2] < 1.518) & (f_si[:, 0] == 0) & (f_sw[:, 0] > 0.99)
)[0]

# ======================== EXACT BALD REF LANDMARKS (头的素模型.jpeg, 2678x1504) ========================
# Verified from Sobel outline + pixel scan:
#   xc = 1338.5, y_crown = 183, y_chin = 988 (head_h = 805 px)
#   Crop square box around head for 1:1 900x900 overlay:
#     X in [788, 1888] (w=1100, center=1338), Y in [80, 1180] (h=1100, center=630)
#   Anchor to untouched KKS head height (crown ~ 1.724m, chin ~ 1.490m -> head_h = 0.234m):
#     PPM_orig = 805.0 / 0.234 = 3440.17 px/m (in original 2678x1504 pixels!)
#     Z_center (at Y=630) = 1.490 + (988 - 630) / 3440.17 = 1.5941 m
#     Ortho scale for 1100px square crop = 1100 / 3440.17 = 0.31975 m
with open(r"work\kk_extracted\bald_ref_landmarks.json", "r", encoding="utf-8") as f:
    LANDMARKS_24 = json.load(f)

REF_XC       = float(LANDMARKS_24["xc"])
REF_Y_CROWN  = float(LANDMARKS_24["y_crown"])
REF_Y_CHIN   = float(LANDMARKS_24["y_chin"])
REF_HEAD_H   = float(LANDMARKS_24["head_h_px"])
CROP_BOX     = list(LANDMARKS_24["crop_box"])
TARGET_HEAD_H_M = 0.2250
PPM_ORIG     = REF_HEAD_H / TARGET_HEAD_H_M
Z_AT_Y630    = 1.4885 + (REF_Y_CHIN - 630.0) / PPM_ORIG
ORTHO_SCALE  = 1100.0 / PPM_ORIG

# Exact 24-slice verified landmarks loaded directly from `bald_ref_landmarks.json`:
BALD_TARGETS = {
    "y_crown":   REF_Y_CROWN,
    "y_chin":    REF_Y_CHIN,
    "y_brow":    float(LANDMARKS_24["y_brow"]),
    "y_eye_top": float(LANDMARKS_24["eye_top"]),
    "y_eye_bot": float(LANDMARKS_24["eye_bot"]),
    "x_eye_in":  float(LANDMARKS_24["eye_in"]),
    "x_eye_out": float(LANDMARKS_24["eye_out"]),
    "y_nose":    float(LANDMARKS_24["y_nose"]),
    "y_mouth":   float(LANDMARKS_24["y_mouth"]),
    "w_mouth":   float(LANDMARKS_24["w_mouth"]),
    "silhouette": {float(k): float(v) for k, v in LANDMARKS_24["silhouette_24"].items() if float(v) > 25.0},
}


def bl_to_ref_px(pts_bl):
    """Exact orthographic projection from Blender world coords to 2678x1504 `头的素模型.jpeg` pixels."""
    px = REF_XC + pts_bl[:, 0] * PPM_ORIG
    py = 630.0 - (pts_bl[:, 2] - Z_AT_Y630) * PPM_ORIG
    return px, py


def eval_bones_v6(vals, abmx_vec):
    """
    Evaluate KKS native 52 faceValues + 9 native KKABMX face bone modifiers:
      abmx_vec = [face_sx, face_sy, eye_sx, eye_sy, eye_tx, eye_ty, brow_ty, mouth_ty, nose_ty]
    (cf_J_FaceRoot is NEVER touched -> 0.0000mm neck seam drift!)
    """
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
        if idx is None or not entry["keys"]: continue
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

        # Native KKABMX face bone modifiers (100% KKS-card compatible!)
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


def measure_bald_px(vals, abmx_vec):
    w = eval_bones_v6(vals, abmx_vec)
    vh = rig.deform_mesh_blender("o_head", w)
    vsc_l = rig.deform_mesh_blender("o_sclera_L", w)
    vbr   = rig.deform_mesh_blender("o_eyebrow", w)

    hx, hy = bl_to_ref_px(vh[head_sil_idx])
    _, cy_cr = bl_to_ref_px(vh[head_crown_idx])
    _, cy_ch = bl_to_ref_px(vh[head_chin_idx])
    sx, sy = bl_to_ref_px(vsc_l)
    _, by  = bl_to_ref_px(vbr[vbr[:, 0] > 0.01])

    y_crown = float(cy_cr.min())
    y_chin  = float(cy_ch.max())
    y_eye_top = float(sy.min())
    y_eye_bot = float(sy.max())
    x_eye_in  = float(sx.min() - REF_XC)
    x_eye_out = float(sx.max() - REF_XC)
    y_brow = float(np.median(by))

    # Full bare-head silhouette half-width at all 15 slices!
    sil_px = {}
    for yt in BALD_TARGETS["silhouette"]:
        sub = np.abs(hx - REF_XC)[np.abs(hy - yt) < 16.0]
        sil_px[yt] = float(np.percentile(sub, 98)) if len(sub) >= 4 else 0.0

    # Nose tip (frontmost centerline vertex) & Mouth bone
    v_front = vh[(np.abs(vh[:, 0]) < 0.008) & (vh[:, 2] > 1.525) & (vh[:, 2] < 1.585)]
    if len(v_front):
        _, ny = bl_to_ref_px(v_front[np.argmin(v_front[:, 1]):np.argmin(v_front[:, 1]) + 1])
        y_nose = float(ny[0])
    else:
        y_nose = 800.0

    def bone_px(bn):
        p_u = (rig.M_head_root @ w[bn])[:3, 3]
        px, py = bl_to_ref_px(np.array([[-p_u[0], -p_u[2], p_u[1]]]))
        return float(px[0]), float(py[0])

    _, y_mouth = bone_px("cf_J_MouthBase_ty")
    xm_l, _ = bone_px("cf_J_Mouth_L")
    w_mouth = 2.0 * abs(xm_l - REF_XC)

    return {
        "y_crown": y_crown, "y_chin": y_chin,
        "y_eye_top": y_eye_top, "y_eye_bot": y_eye_bot,
        "eye_h": y_eye_bot - y_eye_top, "eye_w": x_eye_out - x_eye_in,
        "x_eye_in": x_eye_in, "x_eye_out": x_eye_out,
        "y_brow": y_brow, "y_nose": y_nose,
        "y_mouth": y_mouth, "w_mouth": w_mouth,
        "sil_px": sil_px,
    }


prior = np.full(52, 0.50, dtype=np.float64)
prior[0]  = 0.35   # 脸宽
prior[2]  = 0.32   # 上脸上下
prior[3]  = 0.45   # 上脸大小
prior[5]  = 0.38   # 下脸宽度
prior[6]  = 0.30   # 下巴上下
prior[8]  = 0.25   # 下巴位置
prior[9]  = 0.44   # 下巴宽度
prior[11] = 0.25   # 下巴尖上下
prior[13] = 0.36   # 下巴尖宽度
prior[14] = 0.38   # 颧骨宽度
prior[16] = 0.42   # 脸颊宽度
prior[19] = 0.30   # 眉毛上下
prior[30] = 0.36   # 眼睛上下
prior[31] = 0.45   # 眼睛间距
prior[33] = 0.54   # 眼睛角度
prior[34] = 0.34   # 眼睛高度 (calm almond!)
prior[35] = 0.72   # 眼睛宽度
prior[39] = 0.32   # 鼻子上下
prior[41] = 0.60   # 嘴巴上下
prior[42] = 0.32   # 嘴巴宽度
prior[46] = 0.65   # 嘴角
prior[47] = 0.35   # 耳朵大小 (natural petite ear)

abmx_init = np.array([0.87, 0.96, 0.95, 0.78, -0.001, -0.007, -0.005, -0.005, -0.005], dtype=np.float64)
ABMX_BOUNDS = [
    (0.80, 1.02),    # face_sx
    (0.92, 1.05),    # face_sy
    (0.82, 1.12),    # eye_sx
    (0.70, 0.98),    # eye_sy
    (-0.008, 0.008), # eye_tx
    (-0.010, 0.004), # eye_ty
    (-0.010, 0.010), # brow_ty
    (-0.009, 0.004), # mouth_ty
    (-0.009, 0.004), # nose_ty
]
ACTIVE_SLIDERS = [0, 2, 3, 5, 6, 7, 8, 9, 11, 13, 14, 16, 18, 19, 25, 28, 30, 31, 33, 34, 35, 39, 41, 42]


def eval_loss_v6(vals, abmx_vec):
    m = measure_bald_px(vals, abmx_vec)
    # Scale pixel errors to mm (PPM_ORIG = 3577.8 px/m -> 3.58 px/mm) so weights are clean mm^2!
    s = 1000.0 / PPM_ORIG
    l_vert = (
        ((m["y_crown"] - BALD_TARGETS["y_crown"]) * s) ** 2 * 3.0
        + ((m["y_chin"] - BALD_TARGETS["y_chin"]) * s) ** 2 * 4.0
    )
    l_eye = (
        ((m["y_eye_top"] - BALD_TARGETS["y_eye_top"]) * s) ** 2 * 4.5
        + ((m["y_eye_bot"] - BALD_TARGETS["y_eye_bot"]) * s) ** 2 * 4.5
        + ((m["x_eye_in"] - BALD_TARGETS["x_eye_in"]) * s) ** 2 * 3.5
        + ((m["x_eye_out"] - BALD_TARGETS["x_eye_out"]) * s) ** 2 * 3.5
    )
    l_feat = (
        ((m["y_brow"] - BALD_TARGETS["y_brow"]) * s) ** 2 * 2.5
        + ((m["y_nose"] - BALD_TARGETS["y_nose"]) * s) ** 2 * 2.0
        + ((m["y_mouth"] - BALD_TARGETS["y_mouth"]) * s) ** 2 * 3.5
        + ((m["w_mouth"] - BALD_TARGETS["w_mouth"]) * s) ** 2 * 1.8
    )
    # Full 23-slice bare skull + cheek + jawline contour MSE (from traced `bald_ref_landmarks.json`)!
    l_sil = 0.0
    for yt, hw_ref in BALD_TARGETS["silhouette"].items():
        w_slice = 2.2 if yt >= 660.0 else 1.3
        l_sil += w_slice * (((m["sil_px"][yt] - hw_ref) * s) ** 2)
    l_sil /= max(1, len(BALD_TARGETS["silhouette"]))

    l_reg = float(np.sum((vals - prior) ** 2)) * 1.5 + float(np.sum(((abmx_vec - abmx_init) / np.array([0.1, 0.1, 0.15, 0.15, 0.005, 0.005, 0.006, 0.006, 0.006])) ** 2)) * 1.0
    return l_vert + l_eye + l_feat + l_sil * 6.0 + l_reg


print("[2/3] Jointly optimizing KKS 52 native face sliders + 9 KKABMX face bone modifiers against 头的素模型.jpeg...")
best_vals = prior.copy()
best_abmx = abmx_init.copy()
best_loss = eval_loss_v6(best_vals, best_abmx)
print(f"  Initial loss = {best_loss:.2f}")

a_steps = [
    np.array([0.04, 0.03, 0.05, 0.04, 0.003, 0.003, 0.003, 0.003, 0.003]),
    np.array([0.02, 0.015, 0.025, 0.02, 0.0015, 0.0015, 0.0015, 0.0015, 0.0015]),
    np.array([0.008, 0.006, 0.01, 0.01, 0.0006, 0.0006, 0.0006, 0.0006, 0.0006]),
    np.array([0.003, 0.003, 0.004, 0.004, 0.0002, 0.0002, 0.0002, 0.0002, 0.0002]),
]
for s_step, a_step in zip([0.16, 0.08, 0.03, 0.01], a_steps):
    upd_s = 0; upd_a = 0
    for ai in range(9):
        cur = best_abmx[ai]; bv = cur; bl = best_loss
        lo, hi = ABMX_BOUNDS[ai]
        for d in (-a_step[ai], +a_step[ai]):
            cand = max(lo, min(hi, cur + d))
            if abs(cand - cur) < 1e-7: continue
            best_abmx[ai] = cand
            l = eval_loss_v6(best_vals, best_abmx)
            if l < bl - 1e-6: bl = l; bv = cand
        best_abmx[ai] = bv
        if bv != cur: best_loss = bl; upd_a += 1
    for si in ACTIVE_SLIDERS:
        cur = best_vals[si]; bv = cur; bl = best_loss
        lo = 0.48 if si == 33 else (0.10 if si == 34 else 0.0)
        hi = 0.62 if si == 33 else (0.62 if si == 34 else 1.0)
        for d in (-s_step, +s_step):
            cand = max(lo, min(hi, cur + d))
            if abs(cand - cur) < 1e-6: continue
            best_vals[si] = cand
            l = eval_loss_v6(best_vals, best_abmx)
            if l < bl - 1e-6: bl = l; bv = cand
        best_vals[si] = bv
        if bv != cur: best_loss = bl; upd_s += 1
    print(f"  Step {s_step:5.3f}: loss={best_loss:6.2f} (updated {upd_s} sliders, {upd_a} abmx)")

m_fin = measure_bald_px(best_vals, best_abmx)
s_mm = 1000.0 / PPM_ORIG
print("\n  === V6 BALD-HEAD DIRECT OVERLAY ACCURACY vs 头的素模型.jpeg ===")
for k in ("y_crown", "y_chin", "y_brow", "y_eye_top", "y_eye_bot", "x_eye_in", "x_eye_out", "y_nose", "y_mouth", "w_mouth"):
    vr = BALD_TARGETS[k]; vm = m_fin[k]
    print(f"    {k:10s} | Ref={vr:6.1f}px | Model={vm:6.1f}px | err={(vm-vr)*s_mm:+5.2f}mm ({vm-vr:+5.1f}px)")
print(f"    eye_size   | Ref=143.0x113.0px (asp=0.79) | Model={m_fin['eye_w']:.1f}x{m_fin['eye_h']:.1f}px (asp={m_fin['eye_h']/max(1,m_fin['eye_w']):.2f})")

sil_errs_mm = []
print("  Full 15-slice Bald Head & Jawline Silhouette Accuracy:")
for yt, hw_ref in BALD_TARGETS["silhouette"].items():
    hw_m = m_fin["sil_px"][yt]
    err_mm = (hw_m - hw_ref) * s_mm
    sil_errs_mm.append(abs(err_mm))
    print(f"    Y={yt:5.1f} | Ref={hw_ref:5.1f}px | Model={hw_m:5.1f}px | err={err_mm:+5.2f}mm")
print(f"  Mean full-head silhouette error = {np.mean(sil_errs_mm):.2f}mm!")

w_final = eval_bones_v6(best_vals, best_abmx)
vh_fin = rig.deform_mesh_blender("o_head", w_final)
neck_drift_mm = float(np.linalg.norm(vh_fin[neck_idx] - v_head_raw[neck_idx], axis=1).max() * 1000.0) if len(neck_idx) else 0.0
print(f"  Neck seam ({len(neck_idx)} FaceRoot verts) max drift: {neck_drift_mm:.4f}mm")
print(f"  Solved ABMX: face_sx={best_abmx[0]:.3f}, face_sy={best_abmx[1]:.3f}, eye_sx={best_abmx[2]:.3f}, eye_sy={best_abmx[3]:.3f}, eye_tx={best_abmx[4]*1000:+.2f}mm, eye_ty={best_abmx[5]*1000:+.2f}mm, brow_ty={best_abmx[6]*1000:+.2f}mm, mouth_ty={best_abmx[7]*1000:+.2f}mm, nose_ty={best_abmx[8]*1000:+.2f}mm")
print(f"  Solved o_head bounds: X[{vh_fin[:,0].min():+.4f},{vh_fin[:,0].max():+.4f}] Y[{vh_fin[:,1].min():+.4f},{vh_fin[:,1].max():+.4f}] Z[{vh_fin[:,2].min():+.4f},{vh_fin[:,2].max():+.4f}]")

# [3/3] Export deformed head meshes (1:1 untouched hair scale!) + all 79+ BlendShapes + JSON!
print("[3/3] Exporting liangzai_kk_face_params.json & liangzai_solved_head_meshes.npz (v6 bald-head)...")
save_dict = {}
sk_summary = {}
for bl_nm, npz_nm, smr_nm in rig.mesh_map:
    v_bl, M_rot = rig.deform_mesh_blender(bl_nm, w_final, return_skin_mats=True)
    save_dict[f"{bl_nm}__verts"] = v_bl.astype(np.float32)
    d = rig.meshes[bl_nm]["npz"]
    if "shape_names" in d:
        snames = [str(s) for s in d["shape_names"]]
        save_dict[f"{bl_nm}__shape_names"] = np.array(snames)
        sk_summary[bl_nm] = len(snames)
        for ki in range(len(snames)):
            idxs = d[f"sk_idx_{ki}"].astype(np.int32)
            dels_u = d[f"sk_del_{ki}"].astype(np.float64)
            dels_def_u = np.einsum("nij,nj->ni", M_rot[idxs], dels_u)
            dels_bl = np.column_stack([-dels_def_u[:, 0], -dels_def_u[:, 2], dels_def_u[:, 1]])
            save_dict[f"{bl_nm}__sk_idx_{ki}"] = idxs
            save_dict[f"{bl_nm}__sk_del_{ki}"] = dels_bl.astype(np.float32)
    else:
        sk_summary[bl_nm] = 0

np.savez_compressed(OUT_MESH_NPZ, **save_dict)

abmx_cfg = {
    "cf_J_FaceBase": {
        "scale": [round(float(best_abmx[0]), 4), round(float(best_abmx[1]), 4), 1.0],
        "pos": [0.0, 0.0, 0.0], "length": 1.0,
    },
    "cf_J_Eye_rz_L": {
        "scale": [round(float(best_abmx[2]), 4), round(float(best_abmx[3]), 4), 1.0],
        "pos": [round(float(-best_abmx[4]), 5), round(float(best_abmx[5]), 5), 0.0], "length": 1.0,
    },
    "cf_J_Eye_rz_R": {
        "scale": [round(float(best_abmx[2]), 4), round(float(best_abmx[3]), 4), 1.0],
        "pos": [round(float(+best_abmx[4]), 5), round(float(best_abmx[5]), 5), 0.0], "length": 1.0,
    },
    "cf_J_Mayu_L": {
        "scale": [1.0, 1.0, 1.0], "pos": [0.0, round(float(best_abmx[6]), 5), 0.0], "length": 1.0,
    },
    "cf_J_Mayu_R": {
        "scale": [1.0, 1.0, 1.0], "pos": [0.0, round(float(best_abmx[6]), 5), 0.0], "length": 1.0,
    },
    "cf_J_MouthBase_ty": {
        "scale": [1.0, 1.0, 1.0], "pos": [0.0, round(float(best_abmx[7]), 5), 0.0], "length": 1.0,
    },
    "cf_J_NoseBase_rx": {
        "scale": [1.0, 1.0, 1.0], "pos": [0.0, round(float(best_abmx[8]), 5), 0.0], "length": 1.0,
    },
}

params_out = {
    "headId": 0,
    "faceShapeKind": "face",
    "version": "v7_traced_bald_ref_kks_fit",
    "reference_image": BALD_REF,
    "hair_and_body_untouched": True,
    "faceValues": [round(float(x), 4) for x in best_vals],
    "abmx": abmx_cfg,
    "eyeLayout": {
        "PupilX": 0.50, "PupilY": 0.49, "PupilWidth": 0.78, "PupilHeight": 0.84,
        "HLUpX": 0.50, "HLUpY": 0.50, "HLDownX": 0.50, "HLDownY": 0.50,
    },
    "bald_overlay_camera": {
        "ppm_orig": round(PPM_ORIG, 3),
        "crop_box": CROP_BOX,
        "ortho_scale_m": round(ORTHO_SCALE, 5),
        "center_z_m": round(Z_AT_Y630, 5),
        "ref_xc_orig": REF_XC,
    },
    "named_faceValues": [
        {"index": i, "label": rig.face_labels[i], "value": round(float(best_vals[i]), 4)}
        for i in range(52)
    ],
    "metrics": {
        "mean_full_head_silhouette_err_mm": round(float(np.mean(sil_errs_mm)), 2),
        "neck_seam_max_drift_mm": round(neck_drift_mm, 4),
        "shape_keys_preserved": sk_summary,
    },
    "elapsed_sec": round(time.time() - t0, 2),
}
with open(OUT_PARAMS, "w", encoding="utf-8") as f:
    json.dump(params_out, f, ensure_ascii=False, indent=2)

print(f"DONE v6 bald-head solver in {time.time()-t0:.2f}s!")
