# -*- coding: utf-8 -*-
r"""
Extracts sub-pixel side-view truth curves & RGBA wireframe overlay from
`${KKS_REF_DIR}\头模侧视图.jpeg` (2720x1530, facing LEFT)
and calibrates its orthographic (Y_depth, Z_height) camera to match the exact
Blender Z coordinate system of the front view (`v9_truth_curves.json`).

Outputs:
  - `work/kk_extracted/v9_side_truth.json`
  - `work/kk_extracted/v9_side_wireframe_1100.png`
  - `work/kk_extracted/v9_side_ref_1100.png`
"""
import os
import json
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter, gaussian_filter1d

P_SIDE      = os.path.expandvars(r"${KKS_REF_DIR}\头模侧视图.jpeg")
FRONT_JSON  = r"work\kk_extracted\v9_truth_curves.json"
PARAMS_JSON = os.path.expandvars(r"${KKS_MODEL_DIR}\liangzai_kk_face_params_v9.json")
OUT_JSON    = r"work\kk_extracted\v9_side_truth.json"
OUT_WIRE    = r"work\kk_extracted\v9_side_wireframe_1100.png"
OUT_REF     = r"work\kk_extracted\v9_side_ref_1100.png"


def main():
    with open(FRONT_JSON, "r", encoding="utf-8") as f:
        FRONT = json.load(f)
    with open(PARAMS_JSON, "r", encoding="utf-8") as f:
        PARAMS = json.load(f)

    img_s = cv2.imdecode(np.fromfile(P_SIDE, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img_s is not None
    H_s, W_s = img_s.shape[:2]

    # 1) Split into left photo+overlay and right pure dark-bg wireframe
    col_mean = img_s.mean(axis=(0, 2))
    split_x = int(np.where(col_mean < 60)[0][0])
    left  = img_s[:, :split_x]
    right = img_s[:, split_x:]
    H_r, W_r = right.shape[:2]

    hsv_l = cv2.cvtColor(left, cv2.COLOR_BGR2HSV)
    hsv_r = cv2.cvtColor(right, cv2.COLOR_BGR2HSV)
    bg_r = np.median(right.reshape(-1, 3), axis=0)
    dist_bg = np.linalg.norm(right.astype(np.float32) - bg_r[None, None, :], axis=2)

    g_l = ((hsv_l[:, :, 0] >= 55) & (hsv_l[:, :, 0] <= 88) & (hsv_l[:, :, 1] > 60) & (hsv_l[:, :, 2] > 60)).astype(np.float32)
    g_r = ((hsv_r[:, :, 0] >= 55) & (hsv_r[:, :, 0] <= 88) & (hsv_r[:, :, 1] > 55) & (dist_bg > 38)).astype(np.float32)

    res_lr = cv2.matchTemplate(g_r, g_l[150:1400, 150:1200], cv2.TM_CCOEFF_NORMED)
    _, corr_lr, _, loc_lr = cv2.minMaxLoc(res_lr)
    dx_l2r = float(loc_lr[0] - 150)
    dy_l2r = float(loc_lr[1] - 150)
    print(f"[Side Reg] left->right: corr={corr_lr:.4f}, shift=({dx_l2r:+.1f}, {dy_l2r:+.1f})")

    # 2) Extract color masks on right panel (exclude top legend y < 80)
    y_g = np.arange(H_r)[:, None]
    body = (dist_bg > 36) & (y_g >= 80)
    m_green  = body & (hsv_r[:, :, 0] >= 52)  & (hsv_r[:, :, 0] <= 90)  & (hsv_r[:, :, 1] > 50)
    m_cyan   = body & (hsv_r[:, :, 0] >= 89)  & (hsv_r[:, :, 0] <= 108) & (hsv_r[:, :, 1] > 50)
    m_blue   = body & (hsv_r[:, :, 0] >= 109) & (hsv_r[:, :, 0] <= 138) & (hsv_r[:, :, 1] > 50)
    m_orange = body & (hsv_r[:, :, 0] >= 5)   & (hsv_r[:, :, 0] <= 38)  & (hsv_r[:, :, 1] > 50)
    m_pink   = body & (hsv_r[:, :, 0] >= 145) & (hsv_r[:, :, 0] <= 178) & (hsv_r[:, :, 1] > 45) & (y_g > 900)

    yg, xg = np.where(m_green)
    y_crown_s = float(yg.min())

    # Exact chin bottom y_chin_s: scan downward from y=1050..1200 for front contour (x < 560)
    chin_rows = []
    for yr in range(1050, 1200):
        xs = np.where(m_green[yr, :560])[0]
        if len(xs):
            chin_rows.append((yr, float(xs.min()), float(xs.max())))
    y_chin_s = float(chin_rows[-1][0])
    x_chin_tip = float(chin_rows[-1][1])
    head_h_s = y_chin_s - y_crown_s
    print(f"[Side Head] y_crown={y_crown_s:.1f}, y_chin={y_chin_s:.1f} (x_chin={x_chin_tip:.1f}), H_side={head_h_s:.1f}px")

    # 3) Trace FRONT profile x_front(y) and BACK profile x_back(y) for y in [y_crown_s .. y_chin_s]
    m_profile = m_green | m_pink
    prof_y, front_x, back_x = [], [], []
    ear_front_y, ear_front_x, ear_back_x = [], [], []

    for yr in range(int(round(y_crown_s)) + 1, int(round(y_chin_s)) + 1):
        xs_all = np.where(m_profile[yr])[0]
        if len(xs_all) < 2:
            continue
        xf = float(xs_all.min())
        xb = float(xs_all.max())
        if yr > y_chin_s - 25 and xf > 540:
            continue
        prof_y.append(float(yr))
        front_x.append(xf)
        back_x.append(xb)

        if 730 <= yr <= 985:
            xs_ear = np.where(m_green[yr, 730:945])[0] + 730
            xs_ear = xs_ear[xs_ear < xb - 12]
            if len(xs_ear) >= 2:
                ear_front_y.append(float(yr))
                ear_front_x.append(float(xs_ear.min()))
                ear_back_x.append(float(xs_ear.max()))

    prof_y  = np.array(prof_y, dtype=np.float64)
    front_x = median_filter(np.array(front_x, dtype=np.float64), size=5)
    back_x  = median_filter(np.array(back_x,  dtype=np.float64), size=5)
    front_x_sm = gaussian_filter1d(front_x, sigma=1.1)
    back_x_sm  = gaussian_filter1d(back_x,  sigma=1.5)

    top_sel = prof_y <= y_crown_s + 8.0
    x_crown_mid = float(0.5 * (front_x_sm[top_sel].min() + back_x_sm[top_sel].max()))
    nose_sel = (prof_y >= 830) & (prof_y <= 930)
    idx_nose = int(np.argmin(front_x_sm[nose_sel]))
    y_nose_tip_s = float(prof_y[nose_sel][idx_nose])
    x_nose_tip_s = float(front_x_sm[nose_sel][idx_nose])
    x_back_max_s = float(back_x_sm.max())
    y_back_max_s = float(prof_y[np.argmax(back_x_sm)])
    depth_px_s   = x_back_max_s - x_nose_tip_s
    print(f"[Side Profile] Nose tip=({x_nose_tip_s:.1f}, {y_nose_tip_s:.1f}) | Back max=({x_back_max_s:.1f}, {y_back_max_s:.1f}) | Depth={depth_px_s:.1f}px (D/H={depth_px_s/head_h_s:.4f})")

    yc, xc = np.where(m_cyan)
    yp, xp = np.where(m_pink)

    # 4) Calibrate Side-View Orthographic Camera to exact Blender World (Y, Z)
    Z_CHIN_BL  = 1.4885
    Z_CROWN_BL = 1.7135
    HEAD_H_M   = Z_CROWN_BL - Z_CHIN_BL  # 0.2250 m
    PPM_SIDE   = head_h_s / HEAD_H_M

    d_sol = np.load(r"work\kk_extracted\liangzai_solved_head_v9.npz")
    vh_cur = d_sol["o_head__verts"].astype(np.float64)
    d_face = np.load(r"work\kk_extracted\face.npz")
    bnames = [str(b) for b in d_face["bone_names"]]
    fr_id = bnames.index("cf_J_FaceRoot")
    fr_w = np.where(d_face["skin_idx"] == fr_id, d_face["skin_w"], 0.0).sum(axis=1)
    neck_ring = (fr_w > 0.99) & (vh_cur[:, 2] < 1.515)
    neck_y_mid_bl = float(0.5 * (vh_cur[neck_ring, 1].min() + vh_cur[neck_ring, 1].max()))
    neck_xs_s = np.where(m_green[int(y_chin_s) + 45])[0]
    neck_x_mid_s = float(0.5 * (neck_xs_s.min() + neck_xs_s.max())) if len(neck_xs_s) else 762.0
    print(f"[Side Anchor] Neck ring mid: side_x={neck_x_mid_s:.1f} <-> Blender Y={neck_y_mid_bl:+.5f}m (PPM_SIDE={PPM_SIDE:.2f} px/m)")

    def side_px_to_bl_yz(xs_px, ys_px):
        y_bl = neck_y_mid_bl + (xs_px - neck_x_mid_s) / PPM_SIDE
        z_bl = Z_CHIN_BL + (y_chin_s - ys_px) / PPM_SIDE
        return y_bl, z_bl

    y_nose_bl, z_nose_bl = side_px_to_bl_yz(x_nose_tip_s, y_nose_tip_s)
    y_back_bl, z_back_bl = side_px_to_bl_yz(x_back_max_s, y_back_max_s)
    y_ear_f_bl, _ = side_px_to_bl_yz(float(np.median(ear_front_x)), 850.0)
    y_ear_b_bl, _ = side_px_to_bl_yz(float(np.median(ear_back_x)),  850.0)
    y_eye_f_bl, _ = side_px_to_bl_yz(float(xc.min()), float(yc.min()))
    y_eye_b_bl, _ = side_px_to_bl_yz(float(xc.max()), float(yc.max()))
    yo_b, xo_b = np.where(m_orange & (y_g < 700))
    y_brow_f_bl, _ = side_px_to_bl_yz(float(xo_b.min()), float(yo_b.mean()))
    y_brow_b_bl, _ = side_px_to_bl_yz(float(xo_b.max()), float(yo_b.mean()))
    y_mouth_f_bl, z_mouth_bl = side_px_to_bl_yz(float(xp.min()), float(yp.mean()))
    print(f"[Side->Blender] Nose Y={y_nose_bl:+.4f}m (cur v9={vh_cur[:,1].min():+.4f}m) | Back Y={y_back_bl:+.4f}m (cur v9={vh_cur[:,1].max():+.4f}m)")
    print(f"[Side->Blender] Ear Y=[{y_ear_f_bl:+.4f}..{y_ear_b_bl:+.4f}]m | Eye Y=[{y_eye_f_bl:+.4f}..{y_eye_b_bl:+.4f}]m | Mouth Y={y_mouth_f_bl:+.4f}m")

    y_dense_s = np.linspace(y_crown_s, y_chin_s, 240)
    fx_dense  = np.interp(y_dense_s, prof_y, front_x_sm)
    bx_dense  = np.interp(y_dense_s, prof_y, back_x_sm)
    fx_dense[0] = bx_dense[0] = x_crown_mid

    y_front_bl, z_dense_bl = side_px_to_bl_yz(fx_dense, y_dense_s)
    y_back_bl_arr, _       = side_px_to_bl_yz(bx_dense, y_dense_s)

    # Store profile_bl in INCREASING Z order (chin -> crown) so np.interp works directly!
    z_inc       = z_dense_bl[::-1]
    y_front_inc = y_front_bl[::-1]
    y_back_inc  = y_back_bl_arr[::-1]

    # 5) Define exact 1100x1100 square side-view verification crop
    side_box_size = int(round(1100.0 * (PPM_SIDE / float(PARAMS["bald_overlay_camera"]["ppm_orig"]))))
    cx_s = int(round(0.5 * (x_nose_tip_s + x_back_max_s)))
    cy_s = int(round(0.5 * (y_crown_s + y_chin_s) + 45.0))
    half_s = side_box_size // 2
    sx0 = cx_s - half_s
    sy0 = cy_s - half_s
    sx1 = sx0 + side_box_size
    sy1 = sy0 + side_box_size
    side_cam_cy_bl, side_cam_cz_bl = side_px_to_bl_yz(sx0 + 0.5 * side_box_size, sy0 + 0.5 * side_box_size)
    side_ortho_scale = side_box_size / PPM_SIDE

    scale_to_1100 = 1100.0 / float(side_box_size)
    M_r2c = np.array([
        [scale_to_1100, 0.0, -sx0 * scale_to_1100],
        [0.0, scale_to_1100, -sy0 * scale_to_1100],
    ], dtype=np.float64)
    M_l2c = np.array([
        [scale_to_1100, 0.0, (dx_l2r - sx0) * scale_to_1100],
        [0.0, scale_to_1100, (dy_l2r - sy0) * scale_to_1100],
    ], dtype=np.float64)

    fg_alpha = np.clip((dist_bg - 26.0) / 48.0, 0.0, 1.0)
    fg_alpha[:80, :] = 0.0
    fg_alpha = np.clip(fg_alpha * 1.25, 0.0, 1.0)
    rgba_r = np.zeros((H_r, W_r, 4), dtype=np.uint8)
    rgba_r[:, :, 0:3] = right[:, :, ::-1]
    rgba_r[:, :, 3]   = (fg_alpha * 255.0).astype(np.uint8)

    wire_1100 = cv2.warpAffine(rgba_r, M_r2c, (1100, 1100), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    Image.fromarray(wire_1100, mode="RGBA").save(OUT_WIRE)

    ref_1100 = cv2.warpAffine(left[:, :, ::-1], M_l2c, (1100, 1100), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    Image.fromarray(ref_1100, mode="RGB").save(OUT_REF)

    out = {
        "source_side_image": P_SIDE,
        "side_size": [W_s, H_s],
        "split_x": split_x,
        "facing": "LEFT",
        "ppm_side": round(float(PPM_SIDE), 4),
        "y_crown_s": round(float(y_crown_s), 3),
        "y_chin_s": round(float(y_chin_s), 3),
        "head_h_s": round(float(head_h_s), 3),
        "neck_x_mid_s": round(float(neck_x_mid_s), 3),
        "neck_y_mid_bl": round(float(neck_y_mid_bl), 6),
        "side_ortho_camera": {
            "crop_box_right": [sx0, sy0, sx1, sy1],
            "side_box_size_px": side_box_size,
            "ortho_scale_m": round(float(side_ortho_scale), 6),
            "center_y_m": round(float(side_cam_cy_bl), 6),
            "center_z_m": round(float(side_cam_cz_bl), 6),
            "ppm_1100": round(float(1100.0 / side_ortho_scale), 4),
        },
        "landmarks_bl": {
            "nose_tip_y": round(float(y_nose_bl), 5),
            "nose_tip_z": round(float(z_nose_bl), 5),
            "back_max_y": round(float(y_back_bl), 5),
            "back_max_z": round(float(z_back_bl), 5),
            "ear_y_range": [round(float(y_ear_f_bl), 5), round(float(y_ear_b_bl), 5)],
            "eye_y_range": [round(float(y_eye_f_bl), 5), round(float(y_eye_b_bl), 5)],
            "brow_y_range": [round(float(y_brow_f_bl), 5), round(float(y_brow_b_bl), 5)],
            "mouth_front_y": round(float(y_mouth_f_bl), 5),
        },
        "profile_bl": {
            "z":       [round(float(v), 6) for v in z_inc],
            "y_front": [round(float(v), 6) for v in y_front_inc],
            "y_back":  [round(float(v), 6) for v in y_back_inc],
        },
        "profile_px": {
            "y":       [round(float(v), 2) for v in y_dense_s],
            "x_front": [round(float(v), 2) for v in fx_dense],
            "x_back":  [round(float(v), 2) for v in bx_dense],
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved: {OUT_JSON}, {OUT_WIRE}, {OUT_REF}")


if __name__ == "__main__":
    main()
