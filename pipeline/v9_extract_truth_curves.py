# -*- coding: utf-8 -*-
r"""
Stage 1 (v9): Sub-pixel Ground-Truth Curve Extraction from `头模轮廓图.jpeg`
registered 1:1 onto `头的素模型.jpeg` (2678x1504).

Extracts dense, symmetric, C2-smooth target curves for:
  - Head outer silhouette (crown -> temple -> cheek -> jaw -> chin, piercing cleanly through ear zone)
  - Ear outer helix & earlobe contour
  - Sclera upper & lower eyelid curves (meeting sharply at inner & outer canthi)
  - Double-eyelid blue crease curve
  - Eyebrow upper/lower/mid curves
  - Upper eyelash (+ sharp outer wing) and lower eyelash masks
  - Iris & pupil centers/radii + highlight positions
  - Nose tip & pink smiling mouth curve
Saves `work/kk_extracted/v9_truth_curves.json` + high-res reference masks for Stage 4 UV baking.
"""
import os
import json
import cv2
import numpy as np
from scipy.interpolate import UnivariateSpline

CONTOUR_IMG = os.path.expandvars(r"${KKS_REF_DIR}\头模轮廓图.jpeg")
BALD_IMG    = os.path.expandvars(r"${KKS_REF_DIR}\头的素模型.jpeg")
OUT_JSON    = os.path.abspath(r"work\kk_extracted\v9_truth_curves.json")
OUT_MASKS   = os.path.abspath(r"work\kk_extracted\v9_truth_masks.npz")
OUT_VERIFY  = os.path.abspath(r"work\kk_extracted\v9_truth_verify.png")


def load_bgr(path):
    arr = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to load image: {path}")
    return img


def smooth_1d(x, y, s_factor=2.0, k=3):
    if len(x) <= k + 1:
        return y.copy()
    spl = UnivariateSpline(x, y, k=k, s=len(x) * s_factor)
    return spl(x)


def main():
    img_c = load_bgr(CONTOUR_IMG)
    img_b = load_bgr(BALD_IMG)
    Hc, Wc = img_c.shape[:2]
    Hb, Wb = img_b.shape[:2]

    # 1. Split left (photo+overlay) and right (dark-bg wireframe) panels
    col_mean = img_c.mean(axis=(0, 2))
    split_x = int(np.where(col_mean < 100)[0][0])
    left = img_c[:, :split_x]
    right = img_c[:, split_x:]

    # 2. Exact ECC affine registration: left -> bald (ignoring colored overlay strokes)
    hsv_l = cv2.cvtColor(left, cv2.COLOR_BGR2HSV)
    stroke_l = (hsv_l[:, :, 1] > 100) & (hsv_l[:, :, 2] > 60)
    mask_l = (~stroke_l).astype(np.uint8) * 255
    mask_l[:180, :] = 0

    g_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    warp_init = np.array([[1.0 / 0.78, 0.0, -788.0 / 0.78], [0.0, 1.0 / 0.78, -31.0 / 0.78]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-6)
    cc, warp_opt = cv2.findTransformECC(g_b, g_l, warp_init, cv2.MOTION_AFFINE, criteria, mask_l, 5)
    M_b2l = np.vstack([warp_opt.astype(np.float64), [0.0, 0.0, 1.0]])
    M_l2b = np.linalg.inv(M_b2l)
    print(f"[1/4] Registered 头模轮廓图 left({left.shape[1]}x{left.shape[0]}) -> 头的素模型({Wb}x{Hb}), ECC cc={cc:.5f}")

    # 3. Align right wireframe panel to left panel (exact integer shift dx_lr, dy_lr)
    hsv_r = cv2.cvtColor(right, cv2.COLOR_BGR2HSV)
    hsv_r_clean = hsv_r.copy()
    hsv_r_clean[:180, :, :] = 0  # strip top legend text

    sat_l = ((hsv_l[:, :, 1] > 100) & (hsv_l[:, :, 2] > 70)).astype(np.float32)
    sat_l[:180, :] = 0
    sat_r = ((hsv_r_clean[:, :, 1] > 100) & (hsv_r_clean[:, :, 2] > 70)).astype(np.float32)
    res_lr = cv2.matchTemplate(sat_r, sat_l[180:1420, 180:1240], cv2.TM_CCOEFF_NORMED)
    _, corr_lr, _, loc_lr = cv2.minMaxLoc(res_lr)
    dx_lr = float(loc_lr[0] - 180)
    dy_lr = float(loc_lr[1] - 180)
    print(f"[2/4] Right->Left wireframe shift: dx_lr={dx_lr:+.1f}, dy_lr={dy_lr:+.1f} (corr={corr_lr:.4f})")

    def r2b(xr, yr):
        xl = np.asarray(xr, dtype=np.float64) - dx_lr
        yl = np.asarray(yr, dtype=np.float64) - dy_lr
        xb = M_l2b[0, 0] * xl + M_l2b[0, 1] * yl + M_l2b[0, 2]
        yb = M_l2b[1, 0] * xl + M_l2b[1, 1] * yl + M_l2b[1, 2]
        return xb, yb

    # 4. Separate color channels in RIGHT panel (clean dark background!)
    H_r, S_r, V_r = hsv_r_clean[:, :, 0], hsv_r_clean[:, :, 1], hsv_r_clean[:, :, 2]
    sat = (S_r > 75) & (V_r > 55)
    m_green  = sat & (H_r >= 42) & (H_r <= 82)
    m_cyan   = sat & (H_r >= 83) & (H_r <= 104)
    m_blue   = sat & (H_r >= 105) & (H_r <= 138)
    m_pink   = sat & (H_r >= 140) & (H_r <= 179)
    m_orange = sat & (H_r >= 5) & (H_r <= 41)

    # Symmetry axis xc_r from green head forehead y=400..700
    xcs = []
    for y in range(400, 700, 5):
        xs = np.where(m_green[y])[0]
        if len(xs) >= 2:
            xcs.append(0.5 * (xs.min() + xs.max()))
    xc_r = float(np.median(xcs))
    xc_b, _ = r2b(xc_r, 700.0)
    xc_b = float(xc_b)

    # Exact crown Y and chin Y (centerlines of green stroke near xc_r)
    crown_strip = m_green[185:220, int(xc_r - 12):int(xc_r + 13)]
    cy_c, _ = np.where(crown_strip)
    y_crown_r = 185.0 + float(np.mean(cy_c))

    chin_strip = m_green[1205:1245, int(xc_r - 12):int(xc_r + 13)]
    cy_ch, _ = np.where(chin_strip)
    y_chin_r = 1205.0 + float(np.mean(cy_ch))

    _, y_crown_b = r2b(xc_r, y_crown_r)
    _, y_chin_b  = r2b(xc_r, y_chin_r)
    y_crown_b = float(y_crown_b)
    y_chin_b  = float(y_chin_b)
    print(f"[3/4] Symmetry xc_r={xc_r:.2f} -> xc_b={xc_b:.2f} | crown_b={y_crown_b:.2f}, chin_b={y_chin_b:.2f}, head_h_b={y_chin_b - y_crown_b:.2f}")

    # ---------------- A. DENSE HEAD SILHOUETTE ----------------
    head_ys_r = []
    head_dxs_r = []
    for y in range(int(round(y_crown_r)) + 4, int(round(y_chin_r)) - 3, 2):
        vals = []
        for side in (+1, -1):
            row = m_green[y]
            if side == +1:
                xs = np.where(row[int(xc_r):])[0].astype(np.float64)
            else:
                xs = (xc_r - np.where(row[:int(xc_r)])[0]).astype(np.float64)
                xs = np.sort(xs)
            if len(xs) == 0:
                continue
            splits = np.where(np.diff(xs) > 6.0)[0]
            segs = np.split(xs, splits + 1)
            centers = [float(np.mean(s)) for s in segs if len(s) >= 1]
            if y > 1175:
                if head_dxs_r:
                    prev = head_dxs_r[-1]
                    cands = [c for c in centers if c <= prev + 4.0]
                    if cands:
                        vals.append(min(cands, key=lambda c: abs(c - prev)))
                else:
                    vals.append(min(centers))
            elif 785 <= y <= 1015:
                cands = [c for c in centers if 270.0 <= c <= 385.0]
                if cands:
                    if head_dxs_r:
                        prev = head_dxs_r[-1]
                        vals.append(min(cands, key=lambda c: abs(c - prev)))
                    else:
                        vals.append(min(cands))
            else:
                if head_dxs_r:
                    prev = head_dxs_r[-1]
                    cands = [c for c in centers if abs(c - prev) < 45.0]
                    if cands:
                        vals.append(min(cands, key=lambda c: abs(c - prev)))
                else:
                    vals.append(max(centers))
        if vals:
            head_ys_r.append(float(y))
            head_dxs_r.append(float(np.mean(vals)))

    head_ys_r = np.array(head_ys_r, dtype=np.float64)
    head_dxs_r = np.array(head_dxs_r, dtype=np.float64)
    med = np.array([np.median(head_dxs_r[max(0, i-4):min(len(head_dxs_r), i+5)]) for i in range(len(head_dxs_r))])
    good = np.abs(head_dxs_r - med) < 5.0
    head_ys_r = head_ys_r[good]
    head_dxs_r = head_dxs_r[good]
    head_dxs_r_sm = smooth_1d(head_ys_r, head_dxs_r, s_factor=0.35, k=3)

    y_grid_r = np.linspace(y_crown_r + 4.0, y_chin_r - 4.0, 180)
    dx_grid_r = np.interp(y_grid_r, head_ys_r, head_dxs_r_sm)
    y_all_r = np.concatenate([[y_crown_r], y_grid_r, [y_chin_r]])
    dx_all_r = np.concatenate([[0.0], np.maximum(0.0, dx_grid_r), [0.0]])
    xb_sil, yb_sil = r2b(xc_r + dx_all_r, y_all_r)
    head_sil_y_b  = yb_sil
    head_sil_dx_b = xb_sil - xc_b

    # ---------------- B. EAR OUTER CONTOUR ----------------
    ear_ys_r, ear_out_r, ear_in_r = [], [], []
    for y in range(792, 1020, 2):
        outs, ins = [], []
        hd_dx = float(np.interp(y, head_ys_r, head_dxs_r_sm))
        for side in (+1, -1):
            row = m_green[y]
            if side == +1:
                xs = np.where(row[int(xc_r):])[0].astype(np.float64)
            else:
                xs = (xc_r - np.where(row[:int(xc_r)])[0]).astype(np.float64)
            xs_ear = np.sort(xs[xs > hd_dx + 6.0])
            if len(xs_ear) >= 2:
                splits = np.where(np.diff(xs_ear) > 6.0)[0]
                segs = np.split(xs_ear, splits + 1)
                outs.append(float(np.mean(segs[-1])))
                ins.append(hd_dx)
        if outs:
            ear_ys_r.append(float(y))
            ear_out_r.append(float(np.mean(outs)))
            ear_in_r.append(float(np.mean(ins)))

    ear_ys_r = np.array(ear_ys_r, dtype=np.float64)
    ear_out_r = np.array(ear_out_r, dtype=np.float64)
    ear_in_r = np.array(ear_in_r, dtype=np.float64)
    ear_out_r_sm = smooth_1d(ear_ys_r, ear_out_r, s_factor=0.5, k=3)
    xb_eo, yb_eo = r2b(xc_r + ear_out_r_sm, ear_ys_r)
    xb_ei, _     = r2b(xc_r + ear_in_r, ear_ys_r)
    ear_y_b = yb_eo
    ear_dx_out_b = xb_eo - xc_b
    ear_dx_in_b  = xb_ei - xc_b

    # ---------------- C. CYAN SCLERA UPPER & LOWER EYELID CURVES ----------------
    scl_R_mask = np.zeros_like(m_cyan, dtype=np.uint8)
    scl_L_mask = np.zeros_like(m_cyan, dtype=np.uint8)
    for side, dst in ((+1, scl_R_mask), (-1, scl_L_mask)):
        half = (m_cyan & ((np.arange(right.shape[1])[None, :] > xc_r) if side == +1 else (np.arange(right.shape[1])[None, :] < xc_r))).astype(np.uint8)
        n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(half, 8)
        big_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        dst[lab == big_id] = 1

    dx_min_c = int(np.where(scl_R_mask)[1].min() - xc_r)
    dx_max_c = int(np.where(scl_R_mask)[1].max() - xc_r)
    scl_dx_list, scl_yt_list, scl_yb_list = [], [], []
    for dx_i in range(dx_min_c, dx_max_c + 1):
        yts, ybs = [], []
        for side, mask_s in ((+1, scl_R_mask), (-1, scl_L_mask)):
            x_idx = int(round(xc_r + side * dx_i))
            if 0 <= x_idx < right.shape[1]:
                ys = np.where(mask_s[:, x_idx] > 0)[0]
                if len(ys) >= 1:
                    splits = np.where(np.diff(ys) > 4)[0]
                    segs = np.split(ys, splits + 1)
                    if len(segs) >= 2:
                        yts.append(float(np.mean(segs[0])))
                        ybs.append(float(np.mean(segs[-1])))
                    else:
                        yts.append(float(segs[0].min() + 1.5))
                        ybs.append(float(segs[0].max() - 1.5))
        if yts and ybs:
            scl_dx_list.append(float(dx_i))
            scl_yt_list.append(float(np.mean(yts)))
            scl_yb_list.append(float(np.mean(ybs)))

    scl_dx_r = np.array(scl_dx_list, dtype=np.float64)
    scl_yt_r = np.array(scl_yt_list, dtype=np.float64)
    scl_yb_r = np.array(scl_yb_list, dtype=np.float64)
    scl_yt_sm = smooth_1d(scl_dx_r, scl_yt_r, s_factor=0.35, k=3)
    scl_yb_sm = smooth_1d(scl_dx_r, scl_yb_r, s_factor=0.35, k=3)
    y_in_canth = 0.5 * (scl_yt_r[0] + scl_yb_r[0])
    y_out_canth = 0.5 * (scl_yt_r[-1] + scl_yb_r[-1])
    scl_yt_sm[0] = scl_yb_sm[0] = y_in_canth
    scl_yt_sm[-1] = scl_yb_sm[-1] = y_out_canth

    dx_u_r = np.linspace(scl_dx_r[0], scl_dx_r[-1], 80)
    yt_u_r = np.interp(dx_u_r, scl_dx_r, scl_yt_sm)
    yb_u_r = np.interp(dx_u_r, scl_dx_r, scl_yb_sm)
    xb_st, yb_st = r2b(xc_r + dx_u_r, yt_u_r)
    _,     yb_sb = r2b(xc_r + dx_u_r, yb_u_r)
    scl_dx_b = xb_st - xc_b
    scl_yt_b = yb_st
    scl_yb_b = yb_sb

    # ---------------- D. BLUE DOUBLE-EYELID CREASE ----------------
    blue_R = m_blue & (np.arange(right.shape[1])[None, :] > xc_r)
    ys_bl, xs_bl = np.where(blue_R)
    b_dx_l, b_y_l = [], []
    for x in range(int(xs_bl.min()), int(xs_bl.max()) + 1, 2):
        ys = np.where(blue_R[:, x])[0]
        if len(ys):
            b_dx_l.append(float(x - xc_r))
            b_y_l.append(float(np.mean(ys)))
    b_dx_r = np.array(b_dx_l); b_y_r = np.array(b_y_l)
    xb_cr, yb_cr = r2b(xc_r + b_dx_r, b_y_r)
    crease_dx_b = xb_cr - xc_b
    crease_y_b  = yb_cr

    # ---------------- E. ORANGE EYEBROW, UPPER LASH, IRIS/PUPIL, NOSE ----------------
    or_R = (m_orange & (np.arange(right.shape[1])[None, :] > xc_r - 15)).astype(np.uint8)
    n_cc, lab_o, stats_o, cent_o = cv2.connectedComponentsWithStats(or_R, 8)

    brow_mask = np.zeros_like(or_R)
    lash_up_mask = np.zeros_like(or_R)
    iris_ring_mask = np.zeros_like(or_R)
    pupil_mask = np.zeros_like(or_R)
    lash_lo_mask = np.zeros_like(or_R)
    nose_pts_y = []

    for i in range(1, n_cc):
        x, y, w, h, a = stats_o[i]
        cx, cy = cent_o[i]
        if a < 20:
            continue
        if 645 <= cy <= 730 and w > 120:
            brow_mask[lab_o == i] = 1
        elif 750 <= y <= 840 and w > 140 and a > 800:
            lash_up_mask[lab_o == i] = 1
        elif 960 <= cy <= 1005 and abs(cx - xc_r) < 15:
            ys_n = np.where(lab_o == i)[0]
            nose_pts_y.extend(ys_n.tolist())
        elif 918 <= cy <= 942 and (x - xc_r) > 120:
            lash_lo_mask[lab_o == i] = 1
        elif 825 <= cy <= 895 and 160 <= (cx - xc_r) <= 225 and 25 <= w <= 60 and 30 <= h <= 70:
            pupil_mask[lab_o == i] = 1
        elif 800 <= y <= 925 and 125 <= (x - xc_r) <= 270:
            iris_ring_mask[lab_o == i] = 1

    # Eyebrow curves
    by_s, bx_s = np.where(brow_mask > 0)
    br_dx_r, br_yt_r, br_yb_r = [], [], []
    for x in range(int(bx_s.min()), int(bx_s.max()) + 1, 2):
        ys = np.where(brow_mask[:, x] > 0)[0]
        if len(ys):
            br_dx_r.append(float(x - xc_r))
            br_yt_r.append(float(ys.min()))
            br_yb_r.append(float(ys.max()))
    br_dx_r = np.array(br_dx_r); br_yt_r = np.array(br_yt_r); br_yb_r = np.array(br_yb_r)
    xb_br, yb_brt = r2b(xc_r + br_dx_r, br_yt_r)
    _,     yb_brb = r2b(xc_r + br_dx_r, br_yb_r)
    brow_dx_b = xb_br - xc_b
    brow_yt_b = yb_brt
    brow_yb_b = yb_brb

    # Upper lash bbox (in bald coords)
    ly_s, lx_s = np.where(lash_up_mask > 0)
    lxb_min, lyb_min = r2b(lx_s.min(), ly_s.min())
    lxb_max, lyb_max = r2b(lx_s.max(), ly_s.max())

    # Pupil & Iris geometry
    py_s, px_s = np.where(pupil_mask > 0)
    pup_cx_r = 0.5 * (px_s.min() + px_s.max())
    pup_cy_r = 0.5 * (py_s.min() + py_s.max())
    pup_rx_r = 0.5 * (px_s.max() - px_s.min())
    pup_ry_r = 0.5 * (py_s.max() - py_s.min())

    iy_s, ix_s = np.where((iris_ring_mask > 0) | (pupil_mask > 0))
    ir_cx_r = 0.5 * (ix_s.min() + ix_s.max())
    ir_rx_r = 0.5 * (ix_s.max() - ix_s.min())
    ir_cy_r = pup_cy_r
    ir_ry_r = ir_rx_r * 1.04

    ir_cx_b, ir_cy_b = r2b(ir_cx_r, ir_cy_r)
    pup_cx_b, pup_cy_b = r2b(pup_cx_r, pup_cy_r)
    s_avg = 0.5 * (M_l2b[0, 0] + M_l2b[1, 1])

    y_nose_r = float(np.mean(nose_pts_y)) if nose_pts_y else 980.0
    _, y_nose_b = r2b(xc_r, y_nose_r)

    # ---------------- F. PINK MOUTH CURVE ----------------
    py_m, px_m = np.where(m_pink)
    m_dx_r, m_y_r = [], []
    for x in range(int(px_m.min()), int(px_m.max()) + 1, 2):
        ys = np.where(m_pink[:, x])[0]
        if len(ys):
            m_dx_r.append(float(x - xc_r))
            m_y_r.append(float(np.mean(ys)))
    m_dx_r = np.array(m_dx_r); m_y_r = np.array(m_y_r)
    m_dx_u = np.linspace(-max(abs(m_dx_r.min()), abs(m_dx_r.max())), max(abs(m_dx_r.min()), abs(m_dx_r.max())), 41)
    m_y_sym = 0.5 * (np.interp(m_dx_u, m_dx_r, m_y_r) + np.interp(-m_dx_u, m_dx_r, m_y_r))
    xb_m, yb_m = r2b(xc_r + m_dx_u, m_y_sym)
    mouth_dx_b = xb_m - xc_b
    mouth_y_b  = yb_m

    # ---------------- G. WARP WIREFRAME & FEATURE MASKS INTO BALD PIXEL SPACE ----------------
    T_r2l = np.array([[1.0, 0.0, -dx_lr], [0.0, 1.0, -dy_lr], [0.0, 0.0, 1.0]], dtype=np.float64)
    M_r2b = M_l2b @ T_r2l

    CROP_BOX = [788, 80, 1888, 1180]
    T_b2crop = np.array([[1.0, 0.0, -CROP_BOX[0]], [0.0, 1.0, -CROP_BOX[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
    M_r2crop = (T_b2crop @ M_r2b)[:2, :]

    wire_rgb_crop = cv2.warpAffine(cv2.cvtColor(right, cv2.COLOR_BGR2RGB), M_r2crop, (1100, 1100), flags=cv2.INTER_LINEAR)
    wire_rgb_crop[:90, :, :] = 0
    wire_sat_crop = cv2.warpAffine((sat.astype(np.uint8) * 255), M_r2crop, (1100, 1100), flags=cv2.INTER_LINEAR)
    wire_sat_crop[:90, :] = 0

    lash_up_full = cv2.warpAffine(lash_up_mask * 255, M_r2b[:2, :], (Wb, Hb), flags=cv2.INTER_LINEAR)
    lash_lo_full = cv2.warpAffine(lash_lo_mask * 255, M_r2b[:2, :], (Wb, Hb), flags=cv2.INTER_LINEAR)
    brow_full    = cv2.warpAffine(brow_mask * 255,    M_r2b[:2, :], (Wb, Hb), flags=cv2.INTER_LINEAR)
    crease_full  = cv2.warpAffine((blue_R.astype(np.uint8) * 255), M_r2b[:2, :], (Wb, Hb), flags=cv2.INTER_LINEAR)
    mouth_full   = cv2.warpAffine((m_pink.astype(np.uint8) * 255), M_r2b[:2, :], (Wb, Hb), flags=cv2.INTER_LINEAR)

    # Also build exact filled binary head+ear target mask in 1100x1100 crop space for Stage 5 Render-in-the-Loop!
    head_mask_crop = np.zeros((1100, 1100), dtype=np.uint8)
    ox, oy = CROP_BOX[0], CROP_BOX[1]
    # Closed bare-head polygon
    poly_r = np.column_stack([xc_b + head_sil_dx_b - ox, head_sil_y_b - oy])
    poly_l = np.column_stack([xc_b - head_sil_dx_b[::-1] - ox, head_sil_y_b[::-1] - oy])
    poly_h = np.vstack([poly_r, poly_l]).astype(np.int32)
    cv2.fillPoly(head_mask_crop, [poly_h], 255)
    # Add left and right ear polygons
    for sgn in (+1, -1):
        ep_o = np.column_stack([xc_b + sgn * ear_dx_out_b - ox, ear_y_b - oy])
        ep_i = np.column_stack([xc_b + sgn * ear_dx_in_b[::-1] - ox, ear_y_b[::-1] - oy])
        cv2.fillPoly(head_mask_crop, [np.vstack([ep_o, ep_i]).astype(np.int32)], 255)

    np.savez_compressed(
        OUT_MASKS,
        wire_rgb_crop=wire_rgb_crop,
        wire_sat_crop=wire_sat_crop,
        head_mask_crop=head_mask_crop,
        lash_up_full=lash_up_full,
        lash_lo_full=lash_lo_full,
        brow_full=brow_full,
        crease_full=crease_full,
        mouth_full=mouth_full,
        M_r2b=M_r2b,
        M_l2b=M_l2b,
    )

    truth = {
        "source_contour_image": CONTOUR_IMG,
        "source_bald_image": BALD_IMG,
        "bald_size": [Wb, Hb],
        "crop_box": CROP_BOX,
        "ecc_cc": round(float(cc), 5),
        "M_l2b": M_l2b[:2].tolist(),
        "M_r2b": M_r2b[:2].tolist(),
        "xc": round(xc_b, 3),
        "y_crown": round(y_crown_b, 3),
        "y_chin": round(y_chin_b, 3),
        "head_h_px": round(y_chin_b - y_crown_b, 3),
        "eye_in": round(float(scl_dx_b[0]), 3),
        "eye_out": round(float(scl_dx_b[-1]), 3),
        "eye_top": round(float(scl_yt_b.min()), 3),
        "eye_bot": round(float(scl_yb_b.max()), 3),
        "eye_inner_canthus": [round(float(scl_dx_b[0]), 3), round(float(scl_yt_b[0]), 3)],
        "eye_outer_canthus": [round(float(scl_dx_b[-1]), 3), round(float(scl_yt_b[-1]), 3)],
        "iris_cx_dx": round(float(ir_cx_b - xc_b), 3),
        "iris_cy": round(float(ir_cy_b), 3),
        "iris_rx": round(float(ir_rx_r * s_avg), 3),
        "iris_ry": round(float(ir_ry_r * s_avg), 3),
        "pupil_cx_dx": round(float(pup_cx_b - xc_b), 3),
        "pupil_cy": round(float(pup_cy_b), 3),
        "pupil_rx": round(float(pup_rx_r * s_avg), 3),
        "pupil_ry": round(float(pup_ry_r * s_avg), 3),
        "lash_up_dx_bounds": [round(float(lxb_min - xc_b), 3), round(float(lxb_max - xc_b), 3)],
        "lash_up_y_bounds": [round(float(lyb_min), 3), round(float(lyb_max), 3)],
        "y_brow": round(float(0.5 * (brow_yt_b.mean() + brow_yb_b.mean())), 3),
        "brow_dx_bounds": [round(float(brow_dx_b.min()), 3), round(float(brow_dx_b.max()), 3)],
        "brow_y_bounds": [round(float(brow_yt_b.min()), 3), round(float(brow_yb_b.max()), 3)],
        "y_nose": round(float(y_nose_b), 3),
        "y_mouth": round(float(np.mean(mouth_y_b)), 3),
        "w_mouth": round(float(mouth_dx_b.max() - mouth_dx_b.min()), 3),
        "ear_y_bounds": [round(float(ear_y_b.min()), 3), round(float(ear_y_b.max()), 3)],
        "ear_dx_out_max": round(float(ear_dx_out_b.max()), 3),
        "curves": {
            "head_sil_y":  [round(float(v), 3) for v in head_sil_y_b],
            "head_sil_dx": [round(float(v), 3) for v in head_sil_dx_b],
            "ear_y":       [round(float(v), 3) for v in ear_y_b],
            "ear_dx_out":  [round(float(v), 3) for v in ear_dx_out_b],
            "ear_dx_in":   [round(float(v), 3) for v in ear_dx_in_b],
            "sclera_dx":   [round(float(v), 3) for v in scl_dx_b],
            "sclera_yt":   [round(float(v), 3) for v in scl_yt_b],
            "sclera_yb":   [round(float(v), 3) for v in scl_yb_b],
            "crease_dx":   [round(float(v), 3) for v in crease_dx_b],
            "crease_y":    [round(float(v), 3) for v in crease_y_b],
            "brow_dx":     [round(float(v), 3) for v in brow_dx_b],
            "brow_yt":     [round(float(v), 3) for v in brow_yt_b],
            "brow_yb":     [round(float(v), 3) for v in brow_yb_b],
            "mouth_dx":    [round(float(v), 3) for v in mouth_dx_b],
            "mouth_y":     [round(float(v), 3) for v in mouth_y_b],
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(truth, f, ensure_ascii=False, indent=2)

    vis = img_b[CROP_BOX[1]:CROP_BOX[3], CROP_BOX[0]:CROP_BOX[2]].copy()
    for sgn in (+1, -1):
        pts_h = np.column_stack([xc_b + sgn * head_sil_dx_b - ox, head_sil_y_b - oy]).astype(np.int32)
        cv2.polylines(vis, [pts_h], False, (0, 255, 0), 2, cv2.LINE_AA)
        pts_e = np.column_stack([xc_b + sgn * ear_dx_out_b - ox, ear_y_b - oy]).astype(np.int32)
        cv2.polylines(vis, [pts_e], False, (0, 220, 120), 2, cv2.LINE_AA)
        pts_st = np.column_stack([xc_b + sgn * scl_dx_b - ox, scl_yt_b - oy]).astype(np.int32)
        pts_sb = np.column_stack([xc_b + sgn * scl_dx_b - ox, scl_yb_b - oy]).astype(np.int32)
        cv2.polylines(vis, [pts_st], False, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.polylines(vis, [pts_sb], False, (255, 255, 0), 2, cv2.LINE_AA)
        pts_br = np.column_stack([xc_b + sgn * brow_dx_b - ox, 0.5 * (brow_yt_b + brow_yb_b) - oy]).astype(np.int32)
        cv2.polylines(vis, [pts_br], False, (0, 165, 255), 2, cv2.LINE_AA)
        cv2.ellipse(vis, (int(round(xc_b + sgn * (ir_cx_b - xc_b) - ox)), int(round(ir_cy_b - oy))),
                    (int(round(ir_rx_r * s_avg)), int(round(ir_ry_r * s_avg))), 0, 0, 360, (0, 140, 255), 1, cv2.LINE_AA)
    pts_m = np.column_stack([xc_b + mouth_dx_b - ox, mouth_y_b - oy]).astype(np.int32)
    cv2.polylines(vis, [pts_m], False, (200, 80, 255), 2, cv2.LINE_AA)
    cv2.imencode(".png", vis)[1].tofile(OUT_VERIFY)

    print(f"[4/4] Saved {OUT_JSON} & {OUT_MASKS}")
    print(f"      Sclera dx=[{truth['eye_in']}..{truth['eye_out']}], Y=[{truth['eye_top']}..{truth['eye_bot']}]")
    print(f"      Inner canthus={truth['eye_inner_canthus']}, Outer canthus={truth['eye_outer_canthus']}")
    print(f"      Iris center dx={truth['iris_cx_dx']}, cy={truth['iris_cy']}, rx={truth['iris_rx']}, ry={truth['iris_ry']}")
    print(f"      Ear Y={truth['ear_y_bounds']}, max_dx={truth['ear_dx_out_max']}")
    print(f"      Brow Y={truth['brow_y_bounds']}, dx={truth['brow_dx_bounds']} | Mouth Y={truth['y_mouth']}, W={truth['w_mouth']}")


if __name__ == "__main__":
    main()
