# -*- coding: utf-8 -*-
r"""
Stage 1 of v9 Pixel-Level Alignment Pipeline:
Extracts dense, symmetric, sub-pixel centerlines directly from the user-approved
reference wireframe `${KKS_REF_DIR}\头模轮廓图.jpeg` and registers them
1:1 into `${KKS_REF_DIR}\头的素模型.jpeg` (2678x1504) pixel space.

Outputs:
  - `work/kk_extracted/v9_truth_curves.json`
  - `work/kk_extracted/v9_wireframe_overlay_1100.png` (exact RGBA wireframe in crop_box [788,80,1888,1180])
  - `work/kk_extracted/v9_truth_masks_1100.npz` (exact binary/soft masks for render-in-the-loop verification)
"""
import os
import json
import cv2
import numpy as np
from scipy.interpolate import UnivariateSpline, interp1d

P_CONTOUR = os.path.expandvars(r"${KKS_REF_DIR}\头模轮廓图.jpeg")
P_BALD    = os.path.expandvars(r"${KKS_REF_DIR}\头的素模型.jpeg")
OUT_JSON  = r"work\kk_extracted\v9_truth_curves.json"
OUT_OVL   = r"work\kk_extracted\v9_wireframe_overlay_1100.png"
OUT_MASKS = r"work\kk_extracted\v9_truth_masks_1100.npz"

CROP_BOX = [788, 80, 1888, 1180]  # 1100x1100 square crop in 头的素模型.jpeg


def main():
    img_c = cv2.imdecode(np.fromfile(P_CONTOUR, dtype=np.uint8), cv2.IMREAD_COLOR)
    img_b = cv2.imdecode(np.fromfile(P_BALD, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img_c is not None and img_b is not None

    H_c, W_c = img_c.shape[:2]
    H_b, W_b = img_b.shape[:2]

    # 1) Split 头模轮廓图.jpeg into left (overlay on photo) and right (pure wireframe on dark bg)
    col_mean = img_c.mean(axis=(0, 2))
    split_x = int(np.where(col_mean < 60)[0][0])
    left  = img_c[:, :split_x]
    right = img_c[:, split_x:]
    H_r, W_r = right.shape[:2]

    # 2) Sub-pixel shift from left panel green mask -> right panel green mask
    hsv_l = cv2.cvtColor(left, cv2.COLOR_BGR2HSV)
    hsv_r = cv2.cvtColor(right, cv2.COLOR_BGR2HSV)
    g_l = ((hsv_l[:, :, 0] >= 55) & (hsv_l[:, :, 0] <= 88) & (hsv_l[:, :, 1] > 80) & (hsv_l[:, :, 2] > 80)).astype(np.float32)
    g_r = ((hsv_r[:, :, 0] >= 55) & (hsv_r[:, :, 0] <= 88) & (hsv_r[:, :, 1] > 80) & (hsv_r[:, :, 2] > 80)).astype(np.float32)

    res_gr = cv2.matchTemplate(g_r, g_l[150:1350, 150:1250], cv2.TM_CCOEFF_NORMED)
    _, mx_gr, _, loc_gr = cv2.minMaxLoc(res_gr)
    dx_l2r = float(loc_gr[0] - 150)
    dy_l2r = float(loc_gr[1] - 150)

    # 3) Sub-pixel scale & offset from left panel -> 头的素模型.jpeg
    # Mask out colored strokes in left panel so registration locks onto pure skin/eyes/hairline pixels
    stroke_l = (hsv_l[:, :, 1] > 110) & (hsv_l[:, :, 2] > 70)
    g_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    g_l_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    patch = g_l_gray[250:1150, 250:1150]
    best = (-1.0, 0.78, 0, 0)
    for sc in np.linspace(0.776, 0.783, 71):
        tw = int(round(patch.shape[1] * sc))
        th = int(round(patch.shape[0] * sc))
        tpl = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(g_b, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[0]:
            best = (float(mx), float(sc), int(loc[0]), int(loc[1]))
    corr_lb, sc_l2b, lx_m, ly_m = best
    # Sub-pixel parabolic refinement on matchTemplate response at optimal scale
    tw = int(round(patch.shape[1] * sc_l2b))
    th = int(round(patch.shape[0] * sc_l2b))
    tpl = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_AREA)
    res = cv2.matchTemplate(g_b, tpl, cv2.TM_CCOEFF_NORMED)
    sub_x = lx_m
    sub_y = ly_m
    if 1 <= lx_m < res.shape[1] - 1:
        v0, v1, v2 = float(res[ly_m, lx_m - 1]), float(res[ly_m, lx_m]), float(res[ly_m, lx_m + 1])
        denom = v0 - 2.0 * v1 + v2
        if abs(denom) > 1e-9:
            sub_x += float(np.clip(0.5 * (v0 - v2) / denom, -0.5, 0.5))
    if 1 <= ly_m < res.shape[0] - 1:
        v0, v1, v2 = float(res[ly_m - 1, lx_m]), float(res[ly_m, lx_m]), float(res[ly_m + 1, lx_m])
        denom = v0 - 2.0 * v1 + v2
        if abs(denom) > 1e-9:
            sub_y += float(np.clip(0.5 * (v0 - v2) / denom, -0.5, 0.5))
    x0_l2b = float(sub_x - 250.0 * sc_l2b)
    y0_l2b = float(sub_y - 250.0 * sc_l2b)

    print(f"[Reg] left->right: corr={mx_gr:.5f}, shift=({dx_l2r:+.2f}, {dy_l2r:+.2f})")
    print(f"[Reg] left->bald : corr={corr_lb:.5f}, scale={sc_l2b:.6f}, origin=({x0_l2b:.3f}, {y0_l2b:.3f})")

    def r2b(xr, yr):
        return x0_l2b + (xr - dx_l2r) * sc_l2b, y0_l2b + (yr - dy_l2r) * sc_l2b

    # 4) Find exact symmetry axis xc_r on right panel using green + cyan + orange masks
    y_grid_r = np.arange(H_r)[:, None]
    x_grid_r = np.arange(W_r)[None, :]
    body_r = y_grid_r >= 120  # exclude top legend if any

    bg_r = np.median(right.reshape(-1, 3), axis=0)
    dist_bg = np.linalg.norm(right.astype(np.float32) - bg_r[None, None, :], axis=2)

    m_green  = body_r & (dist_bg > 38) & (hsv_r[:, :, 0] >= 55)  & (hsv_r[:, :, 0] <= 88)  & (hsv_r[:, :, 1] > 60)
    m_cyan   = body_r & (dist_bg > 38) & (hsv_r[:, :, 0] >= 89)  & (hsv_r[:, :, 0] <= 108) & (hsv_r[:, :, 1] > 55)
    m_blue   = body_r & (dist_bg > 38) & (hsv_r[:, :, 0] >= 109) & (hsv_r[:, :, 0] <= 138) & (hsv_r[:, :, 1] > 65) & (y_grid_r >= 730) & (y_grid_r <= 820)
    m_orange = body_r & (dist_bg > 38) & (hsv_r[:, :, 0] >= 5)   & (hsv_r[:, :, 0] <= 38)  & (hsv_r[:, :, 1] > 55)
    m_pink   = body_r & (dist_bg > 35) & (hsv_r[:, :, 0] >= 145) & (hsv_r[:, :, 0] <= 178) & (hsv_r[:, :, 1] > 50) & (y_grid_r >= 1055) & (y_grid_r <= 1115) & (np.abs(x_grid_r - 730.0) < 120)

    # Symmetry axis search combining green & cyan
    sym_mask = (m_green | m_cyan).astype(np.float32)
    ys_s, xs_s = np.where(sym_mask > 0.5)
    best_xc = (-1.0, 730.0)
    for cx in np.linspace(725.0, 736.0, 221):
        xm = np.round(2.0 * cx - xs_s).astype(int)
        vld = (xm >= 0) & (xm < W_r)
        sc_sym = float(sym_mask[ys_s[vld], xm[vld]].mean())
        if sc_sym > best_xc[0]:
            best_xc = (sc_sym, float(cx))
    xc_r = best_xc[1]
    xc_b, _ = r2b(xc_r, 0.0)
    print(f"[Sym] right xc_r={xc_r:.3f} (overlap={best_xc[0]:.4f}) -> bald xc={xc_b:.3f}")

    # Helper: extract symmetric centerline clusters in right-panel pixels, averaged across left & right sides
    def scan_symmetric_x_clusters(mask, y_min, y_max, gap_px=8):
        """For each row y, fold both halves onto dx = |x - xc_r| and return sub-pixel cluster centers."""
        rows = {}
        for yr in range(y_min, y_max + 1):
            xs = np.where(mask[yr])[0]
            if len(xs) == 0:
                continue
            dxs = np.sort(np.abs(xs.astype(np.float64) - xc_r))
            gaps = np.where(np.diff(dxs) > gap_px)[0]
            starts = np.r_[0, gaps + 1]
            ends = np.r_[gaps, len(dxs) - 1]
            cls = []
            for s, e in zip(starts, ends):
                seg = dxs[s:e + 1]
                cls.append((float(np.mean(seg)), float(seg.min()), float(seg.max()), int(len(seg))))
            rows[yr] = cls
        return rows

    # 5) Extract exact crown Y and chin Y (centerlines of green stroke at x near xc_r)
    crown_band = m_green & (np.abs(x_grid_r - xc_r) <= 12.0) & (y_grid_r < 300)
    yc_pts = np.where(crown_band)[0]
    y_crown_r = float(np.median(yc_pts))
    chin_band = m_green & (np.abs(x_grid_r - xc_r) <= 12.0) & (y_grid_r > 1150) & (y_grid_r < 1300)
    ych_pts = np.where(chin_band)[0]
    y_chin_r = float(np.median(ych_pts))
    _, y_crown_b = r2b(xc_r, y_crown_r)
    _, y_chin_b  = r2b(xc_r, y_chin_r)
    head_h_b = y_chin_b - y_crown_b
    print(f"[Head] crown_r={y_crown_r:.2f} -> bald={y_crown_b:.2f} | chin_r={y_chin_r:.2f} -> bald={y_chin_b:.2f} | H={head_h_b:.2f}px")

    # 6) Trace continuous HEAD silhouette & EAR outer silhouette separately!
    green_rows = scan_symmetric_x_clusters(m_green, int(round(y_crown_r)) + 2, int(round(y_chin_r)) - 1, gap_px=8)

    # First collect unambiguous bare-head contour rows:
    # Above ear (y_r < 790) -> single outer cluster; below ear (y_r > 1030 and y_r < y_chin_r - 2) -> inner-most jaw cluster (not neck!)
    # Wait: at y_r > 1185, neck line appears OUTSIDE chin (dx ~ 88 vs chin dx ~ 51). So for y_r > 1130, head jaw is the INNERMOST cluster!
    # In ear zone (790 <= y_r <= 1030): head contour smoothly transitions from dx_r~380 (at y_r=785) down to dx_r~285 (at y_r=1035),
    # while ear outer contour bulges out to dx_r~428!
    head_raw_y = []
    head_raw_dx = []
    ear_out_y = []
    ear_out_dx = []
    ear_in_y = []
    ear_in_dx = []

    # Track smooth head curve from top down using expected dx continuity
    prev_head_dx = None
    for yr in sorted(green_rows.keys()):
        cls = green_rows[yr]
        # Filter tiny noise (len < 2)
        cls_f = [c for c in cls if c[3] >= 2]
        if not cls_f:
            continue
        if yr < 790:
            # Top/temple: take outermost cluster
            dx_val = cls_f[-1][0]
            head_raw_y.append(float(yr))
            head_raw_dx.append(dx_val)
            prev_head_dx = dx_val
        elif yr <= 1040:
            # Ear zone!
            # Expected head contour declines linearly from ~380 at yr=790 to ~288 at yr=1040
            exp_h = 382.0 - (yr - 790.0) * (382.0 - 288.0) / (1040.0 - 790.0)
            # Pick cluster closest to expected head contour (within 22px)
            best_h = min(cls_f, key=lambda c: abs(c[0] - exp_h))
            if abs(best_h[0] - exp_h) < 22.0:
                head_raw_y.append(float(yr))
                head_raw_dx.append(best_h[0])
                prev_head_dx = best_h[0]
            # Ear outer silhouette is the outermost cluster strictly outside head contour (dx > exp_h + 10)
            outer = cls_f[-1]
            if outer[0] > exp_h + 10.0:
                ear_out_y.append(float(yr))
                ear_out_dx.append(outer[0])
                ear_in_y.append(float(yr))
                ear_in_dx.append(best_h[0] if abs(best_h[0] - exp_h) < 22.0 else exp_h)
        else:
            # Lower jaw & chin: neck line branches out at yr >= 1170 at dx ~ 110..120 while chin narrows to 0!
            # Pick cluster closest to prev_head_dx and monotonically decreasing (<= prev_head_dx + 3)
            cands = [c for c in cls_f if c[0] <= (prev_head_dx + 4.0 if prev_head_dx else 400.0)]
            if cands:
                # Choose closest to previous head dx
                best_j = min(cands, key=lambda c: abs(c[0] - prev_head_dx))
                if abs(best_j[0] - prev_head_dx) < 35.0:
                    head_raw_y.append(float(yr))
                    head_raw_dx.append(best_j[0])
                    prev_head_dx = best_j[0]

    # Convert head & ear curves to bald_ref pixel space and fit C2 smooth splines
    head_y_b = np.array([r2b(xc_r, y)[1] for y in head_raw_y], dtype=np.float64)
    head_dx_b = np.array([d * sc_l2b for d in head_raw_dx], dtype=np.float64)

    # Fit smooth spline (with small smoothing factor so sub-pixel accuracy < 0.25px is kept without jagged steps)
    # Near crown and chin, dx(y) has vertical tangent; keep dense exact interpolation after gentle Savitzky-Golay / median cleaning
    # Remove any 1-row outlier via median filter of width 5
    from scipy.ndimage import median_filter, gaussian_filter1d
    head_dx_clean = median_filter(head_dx_b, size=5)
    # Preserve sharp curvature at very top/bottom 15 rows while smoothing middle slightly
    head_dx_smooth = gaussian_filter1d(head_dx_clean, sigma=1.8)
    head_dx_smooth[:8] = head_dx_clean[:8]
    head_dx_smooth[-8:] = head_dx_clean[-8:]

    # Dense 240-point head silhouette table from y_crown_b to y_chin_b
    y_dense_head = np.linspace(y_crown_b, y_chin_b, 240)
    f_head_dx = interp1d(
        np.r_[y_crown_b, head_y_b, y_chin_b],
        np.r_[0.0, head_dx_smooth, 0.0],
        kind="linear", bounds_error=False, fill_value=0.0
    )
    dx_dense_head = f_head_dx(y_dense_head)

    # Ear outer & inner contour in bald_ref pixels
    ear_y_b = np.array([r2b(xc_r, y)[1] for y in ear_out_y], dtype=np.float64)
    ear_out_dx_b = gaussian_filter1d(median_filter(np.array([d * sc_l2b for d in ear_out_dx]), size=5), sigma=1.2)
    ear_in_dx_b  = gaussian_filter1d(median_filter(np.array([d * sc_l2b for d in ear_in_dx]), size=5), sigma=1.2)
    print(f"[Ear] y_bald=[{ear_y_b.min():.2f}..{ear_y_b.max():.2f}], dx_out_max={ear_out_dx_b.max():.2f}px (n={len(ear_y_b)})")

    # 7) Extract exact CYAN eye sclera upper & lower boundary curves (both eyes averaged symmetrically!)
    # Fold cyan mask symmetrically onto dx_r = |x - xc_r|
    yc_all, xc_all = np.where(m_cyan)
    dxc_all = np.abs(xc_all.astype(np.float64) - xc_r)
    # Bin by integer dx_r
    dx_min_r = int(np.floor(dxc_all.min()))
    dx_max_r = int(np.ceil(dxc_all.max()))
    eye_dx_list = []
    eye_yup_list = []
    eye_ylo_list = []
    for dxi in range(dx_min_r, dx_max_r + 1):
        sel = np.abs(dxc_all - dxi) < 0.75
        ys_col = np.sort(yc_all[sel])
        if len(ys_col) < 2:
            continue
        # Split into upper eyelid stroke and lower eyelid stroke (if separated by > 6px)
        gaps = np.where(np.diff(ys_col) > 6)[0]
        if len(gaps) > 0:
            y_up_c = float(np.mean(ys_col[:gaps[0] + 1]))
            y_lo_c = float(np.mean(ys_col[gaps[-1] + 1:]))
        else:
            # At inner/outer canthus corners where upper & lower meet
            y_up_c = float(np.mean(ys_col))
            y_lo_c = float(np.mean(ys_col))
        eye_dx_list.append(float(dxi))
        eye_yup_list.append(y_up_c)
        eye_ylo_list.append(y_lo_c)

    eye_dx_b  = np.array(eye_dx_list) * sc_l2b
    eye_yup_b = np.array([r2b(xc_r, y)[1] for y in eye_yup_list])
    eye_ylo_b = np.array([r2b(xc_r, y)[1] for y in eye_ylo_list])
    # Gentle smoothing preserving sharp corners
    eye_yup_sm = gaussian_filter1d(eye_yup_b, sigma=1.2)
    eye_ylo_sm = gaussian_filter1d(eye_ylo_b, sigma=1.2)
    eye_yup_sm[0] = eye_ylo_sm[0] = 0.5 * (eye_yup_b[0] + eye_ylo_b[0])
    eye_yup_sm[-1] = eye_ylo_sm[-1] = 0.5 * (eye_yup_b[-1] + eye_ylo_b[-1])

    # Resample to 80 uniform dx points
    eye_dx_u = np.linspace(eye_dx_b[0], eye_dx_b[-1], 80)
    eye_yup_u = np.interp(eye_dx_u, eye_dx_b, eye_yup_sm)
    eye_ylo_u = np.interp(eye_dx_u, eye_dx_b, eye_ylo_sm)
    print(f"[Eye Cyan] dx=[{eye_dx_u[0]:.2f}..{eye_dx_u[-1]:.2f}], y_top={eye_yup_u.min():.2f}, y_bot={eye_ylo_u.max():.2f}, inner_y={eye_yup_u[0]:.2f}, outer_y={eye_yup_u[-1]:.2f}")

    # 8) Extract ORANGE eyebrow, upper lash outer contour, iris center/radius, nose dot
    yo_all, xo_all = np.where(m_orange)
    dxo_all = np.abs(xo_all.astype(np.float64) - xc_r)
    yo_b = np.array([r2b(xc_r, y)[1] for y in yo_all])
    dxo_b = dxo_all * sc_l2b

    # Eyebrow: y_bald in [535..605]
    m_brow = (yo_b >= 535.0) & (yo_b <= 605.0)
    brow_dx_in  = float(np.percentile(dxo_b[m_brow], 1))
    brow_dx_out = float(np.percentile(dxo_b[m_brow], 99))
    brow_y_top  = float(np.percentile(yo_b[m_brow], 1))
    brow_y_bot  = float(np.percentile(yo_b[m_brow], 99))
    brow_y_med  = float(np.median(yo_b[m_brow]))
    # Eyebrow centerline curve
    brow_grid = np.linspace(brow_dx_in, brow_dx_out, 40)
    brow_yc = []
    for bx in brow_grid:
        sel = m_brow & (np.abs(dxo_b - bx) < 3.0)
        brow_yc.append(float(np.median(yo_b[sel])) if np.any(sel) else brow_y_med)
    brow_yc = gaussian_filter1d(np.array(brow_yc), sigma=1.2)
    print(f"[Brow Orange] dx=[{brow_dx_in:.2f}..{brow_dx_out:.2f}], y=[{brow_y_top:.2f}..{brow_y_bot:.2f}] (med={brow_y_med:.2f})")

    # Iris & Lash: inspect orange pixels inside eye opening (y_bald in [665..748]) for iris bounds
    m_iris_zone = (yo_b >= 668.0) & (yo_b <= 748.0) & (dxo_b >= 100.0) & (dxo_b <= 200.0)
    iris_dx_in  = float(np.percentile(dxo_b[m_iris_zone], 1.5))
    iris_dx_out = float(np.percentile(dxo_b[m_iris_zone], 98.5))
    iris_cx_dx  = 0.5 * (iris_dx_in + iris_dx_out)
    iris_y_top  = float(np.percentile(yo_b[m_iris_zone], 1.5))
    iris_y_bot  = float(np.percentile(yo_b[m_iris_zone], 98.5))
    iris_cy     = 0.5 * (iris_y_top + iris_y_bot)
    print(f"[Iris Orange] cx_dx={iris_cx_dx:.2f} (dx=[{iris_dx_in:.2f}..{iris_dx_out:.2f}]), cy={iris_cy:.2f} (y=[{iris_y_top:.2f}..{iris_y_bot:.2f}])")

    # Nose dot: orange near midline (dx < 20, y in [780..815])
    m_nose = (yo_b >= 780.0) & (yo_b <= 815.0) & (dxo_b < 20.0)
    y_nose_b = float(np.median(yo_b[m_nose])) if np.any(m_nose) else 799.5
    print(f"[Nose] y_nose={y_nose_b:.2f}")

    # 9) Extract BLUE double-eyelid crease curve
    yb_all, xb_all = np.where(m_blue)
    dxb_b = np.abs(xb_all.astype(np.float64) - xc_r) * sc_l2b
    yb_b  = np.array([r2b(xc_r, y)[1] for y in yb_all])
    crease_dx_in  = float(np.percentile(dxb_b, 1))
    crease_dx_out = float(np.percentile(dxb_b, 99))
    crease_grid = np.linspace(crease_dx_in, crease_dx_out, 40)
    crease_yc = []
    for cx_v in crease_grid:
        sel = np.abs(dxb_b - cx_v) < 3.0
        crease_yc.append(float(np.median(yb_b[sel])) if np.any(sel) else float(np.median(yb_b)))
    crease_yc = gaussian_filter1d(np.array(crease_yc), sigma=1.2)
    print(f"[Crease Blue] dx=[{crease_dx_in:.2f}..{crease_dx_out:.2f}], y=[{crease_yc.min():.2f}..{crease_yc.max():.2f}]")

    # 10) Extract PINK smiling mouth curve
    yp_all, xp_all = np.where(m_pink)
    xp_b = np.array([r2b(x, 0.0)[0] for x in xp_all])
    yp_b = np.array([r2b(0.0, y)[1] for y in yp_all])
    w_mouth_b = float(np.percentile(xp_b, 99) - np.percentile(xp_b, 1))
    y_mouth_b = float(np.median(yp_b))
    mouth_dx_max = 0.5 * w_mouth_b
    mouth_dx_grid = np.linspace(-mouth_dx_max, mouth_dx_max, 41)
    mouth_yc = []
    for mx_v in mouth_dx_grid:
        sel = np.abs((xp_b - xc_b) - mx_v) < 3.0
        mouth_yc.append(float(np.median(yp_b[sel])) if np.any(sel) else y_mouth_b)
    # Enforce exact symmetry
    mouth_yc = np.array(mouth_yc)
    mouth_yc = 0.5 * (mouth_yc + mouth_yc[::-1])
    mouth_yc = gaussian_filter1d(mouth_yc, sigma=1.0)
    print(f"[Mouth Pink] y_mouth={y_mouth_b:.2f}, w_mouth={w_mouth_b:.2f}, y_range=[{mouth_yc.min():.2f}..{mouth_yc.max():.2f}]")

    # 11) Warp the exact right-panel colored wireframe into 1100x1100 RGBA overlay aligned to CROP_BOX [788,80,1888,1180]!
    # Mapping: bald (xb, yb) -> crop (xc_crop = xb - 788, yc_crop = yb - 80)
    # right (xr, yr) -> crop:
    #   xc_crop = (x0_l2b - 788.0) + (xr - dx_l2r) * sc_l2b
    #   yc_crop = (y0_l2b -  80.0) + (yr - dy_l2r) * sc_l2b
    M_r2crop = np.array([
        [sc_l2b, 0.0, (x0_l2b - CROP_BOX[0]) - dx_l2r * sc_l2b],
        [0.0, sc_l2b, (y0_l2b - CROP_BOX[1]) - dy_l2r * sc_l2b],
    ], dtype=np.float64)

    # Create clean RGBA wireframe from right panel (mask out dark bg & top legend y < 120)
    fg_alpha = np.clip((dist_bg - 26.0) / 48.0, 0.0, 1.0)
    fg_alpha[:120, :] = 0.0
    # Boost visibility of thin strokes cleanly
    fg_alpha = np.clip(fg_alpha * 1.25, 0.0, 1.0)
    rgba_r = np.zeros((H_r, W_r, 4), dtype=np.uint8)
    rgba_r[:, :, 0:3] = right[:, :, ::-1]  # RGB
    rgba_r[:, :, 3] = (fg_alpha * 255.0).astype(np.uint8)

    ovl_1100 = cv2.warpAffine(rgba_r, M_r2crop, (1100, 1100), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    # Save RGBA PNG
    from PIL import Image
    Image.fromarray(ovl_1100, mode="RGBA").save(OUT_OVL)

    # Also warp binary masks into 1100x1100 for render-in-the-loop pixel residual verification
    def warp_mask(m_bool):
        return cv2.warpAffine(m_bool.astype(np.uint8) * 255, M_r2crop, (1100, 1100), flags=cv2.INTER_LINEAR) > 80

    np.savez_compressed(
        OUT_MASKS,
        green=warp_mask(m_green),
        cyan=warp_mask(m_cyan),
        blue=warp_mask(m_blue),
        orange=warp_mask(m_orange),
        pink=warp_mask(m_pink),
        M_r2crop=M_r2crop,
    )

    # Save complete truth curves JSON
    out = {
        "source_wireframe": P_CONTOUR,
        "source_bald_ref": P_BALD,
        "bald_size": [W_b, H_b],
        "crop_box": CROP_BOX,
        "registration": {
            "left_to_right_corr": round(float(mx_gr), 5),
            "left_to_right_shift": [dx_l2r, dy_l2r],
            "left_to_bald_corr": round(float(corr_lb), 5),
            "scale_l2b": round(float(sc_l2b), 6),
            "x0_l2b": round(float(x0_l2b), 3),
            "y0_l2b": round(float(y0_l2b), 3),
        },
        "xc": round(float(xc_b), 3),
        "y_crown": round(float(y_crown_b), 3),
        "y_chin": round(float(y_chin_b), 3),
        "head_h_px": round(float(head_h_b), 3),
        "head_silhouette": {
            "y": [round(float(v), 3) for v in y_dense_head],
            "dx": [round(float(v), 3) for v in dx_dense_head],
        },
        "ear_contour": {
            "y": [round(float(v), 3) for v in ear_y_b],
            "dx_out": [round(float(v), 3) for v in ear_out_dx_b],
            "dx_in": [round(float(v), 3) for v in ear_in_dx_b],
            "y_top": round(float(ear_y_b.min()), 3),
            "y_bot": round(float(ear_y_b.max()), 3),
            "dx_out_max": round(float(ear_out_dx_b.max()), 3),
        },
        "eye_sclera": {
            "dx": [round(float(v), 3) for v in eye_dx_u],
            "y_up": [round(float(v), 3) for v in eye_yup_u],
            "y_lo": [round(float(v), 3) for v in eye_ylo_u],
            "dx_in": round(float(eye_dx_u[0]), 3),
            "dx_out": round(float(eye_dx_u[-1]), 3),
            "y_in": round(float(eye_yup_u[0]), 3),
            "y_out": round(float(eye_yup_u[-1]), 3),
            "y_top": round(float(eye_yup_u.min()), 3),
            "y_bot": round(float(eye_ylo_u.max()), 3),
        },
        "iris": {
            "cx_dx": round(float(iris_cx_dx), 3),
            "cy": round(float(iris_cy), 3),
            "dx_in": round(float(iris_dx_in), 3),
            "dx_out": round(float(iris_dx_out), 3),
            "y_top": round(float(iris_y_top), 3),
            "y_bot": round(float(iris_y_bot), 3),
        },
        "eyebrow": {
            "dx": [round(float(v), 3) for v in brow_grid],
            "y": [round(float(v), 3) for v in brow_yc],
            "dx_in": round(float(brow_dx_in), 3),
            "dx_out": round(float(brow_dx_out), 3),
            "y_top": round(float(brow_y_top), 3),
            "y_bot": round(float(brow_y_bot), 3),
            "y_med": round(float(brow_y_med), 3),
        },
        "crease": {
            "dx": [round(float(v), 3) for v in crease_grid],
            "y": [round(float(v), 3) for v in crease_yc],
        },
        "nose": {
            "y": round(float(y_nose_b), 3),
        },
        "mouth": {
            "dx": [round(float(v), 3) for v in mouth_dx_grid],
            "y": [round(float(v), 3) for v in mouth_yc],
            "y_med": round(float(y_mouth_b), 3),
            "width": round(float(w_mouth_b), 3),
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved: {OUT_JSON}, {OUT_OVL}, {OUT_MASKS}")


if __name__ == "__main__":
    main()
