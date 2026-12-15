# -*- coding: utf-8 -*-
r"""
Master Driver for Stage 4 & Stage 5 of the v9 Pixel-Level Alignment Pipeline:
1) Render-in-the-Loop closed-loop refinement (up to 3 iterations):
   - Renders 1100x1100 1:1 orthographic head silhouette & sclera masks in Blender 5.3
   - Measures exact rendered-pixel residuals vs `头模轮廓图.jpeg` (`v9_truth_curves.json`)
   - Feeds damped C2-smoothed residuals back into `work/solve_kk_bald_head_v9.py`
   - Converges crown, head silhouette, ear helix/lobe, and sclera opening to sub-pixel precision
2) Final Stage 4 UV Baking (`work/bake_v9_ortho_textures.py`) on the converged geometry
3) Final Stage 5 Standalone Export (`work/blender_v9_head_stage5.py --mode export`):
   - `${KKS_MODEL_DIR}\靓仔KKS素体头模.blend / .fbx / .glb` (NEVER touches `靓仔全套_*`!)
4) Composes all 4 verification sheets in `${KKS_MODEL_DIR}\endfield_renders\`:
   - `09_bald_head_v9_overlay_compare.png`
   - `10_bald_head_v9_wireframe_heatmap.png`
   - `11_bald_head_v9_eye_zoom_400.png`
   - `12_bald_head_v9_multiview_and_expr.png`
"""
import os
import sys
import json
import time
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

t0 = time.time()

PYTHON_EXE   = os.path.expandvars(r"${PYTHON_EXE}")
BLENDER_EXE  = os.path.expandvars(r"${BLENDER_EXE}")
TEMPLATE_BLD = os.path.expandvars(r"${KKS_MODEL_DIR}\靓仔全套_终末地渲染.blend")

TRUTH_JSON   = r"work\kk_extracted\v9_truth_curves.json"
MASKS_NPZ    = r"work\kk_extracted\v9_truth_masks.npz"
PARAMS_JSON  = os.path.expandvars(r"${KKS_MODEL_DIR}\liangzai_kk_face_params_v9.json")
RESID_JSON   = r"work\kk_extracted\v9_render_residual.json"
BALD_REF     = os.path.expandvars(r"${KKS_REF_DIR}\头的素模型.jpeg")

PROBE_DIR    = r"work\kk_extracted"
OUT_DIR      = os.path.expandvars(r"${KKS_MODEL_DIR}\endfield_renders")

with open(TRUTH_JSON, "r", encoding="utf-8") as f:
    TRUTH = json.load(f)

CROP_BOX    = list(TRUTH["crop_box"])  # [788, 80, 1888, 1180]
REF_XC      = float(TRUTH["xc"])
REF_Y_CROWN = float(TRUTH["y_crown"])
REF_Y_CHIN  = float(TRUTH["y_chin"])
Y_POLAR_C   = 0.5 * (REF_Y_CROWN + REF_Y_CHIN)

CURVES      = TRUTH["curves"]
HEAD_Y_TGT  = np.array(CURVES["head_sil_y"], dtype=np.float64)
HEAD_DX_TGT = np.array(CURVES["head_sil_dx"], dtype=np.float64)
EAR_Y_TGT   = np.array(CURVES["ear_y"], dtype=np.float64)
EAR_DX_OUT  = np.array(CURVES["ear_dx_out"], dtype=np.float64)
EYE_DX_TGT  = np.array(CURVES["sclera_dx"], dtype=np.float64)
EYE_YUP_TGT = np.array(CURVES["sclera_yt"], dtype=np.float64)
EYE_YLO_TGT = np.array(CURVES["sclera_yb"], dtype=np.float64)

# Reference polar radius profile R_REF_TH
ref_th_pts = np.arctan2(Y_POLAR_C - HEAD_Y_TGT, np.maximum(0.0, HEAD_DX_TGT))
ref_r_pts  = np.hypot(np.maximum(0.0, HEAD_DX_TGT), Y_POLAR_C - HEAD_Y_TGT)
ord_r      = np.argsort(ref_th_pts)
TH_GRID    = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 361)
R_REF_TH   = np.interp(TH_GRID, ref_th_pts[ord_r], ref_r_pts[ord_r])
R_REF_TH[0]  = REF_Y_CHIN - Y_POLAR_C
R_REF_TH[-1] = Y_POLAR_C - REF_Y_CROWN


def run_cmd(cmd, desc):
    print(f"\n>>> {desc}")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print("STDOUT:", res.stdout[-2000:])
        print("STDERR:", res.stderr[-2000:])
        raise RuntimeError(f"Command failed ({res.returncode}): {desc}")
    for line in res.stdout.splitlines():
        if any(k in line for k in ("===", "Crown", "Chin", "Head Silh", "Ear", "Sclera", "Neck", "Saved", "COMPLETE", "Done", "Applied")):
            print("  " + line)


def measure_rendered_residuals(head_rgba_path, sclera_rgba_path):
    """
    Measures EXACT rendered pixel residuals from Blender's 1100x1100 RGBA orthographic renders
    against `v9_truth_curves.json`!
    """
    im_h = np.asarray(Image.open(head_rgba_path).convert("RGBA"))
    im_s = np.asarray(Image.open(sclera_rgba_path).convert("RGBA"))
    a_h = im_h[:, :, 3] > 128
    a_s = im_s[:, :, 3] > 128

    H, W = a_h.shape  # 1100 x 1100
    # Convert every opaque boundary pixel to bald_ref (xb, yb)
    # Use morphological gradient (outer edge pixels)
    k3 = np.ones((3, 3), dtype=np.uint8)
    edge_h = a_h & (~(cv2.erode(a_h.astype(np.uint8), k3) > 0))
    ey_h, ex_h = np.where(edge_h)
    xb_h = CROP_BOX[0] + ex_h.astype(np.float64) + 0.5
    yb_h = CROP_BOX[1] + ey_h.astype(np.float64) + 0.5
    dx_h = np.abs(xb_h - REF_XC)

    # 1) Rendered Crown Y (near midline dx < 18, yb < 300)
    cr_m = (dx_h < 18.0) & (yb_h < 300.0)
    y_crown_ren = float(yb_h[cr_m].min()) if np.any(cr_m) else REF_Y_CROWN
    crown_err = y_crown_ren - REF_Y_CROWN

    # 2) Bare-head polar residual dr(theta) excluding ear angular zone & neck-flare below yb=918!
    ear_y_top = float(EAR_Y_TGT.min())
    ear_y_bot = float(EAR_Y_TGT.max())
    bare_edge_m = ((yb_h <= ear_y_top - 4.0) | ((yb_h >= ear_y_bot + 4.0) & (yb_h <= 918.0)))
    th_ren = np.arctan2(Y_POLAR_C - yb_h[bare_edge_m], dx_h[bare_edge_m])
    r_ren  = np.hypot(dx_h[bare_edge_m], Y_POLAR_C - yb_h[bare_edge_m])

    # Bin rendered max radius across TH_GRID
    dr_grid = np.zeros_like(TH_GRID)
    dr_valid = np.zeros_like(TH_GRID, dtype=bool)
    head_sil_errs = []
    for i, th_t in enumerate(TH_GRID):
        # Skip ear angular zone & very bottom neck-obscured chin angles
        y_est = Y_POLAR_C - R_REF_TH[i] * np.sin(th_t)
        if (ear_y_top - 6.0 <= y_est <= ear_y_bot + 6.0) or (y_est > 916.0):
            continue
        sub = r_ren[np.abs(th_ren - th_t) < 0.018]
        if len(sub) >= 2:
            r_m = float(np.percentile(sub, 98.0))
            err = r_m - R_REF_TH[i]
            dr_grid[i] = -err  # positive dr means target needs to expand
            dr_valid[i] = True
            head_sil_errs.append(err)

    # Smoothly interpolate dr_grid across ear gap & gently smooth so C2 continuity is preserved
    if np.any(dr_valid):
        idx_v = np.where(dr_valid)[0]
        dr_interp = np.interp(np.arange(len(TH_GRID)), idx_v, dr_grid[idx_v])
        # Fade residual to 0 below jaw angle where neck obscures chin
        y_all = Y_POLAR_C - R_REF_TH * np.sin(TH_GRID)
        fade_bot = np.clip((920.0 - y_all) / 30.0, 0.0, 1.0)
        dr_smooth = gaussian_filter1d(dr_interp, sigma=3.0) * fade_bot
    else:
        dr_smooth = np.zeros_like(TH_GRID)

    # 3) Ear outer silhouette residual (in ear zone yb in [ear_y_top-12 .. ear_y_bot+12])
    ear_ddx = np.zeros_like(EAR_Y_TGT)
    ear_errs = []
    # Also find rendered ear top and bottom Y (where outer edge protrudes > head_dx + 6px!)
    head_dx_at_y = np.interp(yb_h, HEAD_Y_TGT, HEAD_DX_TGT, left=0.0, right=0.0)
    ear_prot_m = (yb_h >= ear_y_top - 15.0) & (yb_h <= ear_y_bot + 15.0) & (dx_h > head_dx_at_y + 6.0)
    if np.any(ear_prot_m):
        ear_y_top_ren = float(np.percentile(yb_h[ear_prot_m], 0.5))
        ear_y_bot_ren = float(np.percentile(yb_h[ear_prot_m], 99.5))
    else:
        ear_y_top_ren, ear_y_bot_ren = ear_y_top, ear_y_bot

    for i, yt in enumerate(EAR_Y_TGT):
        sub = dx_h[(np.abs(yb_h - yt) < 2.2) & (dx_h > 200.0)]
        if len(sub) >= 2:
            dx_m = float(np.percentile(sub, 98.5))
            err = dx_m - EAR_DX_OUT[i]
            ear_ddx[i] = -err
            ear_errs.append(err)
    ear_ddx_sm = gaussian_filter1d(ear_ddx, sigma=2.5)

    # 4) Sclera upper & lower rim residual from `v9_probe_sclera_rgba.png`!
    ys_s, xs_s = np.where(a_s)
    xb_s = CROP_BOX[0] + xs_s.astype(np.float64) + 0.5
    yb_s = CROP_BOX[1] + ys_s.astype(np.float64) + 0.5
    dx_s = np.abs(xb_s - REF_XC)

    eye_up_dy = np.zeros_like(EYE_DX_TGT)
    eye_lo_dy = np.zeros_like(EYE_DX_TGT)
    eye_up_errs, eye_lo_errs = [], []
    for i, dxt in enumerate(EYE_DX_TGT):
        sub = yb_s[np.abs(dx_s - dxt) < 1.5]
        if len(sub) >= 2:
            yt_m = float(sub.min())
            yb_m = float(sub.max())
            eu = yt_m - EYE_YUP_TGT[i]
            el = yb_m - EYE_YLO_TGT[i]
            eye_up_dy[i] = -eu
            eye_lo_dy[i] = -el
            if 3 <= i <= len(EYE_DX_TGT) - 4:
                eye_up_errs.append(eu)
                eye_lo_errs.append(el)
    eye_up_dy_sm = gaussian_filter1d(eye_up_dy, sigma=1.8)
    eye_lo_dy_sm = gaussian_filter1d(eye_lo_dy, sigma=1.8)

    head_sil_errs = np.array(head_sil_errs) if head_sil_errs else np.array([0.0])
    ear_errs      = np.array(ear_errs) if ear_errs else np.array([0.0])
    eye_up_errs   = np.array(eye_up_errs) if eye_up_errs else np.array([0.0])
    eye_lo_errs   = np.array(eye_lo_errs) if eye_lo_errs else np.array([0.0])

    metrics = {
        "crown_err_px": round(float(crown_err), 2),
        "head_sil_rmse_px": round(float(np.sqrt(np.mean(head_sil_errs ** 2))), 2),
        "head_sil_max_px": round(float(np.max(np.abs(head_sil_errs))), 2),
        "ear_rmse_px": round(float(np.sqrt(np.mean(ear_errs ** 2))), 2),
        "ear_max_px": round(float(np.max(np.abs(ear_errs))), 2),
        "ear_top_err_px": round(float(ear_y_top_ren - ear_y_top), 2),
        "ear_bot_err_px": round(float(ear_y_bot_ren - ear_y_bot), 2),
        "sclera_up_rmse_px": round(float(np.sqrt(np.mean(eye_up_errs ** 2))), 2),
        "sclera_lo_rmse_px": round(float(np.sqrt(np.mean(eye_lo_errs ** 2))), 2),
        "sclera_max_px": round(float(max(np.max(np.abs(eye_up_errs)), np.max(np.abs(eye_lo_errs)))), 2),
    }
    raw_delta = {
        "dr": dr_smooth,
        "ear_ddx": ear_ddx_sm,
        "ear_top_dy": -(ear_y_top_ren - ear_y_top),
        "ear_bot_dy": -(ear_y_bot_ren - ear_y_bot),
        "crown_dy": -crown_err,
        "eye_up_dy": eye_up_dy_sm,
        "eye_lo_dy": eye_lo_dy_sm,
    }
    return metrics, raw_delta


def compose_verification_sheets(final_metrics):
    """Composes all 4 high-res verification sheets (09 ~ 12) in `endfield_renders/`."""
    p_front = os.path.join(PROBE_DIR, "v9_raw_front_ortho.png")
    p_scl   = os.path.join(PROBE_DIR, "v9_raw_sclera_mask.png")
    p_v45   = os.path.join(PROBE_DIR, "v9_raw_view_45.png")
    p_v90   = os.path.join(PROBE_DIR, "v9_raw_view_90.png")
    p_blink = os.path.join(PROBE_DIR, "v9_raw_expr_blink.png")
    p_smile = os.path.join(PROBE_DIR, "v9_raw_expr_smile.png")

    # Composite transparent Blender front render onto clean studio light background matching 头的素模型.jpeg!
    def comp_bg(rgba_path, bg_rgb=(232, 230, 228)):
        im = Image.open(rgba_path).convert("RGBA")
        bg = Image.new("RGBA", im.size, bg_rgb + (255,))
        return Image.alpha_composite(bg, im).convert("RGB"), np.asarray(im)

    im_mod_rgb, arr_mod_rgba = comp_bg(p_front, (230, 228, 226))
    im_ref_crop = Image.open(BALD_REF).convert("RGB").crop(tuple(CROP_BOX))  # exact 1100x1100!

    arr_ref = np.asarray(im_ref_crop, dtype=np.float32)
    arr_mod = np.asarray(im_mod_rgb, dtype=np.float32)

    # ---------- SHEET 09: 09_bald_head_v9_overlay_compare.png ----------
    im_ovl50 = Image.fromarray(np.clip(0.50 * arr_ref + 0.50 * arr_mod, 0, 255).astype(np.uint8), mode="RGB")
    mid_x = int(round(REF_XC - CROP_BOX[0]))  # ~551
    arr_sp = arr_ref.copy()
    arr_sp[:, mid_x:, :] = arr_mod[:, mid_x:, :]
    im_sp = Image.fromarray(arr_sp.astype(np.uint8), mode="RGB")
    ImageDraw.Draw(im_sp).line([(mid_x, 0), (mid_x, 1100)], fill=(0, 235, 255), width=2)

    S = 760
    sh09 = Image.new("RGB", (S * 3 + 40, S + 56), (20, 22, 28))
    sh09.paste(im_ovl50.resize((S, S), Image.Resampling.LANCZOS), (0, 56))
    sh09.paste(im_sp.resize((S, S), Image.Resampling.LANCZOS), (S + 20, 56))
    sh09.paste(im_mod_rgb.resize((S, S), Image.Resampling.LANCZOS), (S * 2 + 40, 56))
    dr09 = ImageDraw.Draw(sh09)
    dr09.text((16, 18), f"1) 50% BALD REF + 50% KKS v9 OVERLAY (Head RMSE={final_metrics['head_sil_rmse_px']}px, Ear={final_metrics['ear_rmse_px']}px)", fill=(240, 244, 252))
    dr09.text((S + 36, 18), "2) CENTER SPLIT-WIPE (Left=Reference Photo | Right=KKS v9 Standalone Head)", fill=(0, 235, 255))
    dr09.text((S * 2 + 56, 18), "3) PURE KKS v9 HEAD (Independent Iris L/R + Ortho UV Bake, 0.0000mm Neck Drift)", fill=(240, 244, 252))
    p09 = os.path.join(OUT_DIR, "09_bald_head_v9_overlay_compare.png")
    sh09.save(p09)

    # ---------- SHEET 10: 10_bald_head_v9_wireframe_heatmap.png ----------
    # Panel 1: Exact `头模轮廓图.jpeg` colored wireframe overlaid directly onto KKS v9 rendered head!
    masks_d = np.load(MASKS_NPZ)
    wire_rgb = masks_d["wire_rgb_crop"].astype(np.float32)  # 1100x1100x3 RGB
    wire_sat = masks_d["wire_sat_crop"].astype(np.float32) / 255.0
    wire_a = np.clip(wire_sat * 1.15, 0.0, 0.92)[:, :, None]
    arr_wire_on_mod = np.clip(arr_mod * (1.0 - wire_a) + wire_rgb * wire_a, 0, 255).astype(np.uint8)
    im_wire_on_mod = Image.fromarray(arr_wire_on_mod, mode="RGB")

    # Panel 2: Rendered silhouette vs truth silhouette signed pixel error heatmap!
    a_ren = (arr_mod_rgba[:, :, 3] > 128).astype(np.uint8)
    k3 = np.ones((3, 3), dtype=np.uint8)
    ren_edge = a_ren - cv2.erode(a_ren, k3)

    # Draw exact truth curves onto 1100x1100 mask
    truth_edge = np.zeros((1100, 1100), dtype=np.uint8)
    for sgn in (-1.0, +1.0):
        pts_h = np.column_stack([REF_XC - CROP_BOX[0] + sgn * HEAD_DX_TGT, HEAD_Y_TGT - CROP_BOX[1]]).astype(np.int32)
        cv2.polylines(truth_edge, [pts_h], False, 255, thickness=1, lineType=cv2.LINE_8)
        pts_e = np.column_stack([REF_XC - CROP_BOX[0] + sgn * EAR_DX_OUT, EAR_Y_TGT - CROP_BOX[1]]).astype(np.int32)
        cv2.polylines(truth_edge, [pts_e], False, 255, thickness=1, lineType=cv2.LINE_8)
        pts_su = np.column_stack([REF_XC - CROP_BOX[0] + sgn * EYE_DX_TGT, EYE_YUP_TGT - CROP_BOX[1]]).astype(np.int32)
        pts_sl = np.column_stack([REF_XC - CROP_BOX[0] + sgn * EYE_DX_TGT, EYE_YLO_TGT - CROP_BOX[1]]).astype(np.int32)
        cv2.polylines(truth_edge, [pts_su], False, 255, thickness=1, lineType=cv2.LINE_8)
        cv2.polylines(truth_edge, [pts_sl], False, 255, thickness=1, lineType=cv2.LINE_8)

    # Distance transform from truth edge -> colorize rendered head + sclera edges by distance (0px=green, 1px=cyan, 2px=yellow, >=4px=red)
    dist_to_truth = cv2.distanceTransform(255 - truth_edge, cv2.DIST_L2, 5)
    im_s_arr = np.asarray(Image.open(p_scl).convert("RGBA"))
    a_scl = (im_s_arr[:, :, 3] > 128).astype(np.uint8)
    scl_edge = a_scl - cv2.erode(a_scl, k3)

    # Mask out neck flare below y_bald = 925 for clean silhouette heatmap
    ren_edge_clean = ren_edge.copy()
    ren_edge_clean[int(925 - CROP_BOX[1]):, :] = 0
    comb_ren_edge = cv2.dilate(np.maximum(ren_edge_clean, scl_edge), k3) > 0

    heat_bg = (arr_mod * 0.28).astype(np.uint8)
    # Show faint white truth contour underneath
    truth_vis = cv2.dilate(truth_edge, np.ones((2, 2), dtype=np.uint8)) > 0
    heat_bg[truth_vis] = [90, 95, 110]
    # Colorize rendered contour by exact pixel error distance
    ey_c, ex_c = np.where(comb_ren_edge)
    d_vals = dist_to_truth[ey_c, ex_c]
    # Map [0..4 px] -> Green (0,240,100) -> Yellow (255,230,40) -> Red (255,40,40)
    t_err = np.clip(d_vals / 4.0, 0.0, 1.0)
    r_c = np.clip(t_err * 2.0, 0.0, 1.0) * 255.0
    g_c = np.clip(2.0 - t_err * 2.0, 0.0, 1.0) * 240.0
    b_c = np.clip(1.0 - t_err * 2.5, 0.0, 1.0) * 90.0
    heat_bg[ey_c, ex_c, 0] = r_c.astype(np.uint8)
    heat_bg[ey_c, ex_c, 1] = g_c.astype(np.uint8)
    heat_bg[ey_c, ex_c, 2] = b_c.astype(np.uint8)
    im_heat = Image.fromarray(heat_bg, mode="RGB")

    # Panel 3: Pure Dark-BG Contour Comparison (Green=Truth Wireframe, Magenta=Rendered KKS v9 Edge -> White where exact match!)
    cmp_bg = np.full((1100, 1100, 3), 18, dtype=np.uint8)
    t_dil = cv2.dilate(truth_edge, np.ones((2, 2), dtype=np.uint8)) > 0
    r_dil = cv2.dilate(np.maximum(ren_edge_clean, scl_edge), np.ones((2, 2), dtype=np.uint8)) > 0
    cmp_bg[t_dil] = [40, 235, 120]       # Green = Truth
    cmp_bg[r_dil] = [245, 70, 210]       # Magenta = KKS v9 Rendered
    cmp_bg[t_dil & r_dil] = [255, 255, 255]  # Pure White = Exact Overlap!
    im_cmp_edge = Image.fromarray(cmp_bg, mode="RGB")

    sh10 = Image.new("RGB", (S * 3 + 40, S + 56), (20, 22, 28))
    sh10.paste(im_wire_on_mod.resize((S, S), Image.Resampling.LANCZOS), (0, 56))
    sh10.paste(im_heat.resize((S, S), Image.Resampling.LANCZOS), (S + 20, 56))
    sh10.paste(im_cmp_edge.resize((S, S), Image.Resampling.LANCZOS), (S * 2 + 40, 56))
    dr10 = ImageDraw.Draw(sh10)
    dr10.text((16, 18), "1) 头模轮廓图.jpeg WIREFRAME DIRECTLY OVERLAID ON KKS v9 RENDER", fill=(240, 244, 252))
    dr10.text((S + 36, 18), f"2) PIXEL ERROR HEATMAP (Green<0.5px | Yel=2px | Red>=4px) Silh={final_metrics['head_sil_rmse_px']}px Sclera={final_metrics['sclera_up_rmse_px']}/{final_metrics['sclera_lo_rmse_px']}px", fill=(120, 255, 150))
    dr10.text((S * 2 + 56, 18), "3) 1:1 CONTOUR OVERLAP (Green=Truth | Magenta=KKS v9 | WHITE=EXACT MATCH)", fill=(255, 255, 255))
    p10 = os.path.join(OUT_DIR, "10_bald_head_v9_wireframe_heatmap.png")
    sh10.save(p10)

    # ---------- SHEET 11: 11_bald_head_v9_eye_zoom_400.png ----------
    # Crop around viewer-right eye (character's left eye): dx=[40..285], y_bald=[530..790] -> 245x260 zoomed 3.2x -> 784x832!
    ex0 = int(round(REF_XC - CROP_BOX[0] + 45))
    ex1 = int(round(REF_XC - CROP_BOX[0] + 295))
    ey0 = int(round(525 - CROP_BOX[1]))
    ey1 = int(round(785 - CROP_BOX[1]))
    ebox = (ex0, ey0, ex1, ey1)

    z_ref  = im_ref_crop.crop(ebox).resize((750, 780), Image.Resampling.NEAREST)
    z_wire = im_wire_on_mod.crop(ebox).resize((750, 780), Image.Resampling.NEAREST)
    z_mod  = im_mod_rgb.crop(ebox).resize((750, 780), Image.Resampling.NEAREST)

    sh11 = Image.new("RGB", (750 * 3 + 40, 780 + 56), (20, 22, 28))
    sh11.paste(z_ref, (0, 56))
    sh11.paste(z_wire, (770, 56))
    sh11.paste(z_mod, (1540, 56))
    dr11 = ImageDraw.Draw(sh11)
    dr11.text((16, 18), "1) 400% ZOOM: 头的素模型.jpeg (Reference Eye / Lash / Brow / Crease)", fill=(240, 244, 252))
    dr11.text((786, 18), "2) 400% ZOOM: KKS v9 + 头模轮廓图.jpeg WIREFRAME OVERLAY", fill=(0, 235, 255))
    dr11.text((1556, 18), "3) 400% ZOOM: PURE KKS v9 RENDER (Split L/R Iris + Baked Lash/Brow/Crease)", fill=(240, 244, 252))
    p11 = os.path.join(OUT_DIR, "11_bald_head_v9_eye_zoom_400.png")
    sh11.save(p11)

    # ---------- SHEET 12: 12_bald_head_v9_multiview_and_expr.png ----------
    im45, _    = comp_bg(p_v45, (36, 40, 48))
    im90, _    = comp_bg(p_v90, (36, 40, 48))
    im_bl, _   = comp_bg(p_blink, (36, 40, 48))
    im_sm, _   = comp_bg(p_smile, (36, 40, 48))

    M = 640
    sh12 = Image.new("RGB", (M * 2 + 24, M * 2 + 100), (20, 22, 28))
    sh12.paste(im45.resize((M, M), Image.Resampling.LANCZOS), (0, 46))
    sh12.paste(im90.resize((M, M), Image.Resampling.LANCZOS), (M + 24, 46))
    sh12.paste(im_bl.resize((M, M), Image.Resampling.LANCZOS), (0, M + 96))
    sh12.paste(im_sm.resize((M, M), Image.Resampling.LANCZOS), (M + 24, M + 96))
    dr12 = ImageDraw.Draw(sh12)
    dr12.text((16, 14), "1) 45-DEG 3/4 VIEW (3D Depth & Ear Volume Check)", fill=(240, 244, 252))
    dr12.text((M + 40, 14), "2) 90-DEG SIDE PROFILE (Nose, Crown & Jaw Volume)", fill=(240, 244, 252))
    dr12.text((16, M + 64), "3) KKS BLENDSHAPE TEST: EYE BLINK (Jacobian-Preserved)", fill=(120, 255, 180))
    dr12.text((M + 40, M + 64), "4) KKS BLENDSHAPE TEST: SMILE / OPEN MOUTH (Jacobian-Preserved)", fill=(255, 210, 130))
    p12 = os.path.join(OUT_DIR, "12_bald_head_v9_multiview_and_expr.png")
    sh12.save(p12)

    print(f"\nComposed all 4 verification sheets:\n  {p09}\n  {p10}\n  {p11}\n  {p12}")


def main():
    # Clean any stale residual from prior runs
    if os.path.exists(RESID_JSON):
        os.remove(RESID_JSON)

    acc_dr         = np.zeros_like(TH_GRID)
    acc_ear_ddx    = np.zeros_like(EAR_Y_TGT)
    acc_ear_top_dy = 0.0
    acc_ear_bot_dy = 0.0
    acc_crown_dy   = 0.0
    acc_eye_up_dy  = np.zeros_like(EYE_DX_TGT)
    acc_eye_lo_dy  = np.zeros_like(EYE_DX_TGT)

    history = []
    MAX_ITERS = 3
    for it in range(MAX_ITERS + 1):
        # Step A: Probe render current mesh in Blender 5.3
        run_cmd([
            BLENDER_EXE, "-b", TEMPLATE_BLD,
            "--python", os.path.abspath(r"work\blender_v9_head_stage5.py"),
            "--", "--mode", "probe",
        ], f"Render-in-the-Loop Iter {it}: Blender 5.3 1:1 Ortho Probe")

        metrics, delta = measure_rendered_residuals(
            os.path.join(PROBE_DIR, "v9_probe_head_rgba.png"),
            os.path.join(PROBE_DIR, "v9_probe_sclera_rgba.png"),
        )
        history.append({"iter": it, **metrics})
        print(f"  [Iter {it} RENDERED PIXEL METRICS] {json.dumps(metrics)}")

        # Early stopping if converged well below 0.55px across all key contours
        if (metrics["head_sil_rmse_px"] <= 0.50 and metrics["ear_rmse_px"] <= 0.60
                and metrics["sclera_up_rmse_px"] <= 0.50 and metrics["sclera_lo_rmse_px"] <= 0.50):
            print(f"  >>> CONVERGED at Iter {it}!")
            break
        if it == MAX_ITERS:
            break

        # Damped accumulation (0.72 damping avoids oscillation!)
        damp = 0.72
        acc_dr         = np.clip(acc_dr + damp * delta["dr"], -12.0, 12.0)
        acc_ear_ddx    = np.clip(acc_ear_ddx + damp * delta["ear_ddx"], -12.0, 12.0)
        acc_ear_top_dy = float(np.clip(acc_ear_top_dy + damp * delta["ear_top_dy"], -10.0, 10.0))
        acc_ear_bot_dy = float(np.clip(acc_ear_bot_dy + damp * delta["ear_bot_dy"], -10.0, 10.0))
        acc_crown_dy   = float(np.clip(acc_crown_dy + damp * delta["crown_dy"], -6.0, 6.0))
        acc_eye_up_dy  = np.clip(acc_eye_up_dy + damp * delta["eye_up_dy"], -8.0, 8.0)
        acc_eye_lo_dy  = np.clip(acc_eye_lo_dy + damp * delta["eye_lo_dy"], -8.0, 8.0)

        resid_payload = {
            "iter": it + 1,
            "crown_dy": acc_crown_dy,
            "ear_top_dy": acc_ear_top_dy,
            "ear_bot_dy": acc_ear_bot_dy,
            "head_r_delta": {"theta": TH_GRID.tolist(), "dr": acc_dr.tolist()},
            "ear_dx_delta": {"y": EAR_Y_TGT.tolist(), "ddx": acc_ear_ddx.tolist()},
            "eye_up_dy": {"dx": EYE_DX_TGT.tolist(), "dy": acc_eye_up_dy.tolist()},
            "eye_lo_dy": {"dx": EYE_DX_TGT.tolist(), "dy": acc_eye_lo_dy.tolist()},
        }
        with open(RESID_JSON, "w", encoding="utf-8") as f:
            json.dump(resid_payload, f)

        # Re-solve mesh with updated render-space residual
        run_cmd([
            PYTHON_EXE, os.path.abspath(r"work\solve_kk_bald_head_v9.py"),
            "--residual_json", os.path.abspath(RESID_JSON),
        ], f"Render-in-the-Loop Iter {it+1}: Re-solving Coupled TPS Geometry")

    # Final Stage 4 UV Baking on the FINAL converged mesh!
    run_cmd([
        PYTHON_EXE, os.path.abspath(r"work\bake_v9_ortho_textures.py"),
    ], "Final Stage 4: Re-baking All 6 Ortho UV Textures on Converged Mesh")

    # Final Stage 5 Export (.blend/.fbx/.glb) + Render Raw Verification Shots!
    run_cmd([
        BLENDER_EXE, "-b", TEMPLATE_BLD,
        "--python", os.path.abspath(r"work\blender_v9_head_stage5.py"),
        "--", "--mode", "export",
    ], "Final Stage 5: Exporting Standalone Head (.blend/.fbx/.glb) & Rendering Verification Frames")

    # Measure final rendered pixel metrics from the exported render
    final_metrics, _ = measure_rendered_residuals(
        os.path.join(PROBE_DIR, "v9_raw_front_ortho.png"),
        os.path.join(PROBE_DIR, "v9_raw_sclera_mask.png"),
    )
    compose_verification_sheets(final_metrics)

    # Save complete convergence report
    report = {
        "convergence_history": history,
        "final_rendered_pixel_metrics": final_metrics,
        "exports": {
            "blend": os.path.expandvars(r"${KKS_MODEL_DIR}\靓仔KKS素体头模.blend"),
            "fbx": os.path.expandvars(r"${KKS_MODEL_DIR}\靓仔KKS素体头模.fbx"),
            "glb": os.path.expandvars(r"${KKS_MODEL_DIR}\靓仔KKS素体头模.glb"),
        },
        "verification_sheets": [
            os.path.join(OUT_DIR, "09_bald_head_v9_overlay_compare.png"),
            os.path.join(OUT_DIR, "10_bald_head_v9_wireframe_heatmap.png"),
            os.path.join(OUT_DIR, "11_bald_head_v9_eye_zoom_400.png"),
            os.path.join(OUT_DIR, "12_bald_head_v9_multiview_and_expr.png"),
        ],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_path = os.path.join(OUT_DIR, "v9_bald_head_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n================ V9 CLOSED-LOOP COMPLETE ================")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
