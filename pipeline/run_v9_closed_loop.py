# -*- coding: utf-8 -*-
r"""
Stage 5 Orchestrator: Render-in-the-Loop Closed-Loop Residual Refinement + Final Export.

Runs 2 closed-loop iterations:
  1) Bake Stage 4 ortho textures (`work/bake_v9_ortho_textures.py`)
  2) Render exact 1100x1100 ortho RGBA silhouette & 3D-occluded sclera mask in Blender 5.3
  3) Compare ACTUAL rendered boundary pixel-by-pixel against `v9_truth_curves.json`
     (polar head silhouette r(theta), ear outer dx(y), sclera upper/lower y(dx))
  4) Smooth & damp residual (alpha=0.72), accumulate into `work/kk_extracted/v9_render_residual.json`
  5) Re-run `work/solve_kk_bald_head_v9.py --residual_json ...`

After convergence, runs final Stage 4 texture bake + Blender `--mode final_export` to
export `靓仔KKS素体头模 (.blend / .fbx / .glb)` and render all 4 verification sheets `09~12`!
"""
import os
import sys
import json
import time
import subprocess
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

t0 = time.time()

PY_EXE      = os.path.expandvars(r"${PYTHON_EXE}")
BLENDER_EXE = os.path.expandvars(r"${BLENDER_EXE}")
TRUTH_JSON  = r"work\kk_extracted\v9_truth_curves.json"
RESID_JSON  = r"work\kk_extracted\v9_render_residual.json"
OUT_DIR     = os.path.expandvars(r"${KKS_MODEL_DIR}\endfield_renders")

with open(TRUTH_JSON, "r", encoding="utf-8") as f:
    TRUTH = json.load(f)

C = TRUTH["curves"]
REF_XC      = float(TRUTH["xc"])
REF_Y_CROWN = float(TRUTH["y_crown"])
REF_Y_CHIN  = float(TRUTH["y_chin"])
CROP_BOX    = list(TRUTH["crop_box"])  # [788, 80, 1888, 1180]
Y_POLAR_C   = 0.5 * (REF_Y_CROWN + REF_Y_CHIN)

HEAD_Y_TGT  = np.array(C["head_sil_y"], dtype=np.float64)
HEAD_DX_TGT = np.array(C["head_sil_dx"], dtype=np.float64)
EAR_Y_TGT   = np.array(C["ear_y"], dtype=np.float64)
EAR_DX_OUT  = np.array(C["ear_dx_out"], dtype=np.float64)
EYE_DX_TGT  = np.array(C["sclera_dx"], dtype=np.float64)
EYE_YUP_TGT = np.array(C["sclera_yt"], dtype=np.float64)
EYE_YLO_TGT = np.array(C["sclera_yb"], dtype=np.float64)

ref_th = np.arctan2(Y_POLAR_C - HEAD_Y_TGT, np.maximum(0.0, HEAD_DX_TGT))
ref_r  = np.hypot(np.maximum(0.0, HEAD_DX_TGT), Y_POLAR_C - HEAD_Y_TGT)
ord_r  = np.argsort(ref_th)
TH_GRID  = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 361)
R_REF_TH = np.interp(TH_GRID, ref_th[ord_r], ref_r[ord_r])
R_REF_TH[0]  = REF_Y_CHIN - Y_POLAR_C
R_REF_TH[-1] = Y_POLAR_C - REF_Y_CROWN

EAR_TH_HI = float(np.arctan2(Y_POLAR_C - (EAR_Y_TGT.min() - 10.0), EAR_DX_OUT.min()))
EAR_TH_LO = float(np.arctan2(Y_POLAR_C - (EAR_Y_TGT.max() + 10.0), EAR_DX_OUT.min()))


def run_cmd(cmd, label):
    print(f"\n>>> [{label}] {' '.join(cmd)}")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.stdout:
        for ln in res.stdout.strip().splitlines()[-18:]:
            print("  " + ln)
    if res.returncode != 0:
        print("STDERR:", res.stderr[-1500:])
        raise RuntimeError(f"Command failed ({label}): exit={res.returncode}")


def measure_render_residuals():
    p_rgba = os.path.join(OUT_DIR, "_v9_loop_head_rgba.png")
    p_scl  = os.path.join(OUT_DIR, "_v9_loop_sclera_mask.png")

    rgba = np.asarray(Image.open(p_rgba).convert("RGBA"))
    sil  = rgba[:, :, 3] > 127

    edge = cv2.Canny(sil.astype(np.uint8) * 255, 50, 150) > 0
    ey_c, ex_c = np.where(edge)
    px_b = ex_c.astype(np.float64) + CROP_BOX[0]
    py_b = ey_c.astype(np.float64) + CROP_BOX[1]
    adx_b = np.abs(px_b - REF_XC)

    # 1) Bare-head polar residual dr(theta) outside ear zone (excluding neck collar below jaw!)
    jaw_w_at_py = np.interp(py_b, HEAD_Y_TGT, HEAD_DX_TGT, left=0.0, right=0.0)
    not_neck = (py_b <= REF_Y_CHIN - 50.0) | (adx_b <= jaw_w_at_py + 22.0)
    valid_head = (py_b <= REF_Y_CHIN + 4.0) & not_neck
    th_m = np.arctan2(Y_POLAR_C - py_b[valid_head], adx_b[valid_head])
    r_m  = np.hypot(adx_b[valid_head], Y_POLAR_C - py_b[valid_head])

    r_mod_th = np.zeros_like(TH_GRID)
    valid_th = np.zeros(len(TH_GRID), dtype=bool)
    for k, th in enumerate(TH_GRID):
        if EAR_TH_LO <= th <= EAR_TH_HI:
            continue
        sub = r_m[np.abs(th_m - th) < 0.018]
        if len(sub):
            r_mod_th[k] = float(np.percentile(sub, 95))
            valid_th[k] = True

    dr_raw = np.zeros_like(TH_GRID)
    if np.any(valid_th):
        r_interp = np.interp(TH_GRID, TH_GRID[valid_th], r_mod_th[valid_th])
        dr_raw = R_REF_TH - r_interp
        in_ear_th = (TH_GRID >= EAR_TH_LO) & (TH_GRID <= EAR_TH_HI)
        dr_raw[in_ear_th] = 0.0
        dr_raw = np.clip(dr_raw, -12.0, 12.0)
        dr_sm = gaussian_filter1d(dr_raw, sigma=3.0)
        dr_sm[in_ear_th] = 0.0
    else:
        dr_sm = np.zeros_like(TH_GRID)

    head_rmse = float(np.sqrt(np.mean(dr_raw[valid_th] ** 2))) if np.any(valid_th) else 0.0
    head_max  = float(np.max(np.abs(dr_raw[valid_th]))) if np.any(valid_th) else 0.0

    # 2) Ear outer silhouette residual ddx(y)
    ear_ddx = np.zeros_like(EAR_Y_TGT)
    ear_valid = np.zeros(len(EAR_Y_TGT), dtype=bool)
    for k, yt in enumerate(EAR_Y_TGT):
        sub = adx_b[np.abs(py_b - yt) < 2.5]
        if len(sub):
            ear_ddx[k] = EAR_DX_OUT[k] - float(sub.max())
            ear_valid[k] = True
    ear_ddx = np.clip(ear_ddx, -12.0, 12.0)
    ear_ddx_sm = gaussian_filter1d(ear_ddx, sigma=2.5)
    ear_rmse = float(np.sqrt(np.mean(ear_ddx[ear_valid] ** 2))) if np.any(ear_valid) else 0.0
    ear_max  = float(np.max(np.abs(ear_ddx[ear_valid]))) if np.any(ear_valid) else 0.0

    # 3) 3D-occluded Sclera opening residual
    scl_img = np.asarray(Image.open(p_scl).convert("RGB"))
    scl_m = (scl_img[:, :, 1] > 140) & (scl_img[:, :, 2] > 140) & (scl_img[:, :, 0] < 80)
    sy_c, sx_c = np.where(scl_m)
    spx_b = sx_c.astype(np.float64) + CROP_BOX[0]
    spy_b = sy_c.astype(np.float64) + CROP_BOX[1]
    sadx_b = np.abs(spx_b - REF_XC)

    eye_up_dy = np.zeros_like(EYE_DX_TGT)
    eye_lo_dy = np.zeros_like(EYE_DX_TGT)
    eye_vld = np.zeros(len(EYE_DX_TGT), dtype=bool)
    for k, dx_t in enumerate(EYE_DX_TGT):
        if k < 3 or k >= len(EYE_DX_TGT) - 3:
            continue
        sub = spy_b[np.abs(sadx_b - dx_t) < 2.0]
        if len(sub) >= 3:
            eye_up_dy[k] = EYE_YUP_TGT[k] - float(sub.min())
            eye_lo_dy[k] = EYE_YLO_TGT[k] - float(sub.max())
            eye_vld[k] = True
    eye_up_dy = np.clip(eye_up_dy, -8.0, 8.0)
    eye_lo_dy = np.clip(eye_lo_dy, -8.0, 8.0)
    eye_up_sm = gaussian_filter1d(eye_up_dy, sigma=2.0)
    eye_lo_sm = gaussian_filter1d(eye_lo_dy, sigma=2.0)
    eye_up_sm[:3] = 0.0; eye_up_sm[-3:] = 0.0
    eye_lo_sm[:3] = 0.0; eye_lo_sm[-3:] = 0.0

    eye_up_rmse = float(np.sqrt(np.mean(eye_up_dy[eye_vld] ** 2))) if np.any(eye_vld) else 0.0
    eye_lo_rmse = float(np.sqrt(np.mean(eye_lo_dy[eye_vld] ** 2))) if np.any(eye_vld) else 0.0

    print(
        f"  [Render Residual] Head RMSE={head_rmse:.2f}px (max={head_max:.2f}px) | "
        f"Ear RMSE={ear_rmse:.2f}px (max={ear_max:.2f}px) | "
        f"Sclera(3D-occl) Up RMSE={eye_up_rmse:.2f}px, Lo RMSE={eye_lo_rmse:.2f}px"
    )
    return {
        "dr_sm": dr_sm,
        "ear_ddx_sm": ear_ddx_sm,
        "eye_up_sm": eye_up_sm,
        "eye_lo_sm": eye_lo_sm,
        "metrics": {
            "head_rmse": round(head_rmse, 3),
            "head_max": round(head_max, 3),
            "ear_rmse": round(ear_rmse, 3),
            "ear_max": round(ear_max, 3),
            "eye_up_rmse": round(eye_up_rmse, 3),
            "eye_lo_rmse": round(eye_lo_rmse, 3),
        },
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="Resume from existing v9_render_residual.json")
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--skip_final", action="store_true")
    ap.add_argument("--only_final", action="store_true")
    cli = ap.parse_args()

    if cli.only_final:
        print("\n================ FINAL CONVERGED BAKE + STANDALONE EXPORT + 4 VERIFICATION SHEETS ================")
        run_cmd([PY_EXE, r"work\bake_v9_ortho_textures.py"], "Final Bake UV")
        run_cmd([BLENDER_EXE, "-b", "--python", r"work\build_and_verify_v9_bald_head.py", "--", "--mode", "loop_render"], "Final Residual Check")
        res_fin = measure_render_residuals()
        run_cmd([BLENDER_EXE, "-b", "--python", r"work\build_and_verify_v9_bald_head.py", "--", "--mode", "final_export"], "Final Export & 09..12 Sheets")
        hp = os.path.join(OUT_DIR, "v9_closed_loop_history.json")
        hist = json.load(open(hp, encoding="utf-8"))["history"] if os.path.exists(hp) else []
        hist.append({"iter": "final_converged", **res_fin["metrics"]})
        with open(hp, "w", encoding="utf-8") as f:
            json.dump({"history": hist, "total_elapsed_sec": round(time.time() - t0, 2)}, f, indent=2)
        print("FINAL METRICS:", res_fin["metrics"])
        return

    if cli.resume and os.path.exists(RESID_JSON):
        prev = json.load(open(RESID_JSON, encoding="utf-8"))
        acc_dr     = np.interp(TH_GRID, prev["head_r_delta"]["theta"], prev["head_r_delta"]["dr"])
        acc_ear    = np.interp(EAR_Y_TGT, prev["ear_dx_delta"]["y"], prev["ear_dx_delta"]["ddx"])
        acc_eye_up = np.interp(EYE_DX_TGT, prev["eye_up_dy"]["dx"], prev["eye_up_dy"]["dy"])
        acc_eye_lo = np.interp(EYE_DX_TGT, prev["eye_lo_dy"]["dx"], prev["eye_lo_dy"]["dy"])
        start_it   = int(prev.get("iteration", 0))
        hp = os.path.join(OUT_DIR, "v9_closed_loop_history.json")
        history = json.load(open(hp, encoding="utf-8"))["history"][:start_it] if os.path.exists(hp) else []
        print(f"[Resume] Loaded accumulated residuals from iter {start_it}")
    else:
        acc_dr     = np.zeros_like(TH_GRID)
        acc_ear    = np.zeros_like(EAR_Y_TGT)
        acc_eye_up = np.zeros_like(EYE_DX_TGT)
        acc_eye_lo = np.zeros_like(EYE_DX_TGT)
        start_it   = 0
        history    = []

    N_ITERS = cli.iters
    DAMP = 0.78

    for k in range(N_ITERS):
        it = start_it + k
        print(f"\n================ CLOSED-LOOP ITERATION {it + 1} ================")
        run_cmd([BLENDER_EXE, "-b", "--python", r"work\build_and_verify_v9_bald_head.py", "--", "--mode", "loop_render"], f"Iter {it+1} Loop Render")
        res = measure_render_residuals()
        history.append({"iter": it + 1, **res["metrics"]})

        acc_dr     = np.clip(acc_dr + DAMP * res["dr_sm"], -18.0, 18.0)
        acc_ear    = np.clip(acc_ear + DAMP * res["ear_ddx_sm"], -18.0, 18.0)
        acc_eye_up = np.clip(acc_eye_up + DAMP * res["eye_up_sm"], -14.0, 14.0)
        acc_eye_lo = np.clip(acc_eye_lo + DAMP * res["eye_lo_sm"], -14.0, 14.0)

        resid_payload = {
            "iteration": it + 1,
            "head_r_delta": {"theta": [round(float(x), 5) for x in TH_GRID], "dr": [round(float(x), 4) for x in acc_dr]},
            "ear_dx_delta": {"y": [round(float(x), 3) for x in EAR_Y_TGT], "ddx": [round(float(x), 4) for x in acc_ear]},
            "eye_up_dy":    {"dx": [round(float(x), 3) for x in EYE_DX_TGT], "dy": [round(float(x), 4) for x in acc_eye_up]},
            "eye_lo_dy":    {"dx": [round(float(x), 3) for x in EYE_DX_TGT], "dy": [round(float(x), 4) for x in acc_eye_lo]},
        }
        with open(RESID_JSON, "w", encoding="utf-8") as f:
            json.dump(resid_payload, f, indent=2)

        run_cmd([PY_EXE, r"work\solve_kk_bald_head_v9.py", "--residual_json", RESID_JSON], f"Iter {it+1} Re-Solve v9")

    with open(os.path.join(OUT_DIR, "v9_closed_loop_history.json"), "w", encoding="utf-8") as f:
        json.dump({"history": history, "total_elapsed_sec": round(time.time() - t0, 2)}, f, indent=2)

    if not cli.skip_final:
        print("\n================ FINAL CONVERGED BAKE + STANDALONE EXPORT + 4 VERIFICATION SHEETS ================")
        run_cmd([PY_EXE, r"work\bake_v9_ortho_textures.py"], "Final Bake UV")
        run_cmd([BLENDER_EXE, "-b", "--python", r"work\build_and_verify_v9_bald_head.py", "--", "--mode", "loop_render"], "Final Residual Check")
        res_fin = measure_render_residuals()
        history.append({"iter": "final_converged", **res_fin["metrics"]})
        run_cmd([BLENDER_EXE, "-b", "--python", r"work\build_and_verify_v9_bald_head.py", "--", "--mode", "final_export"], "Final Export & 09..12 Sheets")
        with open(os.path.join(OUT_DIR, "v9_closed_loop_history.json"), "w", encoding="utf-8") as f:
            json.dump({"history": history, "total_elapsed_sec": round(time.time() - t0, 2)}, f, indent=2)
    print(f"DONE in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()
