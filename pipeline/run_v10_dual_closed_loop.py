# -*- coding: utf-8 -*-
r"""
Stage 5 Orchestrator for v10 Dual-View (Front + Side) Pixel-Level Alignment:
Runs 2 fast closed-loop iterations updating BOTH:
  - Front residuals (`ear_dx_delta`, `eye_up_dy`, `eye_lo_dy`)
  - Side residuals  (`side_y_front_delta` along Blender Z)
Then bakes final v10 UV textures (`work/bake_v10_ortho_textures.py`) and runs
`work/build_and_verify_v10_bald_head.py --mode final_export` to export
`靓仔KKS素体头模 (.blend / .fbx / .glb)` and render all 6 sheets `09~14`!
"""
import os
import sys
import json
import time
import subprocess
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter1d

t0 = time.time()

PY_EXE       = os.path.expandvars(r"${PYTHON_EXE}")
BLENDER_EXE  = os.path.expandvars(r"${BLENDER_EXE}")
FRONT_JSON   = r"work\kk_extracted\v9_truth_curves.json"
SIDE_JSON    = r"work\kk_extracted\v10_side_truth.json"
RESID_JSON   = r"work\kk_extracted\v10_dual_residual.json"
OUT_DIR      = os.path.expandvars(r"${KKS_MODEL_DIR}\endfield_renders")

F_TRUTH = json.load(open(FRONT_JSON, encoding="utf-8"))
S_TRUTH = json.load(open(SIDE_JSON,  encoding="utf-8"))

CF = F_TRUTH["curves"]
REF_XC      = float(F_TRUTH["xc"])
CROP_BOX    = list(F_TRUTH["crop_box"])
EAR_Y_TGT   = np.array(CF["ear_y"], dtype=np.float64)
EAR_DX_OUT  = np.array(CF["ear_dx_out"], dtype=np.float64)
EYE_DX_TGT  = np.array(CF["sclera_dx"], dtype=np.float64)
EYE_YUP_TGT = np.array(CF["sclera_yt"], dtype=np.float64)
EYE_YLO_TGT = np.array(CF["sclera_yb"], dtype=np.float64)

CS = S_TRUTH["curves"]
SIDE_Z_M     = np.array(CS["z_m"], dtype=np.float64)[::-1]
SIDE_Y_FRONT = np.array(CS["y_front_m"], dtype=np.float64)[::-1]
SCAM         = S_TRUTH["side_overlay_camera"]
S_CY_M       = float(SCAM["center_y_m"])
S_CZ_M       = float(SCAM["center_z_m"])
S_PPM        = float(SCAM["ppm_out_1100"])


def run_cmd(cmd, label):
    print(f"\n>>> [{label}] {' '.join(cmd)}")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.stdout:
        for ln in res.stdout.strip().splitlines()[-16:]:
            print("  " + ln)
    if res.returncode != 0:
        print("STDERR:", res.stderr[-1500:])
        raise RuntimeError(f"Command failed ({label}): exit={res.returncode}")


def measure_dual_residuals():
    # 1) Front ear & 3D-occluded sclera residuals
    fr_rgba = np.asarray(Image.open(os.path.join(OUT_DIR, "_v10_loop_front_rgba.png")).convert("RGBA"))
    fr_sil  = fr_rgba[:, :, 3] > 127
    fr_edge = fr_sil & (~binary_erosion(fr_sil))
    ey_c, ex_c = np.where(fr_edge)
    px_b = ex_c.astype(np.float64) + CROP_BOX[0]
    py_b = ey_c.astype(np.float64) + CROP_BOX[1]
    adx_b = np.abs(px_b - REF_XC)

    ear_ddx = np.zeros_like(EAR_Y_TGT)
    ear_vld = np.zeros(len(EAR_Y_TGT), dtype=bool)
    for k, yt in enumerate(EAR_Y_TGT):
        sub = adx_b[np.abs(py_b - yt) < 2.5]
        if len(sub):
            ear_ddx[k] = EAR_DX_OUT[k] - float(sub.max())
            ear_vld[k] = True
    ear_ddx = np.clip(ear_ddx, -10.0, 10.0)
    ear_sm  = gaussian_filter1d(ear_ddx, sigma=2.2)
    ear_rmse = float(np.sqrt(np.mean(ear_ddx[ear_vld] ** 2))) if np.any(ear_vld) else 0.0

    scl_img = np.asarray(Image.open(os.path.join(OUT_DIR, "_v10_loop_sclera_mask.png")).convert("RGB"))
    scl_m = (scl_img[:, :, 1] > 140) & (scl_img[:, :, 2] > 140) & (scl_img[:, :, 0] < 80)
    sy_c, sx_c = np.where(scl_m)
    spx_b = sx_c.astype(np.float64) + CROP_BOX[0]
    spy_b = sy_c.astype(np.float64) + CROP_BOX[1]
    sadx_b = np.abs(spx_b - REF_XC)

    eye_up_dy = np.zeros_like(EYE_DX_TGT)
    eye_lo_dy = np.zeros_like(EYE_DX_TGT)
    eye_vld = np.zeros(len(EYE_DX_TGT), dtype=bool)
    for k, dx_t in enumerate(EYE_DX_TGT):
        if k < 3 or k >= len(EYE_DX_TGT) - 3: continue
        sub = spy_b[np.abs(sadx_b - dx_t) < 2.0]
        if len(sub) >= 3:
            eye_up_dy[k] = EYE_YUP_TGT[k] - float(sub.min())
            eye_lo_dy[k] = EYE_YLO_TGT[k] - float(sub.max())
            eye_vld[k] = True
    eye_up_dy = np.clip(eye_up_dy, -8.0, 8.0)
    eye_lo_dy = np.clip(eye_lo_dy, -8.0, 8.0)
    eye_up_sm = gaussian_filter1d(eye_up_dy, sigma=2.0); eye_up_sm[:3] = 0.0; eye_up_sm[-3:] = 0.0
    eye_lo_sm = gaussian_filter1d(eye_lo_dy, sigma=2.0); eye_lo_sm[:3] = 0.0; eye_lo_sm[-3:] = 0.0
    eye_up_rmse = float(np.sqrt(np.mean(eye_up_dy[eye_vld] ** 2))) if np.any(eye_vld) else 0.0
    eye_lo_rmse = float(np.sqrt(np.mean(eye_lo_dy[eye_vld] ** 2))) if np.any(eye_vld) else 0.0

    # 2) Side front-profile residual dy_m(Z) from rendered 1100x1100 side silhouette!
    sd_rgba = np.asarray(Image.open(os.path.join(OUT_DIR, "_v10_loop_side_rgba.png")).convert("RGBA"))
    sd_sil  = sd_rgba[:, :, 3] > 127
    sd_edge = sd_sil & (~binary_erosion(sd_sil))
    sdy_c, sdx_c = np.where(sd_edge)
    # Convert side 1100x1100 pixel -> Blender (Y, Z)
    mod_y_m = S_CY_M + (sdx_c.astype(np.float64) - 550.0) / S_PPM
    mod_z_m = S_CZ_M - (sdy_c.astype(np.float64) - 550.0) / S_PPM

    side_dy_m = np.zeros_like(SIDE_Z_M)
    side_vld  = np.zeros(len(SIDE_Z_M), dtype=bool)
    for k, zg in enumerate(SIDE_Z_M):
        if zg < 1.491 or zg > 1.711: continue
        sub = mod_y_m[np.abs(mod_z_m - zg) < 0.0016]
        if len(sub):
            # Front-most rendered Y at height zg
            side_dy_m[k] = SIDE_Y_FRONT[k] - float(sub.min())
            side_vld[k] = True
    side_dy_m = np.clip(side_dy_m, -0.012, 0.012)
    side_dy_sm = gaussian_filter1d(side_dy_m, sigma=2.0)
    side_rmse_px = float(np.sqrt(np.mean((side_dy_m[side_vld] * S_PPM) ** 2))) if np.any(side_vld) else 0.0

    print(
        f"  [Dual Residual] Ear RMSE={ear_rmse:.2f}px | Sclera Up={eye_up_rmse:.2f}px, Lo={eye_lo_rmse:.2f}px | "
        f"Side Front Profile RMSE={side_rmse_px:.2f}px"
    )
    return {
        "ear_sm": ear_sm,
        "eye_up_sm": eye_up_sm,
        "eye_lo_sm": eye_lo_sm,
        "side_dy_sm": side_dy_sm,
        "metrics": {
            "ear_rmse_px": round(ear_rmse, 3),
            "eye_up_rmse_px": round(eye_up_rmse, 3),
            "eye_lo_rmse_px": round(eye_lo_rmse, 3),
            "side_front_rmse_px": round(side_rmse_px, 3),
        },
    }


def main():
    acc_ear    = np.zeros_like(EAR_Y_TGT)
    acc_eye_up = np.zeros_like(EYE_DX_TGT)
    acc_eye_lo = np.zeros_like(EYE_DX_TGT)
    acc_side_y = np.zeros_like(SIDE_Z_M)

    history = []
    N_ITERS = 3
    DAMP = 0.78

    for it in range(N_ITERS):
        print(f"\n================ V10 DUAL-VIEW CLOSED-LOOP ITERATION {it + 1}/{N_ITERS} ================")
        run_cmd([BLENDER_EXE, "-b", "--python", r"work\build_and_verify_v10_bald_head.py", "--", "--mode", "loop_render"], f"Iter {it+1} Dual Loop Render")
        res = measure_dual_residuals()
        history.append({"iter": it + 1, **res["metrics"]})

        acc_ear    = np.clip(acc_ear + DAMP * res["ear_sm"], -16.0, 16.0)
        acc_eye_up = np.clip(acc_eye_up + DAMP * res["eye_up_sm"], -14.0, 14.0)
        acc_eye_lo = np.clip(acc_eye_lo + DAMP * res["eye_lo_sm"], -14.0, 14.0)
        acc_side_y = np.clip(acc_side_y + DAMP * res["side_dy_sm"], -0.015, 0.015)

        payload = {
            "iteration": it + 1,
            "ear_dx_delta":    {"y": [round(float(x), 3) for x in EAR_Y_TGT], "ddx": [round(float(x), 4) for x in acc_ear]},
            "eye_up_dy":       {"dx": [round(float(x), 3) for x in EYE_DX_TGT], "dy": [round(float(x), 4) for x in acc_eye_up]},
            "eye_lo_dy":       {"dx": [round(float(x), 3) for x in EYE_DX_TGT], "dy": [round(float(x), 4) for x in acc_eye_lo]},
            "side_front_dy_m": {"z_m": [round(float(x), 6) for x in SIDE_Z_M], "dy_m": [round(float(x), 6) for x in acc_side_y]},
        }
        with open(RESID_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        run_cmd([PY_EXE, r"work\solve_kk_bald_head_v10.py", "--residual_json", RESID_JSON], f"Iter {it+1} Dual Re-Solve")

    print("\n================ FINAL V10 TEXTURE BAKE + STANDALONE EXPORT + 6 VERIFICATION SHEETS ================")
    run_cmd([PY_EXE, r"work\bake_v10_ortho_textures.py"], "Final v10 UV Bake")
    run_cmd([BLENDER_EXE, "-b", "--python", r"work\build_and_verify_v10_bald_head.py", "--", "--mode", "loop_render"], "Final Residual Check")
    res_fin = measure_dual_residuals()
    history.append({"iter": "final_converged", **res_fin["metrics"]})

    run_cmd([BLENDER_EXE, "-b", "--python", r"work\build_and_verify_v10_bald_head.py", "--", "--mode", "final_export"], "Final Export & 09..14 Sheets")

    with open(os.path.join(OUT_DIR, "v10_dual_closed_loop_history.json"), "w", encoding="utf-8") as f:
        json.dump({"history": history, "total_elapsed_sec": round(time.time() - t0, 2)}, f, indent=2)
    print("\n=== V10 DUAL-VIEW CONVERGENCE HISTORY ===")
    for h in history:
        print(" ", h)
    print(f"ALL DONE in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()
