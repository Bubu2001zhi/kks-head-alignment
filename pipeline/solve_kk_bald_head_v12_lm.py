# -*- coding: utf-8 -*-
r'''v12 Solver: 100% Pure KKS Native 52 Sliders + KKABMX Bone Modifiers, Levenberg-Marquardt on dense front+side curves. ZERO per-vertex warp.'''
import os, json, math, time
import numpy as np

t0 = time.time()
with open(os.path.abspath(r'work\solve_kk_native_face_52.py'), 'r', encoding='utf-8') as f:
    _src = f.read().split('# ======================== 3. RUN 2D ANNOTATION')[0]
_ns = {'__name__': 'kks_rig_lib'}; exec(_src, _ns)
KKSNativeHeadRig = _ns['KKSNativeHeadRig']; KK_HEAD_DEST_NAMES = _ns['KK_HEAD_DEST_NAMES']; KK_HEAD_CHAN_SPEC = _ns['KK_HEAD_CHAN_SPEC']
delta_angle = _ns['delta_angle']; euler_unity_zxy = _ns['euler_unity_zxy']; MF_JSON = _ns['MF_JSON']; RIG_JSON = _ns['RIG_JSON']; KK_DIR = _ns['KK_DIR']

FRONT_JSON = r'work\kk_extracted\v9_truth_curves.json'
SIDE_JSON  = r'work\kk_extracted\v10_side_truth.json'
OUT_PARAMS = os.path.expandvars(r'${KKS_MODEL_DIR}\liangzai_kk_face_params_v12.json')
OUT_MESH_NPZ = r'work\kk_extracted\liangzai_solved_head_v12.npz'
INIT_PARAMS = os.path.expandvars(r'${KKS_MODEL_DIR}\liangzai_kk_face_params_v11.json')

with open(FRONT_JSON, 'r', encoding='utf-8') as f: TRUTH = json.load(f)
with open(SIDE_JSON, 'r', encoding='utf-8') as f: SIDE = json.load(f)

REF_XC = float(TRUTH['xc']); REF_Y_CROWN = float(TRUTH['y_crown']); REF_Y_CHIN = float(TRUTH['y_chin'])
REF_HEAD_H = float(TRUTH['head_h_px']); CROP_BOX = list(TRUTH['crop_box'])
TARGET_HEAD_H_M = 0.2250; PPM_ORIG = REF_HEAD_H / TARGET_HEAD_H_M
CROP_CX_ORIG = 0.5 * (CROP_BOX[0] + CROP_BOX[2]); CROP_CY_ORIG = 0.5 * (CROP_BOX[1] + CROP_BOX[3])
Z_AT_CHIN = 1.4885; Z_AT_CROP_CY = Z_AT_CHIN + (REF_Y_CHIN - CROP_CY_ORIG) / PPM_ORIG
X_OFFSET_CROP_M = (CROP_CX_ORIG - REF_XC) / PPM_ORIG; ORTHO_SCALE = float(CROP_BOX[2] - CROP_BOX[0]) / PPM_ORIG
PX_PER_MM = PPM_ORIG / 1000.0

C = TRUTH['curves']
HEAD_Y = np.array(C['head_sil_y'], float); HEAD_DX = np.array(C['head_sil_dx'], float)
EAR_Y  = np.array(C['ear_y'], float);      EAR_OUT = np.array(C['ear_dx_out'], float)
EYE_DX = np.array(C['sclera_dx'], float);  EYE_YT = np.array(C['sclera_yt'], float); EYE_YB = np.array(C['sclera_yb'], float)
BROW_DX = np.array(C['brow_dx'], float);   BROW_YT = np.array(C['brow_yt'], float); BROW_YB = np.array(C['brow_yb'], float)
MOUTH_DX = np.array(C['mouth_dx'], float); MOUTH_Y = np.array(C['mouth_y'], float)
SC = SIDE['curves']
SZ = np.array(SC['z_m'], float); SYF = np.array(SC['y_front_m'], float); SYB = np.array(SC['y_back_m'], float)
o = np.argsort(SZ); SZ = SZ[o]; SYF = SYF[o]; SYB = SYB[o]
SLM = SIDE['landmarks_bl_y']

def bl_to_ref_px(pts):
    return REF_XC + pts[:, 0] * PPM_ORIG, CROP_CY_ORIG - (pts[:, 2] - Z_AT_CROP_CY) * PPM_ORIG

print('[1/4] Loading rig ...')
rig = KKSNativeHeadRig(MF_JSON, RIG_JSON, KK_DIR)
d_face = np.load(r'work\kk_extracted\face.npz')
face_bnames = [str(b) for b in d_face['bone_names']]
f_si = d_face['skin_idx']; f_sw = d_face['skin_w']; tris_head = d_face['tris'].astype(np.int32)
v_head_raw = np.column_stack([-rig.meshes['o_head']['v_world_u'][:, 0], -rig.meshes['o_head']['v_world_u'][:, 2], rig.meshes['o_head']['v_world_u'][:, 1]])
ear_bone_ids = [i for i, bn in enumerate(face_bnames) if 'Ear' in bn]
ear_w = np.clip(sum(np.where(f_si == bi, f_sw, 0.0).sum(axis=1) for bi in ear_bone_ids), 0.0, 1.0)
fr_id = face_bnames.index('cf_J_FaceRoot')
fr_w = np.clip(np.where(f_si == fr_id, f_sw, 0.0).sum(axis=1), 0.0, 1.0)
neck_hard_idx = np.where(fr_w > 0.99)[0]
ear_vert_mask = ear_w > 0.30; ear_L_mask = ear_vert_mask & (v_head_raw[:, 0] > 0.0)

def tris_to_edges(tris):
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.sort(e, axis=1); return np.unique(e, axis=0)
tri_ear_mean = ear_w[tris_head].mean(axis=1)
edges_head = tris_to_edges(tris_head[tri_ear_mean < 0.30])
edges_ear  = tris_to_edges(tris_head[tri_ear_mean > 0.30])
d_scl = np.load(r'work\kk_extracted\sclera_L.npz'); edges_scl = tris_to_edges(d_scl['tris'].astype(np.int32))
d_brow = np.load(r'work\kk_extracted\eyebrow.npz'); _bt = d_brow['tris'].astype(np.int32); _bv = d_brow['verts'].astype(np.float64)
_bx = -_bv[:, 0]; tri_brow_L = (_bx[_bt[:, 0]] > 0.0) & (_bx[_bt[:, 1]] > 0.0) & (_bx[_bt[:, 2]] > 0.0); edges_brow_L = tris_to_edges(_bt[tri_brow_L])

from collections import Counter
_ec = Counter()
for a, b, c in tris_head:
    for u, v in ((a, b), (b, c), (c, a)): _ec[(min(int(u), int(v)), max(int(u), int(v)))] += 1
_adj = {}
for (u, v), cnt in _ec.items():
    if cnt == 1: _adj.setdefault(u, []).append(v); _adj.setdefault(v, []).append(u)
_vis = set(); mouth_loop_idx = None
for u in _adj:
    if u in _vis: continue
    comp = []; q = [u]; _vis.add(u)
    while q:
        cur = q.pop(); comp.append(cur)
        for nb in _adj[cur]:
            if nb not in _vis: _vis.add(nb); q.append(nb)
    ca = np.array(comp, dtype=np.int32)
    if len(ca) == 34 and v_head_raw[ca, 1].mean() < -0.04: mouth_loop_idx = ca; break

# sample grids
SIL_Y = np.linspace(196.0, 984.0, 48)
SIL_T = np.interp(SIL_Y, HEAD_Y, HEAD_DX)
EAR_Y_S = np.linspace(656.0, 822.0, 16)
EAR_T = np.interp(EAR_Y_S, EAR_Y, EAR_OUT)
EYE_COLS = np.linspace(EYE_DX.min() + 4.0, EYE_DX.max() - 4.0, 16)
EYE_YT_T = np.interp(EYE_COLS, EYE_DX, EYE_YT); EYE_YB_T = np.interp(EYE_COLS, EYE_DX, EYE_YB)
BROW_COLS = np.linspace(BROW_DX.min() + 3.0, BROW_DX.max() - 3.0, 12)
BROW_C_T = 0.5 * (np.interp(BROW_COLS, BROW_DX, BROW_YT) + np.interp(BROW_COLS, BROW_DX, BROW_YB))
ob = np.argsort(MOUTH_DX); MDX = MOUTH_DX[ob]; MY = MOUTH_Y[ob]
MOUTH_BINS = np.linspace(-38.0, 38.0, 9); MOUTH_T = np.interp(MOUTH_BINS, MDX, MY)
SIDE_Z = np.linspace(1.495, 1.705, 15); SIDE_YF_T = np.interp(SIDE_Z, SZ, SYF)

# ===================== ABMX params =====================
ABMX_SPEC = [
    ('face_sx', 'scale', 0.84, 1.12, 0.881), ('face_sy', 'scale', 0.92, 1.10, 0.965), ('face_sz', 'scale', 0.86, 1.14, 1.044),
    ('face_pitch', 'rot', -8.0, 8.0, 0.0), ('face_py', 'pos', -0.010, 0.010, 0.0), ('face_pz', 'pos', -0.010, 0.010, 0.0),
    ('up_sx', 'scale', 0.78, 1.10, 1.0), ('up_sy', 'scale', 0.92, 1.14, 1.0), ('up_sz', 'scale', 0.78, 1.14, 1.0),
    ('up_py', 'pos', -0.010, 0.016, 0.0), ('up_pz', 'pos', -0.012, 0.012, 0.0),
    ('uptz_sx', 'scale', 0.86, 1.16, 1.0),
    ('eyetz_py', 'pos', -0.012, 0.012, 0.0), ('eyetz_pz', 'pos', -0.008, 0.008, 0.0),
    ('eye_sx', 'scale', 0.78, 1.32, 0.99), ('eye_sy', 'scale', 0.64, 1.10, 0.746),
    ('eye_tx', 'pos', -0.012, 0.012, 0.0002), ('eye_ty', 'pos', -0.016, 0.008, -0.0104), ('eye_tz', 'pos', -0.008, 0.008, 0.0),
    ('hitomi_tx', 'pos', -0.005, 0.005, 0.0), ('hitomi_ty', 'pos', -0.005, 0.005, 0.0),
    ('mayu_tx', 'pos', -0.008, 0.008, 0.0), ('mayu_py', 'pos', -0.016, 0.010, -0.0082),
    ('mouth_py', 'pos', -0.014, 0.008, -0.009), ('mouth_pz', 'pos', -0.008, 0.008, 0.0),
    ('nose_py', 'pos', -0.014, 0.006, -0.011), ('nose_pz', 'pos', -0.008, 0.014, 0.0),
    ('ear_py', 'pos', -0.020, 0.006, -0.0117), ('ear_pz', 'pos', -0.014, 0.014, 0.0),
    ('ear_sx', 'scale', 0.84, 1.16, 1.0), ('ear_sy', 'scale', 0.84, 1.16, 0.937), ('ear_sz', 'scale', 0.84, 1.16, 1.0),
    ('chin_py', 'pos', -0.010, 0.010, 0.0), ('cheekbase_sx', 'scale', 0.86, 1.20, 1.0),
]
AB_NAMES = [s[0] for s in ABMX_SPEC]; AB_LO = np.array([s[2] for s in ABMX_SPEC], float); AB_HI = np.array([s[3] for s in ABMX_SPEC], float)
AB_INIT = np.array([s[4] for s in ABMX_SPEC], float); AB_KIND = [s[1] for s in ABMX_SPEC]

def eval_bones_v12(vals, abv):
    ab = {AB_NAMES[i]: float(abv[i]) for i in range(len(AB_NAMES))}
    src_pos, src_rot, src_scl = {}, {}, {}
    for idx, bn in enumerate(KK_HEAD_DEST_NAMES):
        if bn in rig.rest_local:
            p, _, e, s = rig.rest_local[bn]; src_pos[idx] = p.copy(); src_rot[idx] = np.array(e, float); src_scl[idx] = s.copy()
        else: src_pos[idx] = np.zeros(3); src_rot[idx] = np.zeros(3); src_scl[idx] = np.ones(3)
    for entry in rig.face_entries:
        idx = rig.dest_name_to_idx.get(entry['bone'])
        if idx is None or not entry['keys']: continue
        keys = entry['keys']; nk = len(keys); frame = (nk - 1) * float(vals[entry['slider']])
        low = max(0, min(nk - 2, int(math.floor(frame)))); high = min(low + 1, nk - 1); amt = frame - low
        ka, kb = keys[low], keys[high]; mask = entry['mask']
        for ch in range(3):
            if mask[ch]: src_pos[idx][ch] = ka['p'][ch] + (kb['p'][ch] - ka['p'][ch]) * amt
            if mask[ch + 3]: src_rot[idx][ch] = ka['r'][ch] + delta_angle(ka['r'][ch], kb['r'][ch]) * amt
            if mask[ch + 6]: src_scl[idx][ch] = ka['s'][ch] + (kb['s'][ch] - ka['s'][ch]) * amt
    locals_cur = {}
    for bn in rig.head_order:
        p0, rm0, e0, s0 = rig.rest_local[bn]; idx = rig.dest_name_to_idx.get(bn)
        if idx is not None:
            pm, rmk, sm = KK_HEAD_CHAN_SPEC[idx]; p = p0.copy(); s = s0.copy()
            for ch in range(3):
                if pm[ch]: p[ch] = src_pos[idx][ch]
                if sm[ch]: s[ch] = src_scl[idx][ch]
            if any(rmk):
                eu = [src_rot[idx][ch] if rmk[ch] else 0.0 for ch in range(3)]; rm = euler_unity_zxy(eu[0], eu[1], eu[2])
            else: rm = rm0
        else: p, rm, s = p0.copy(), rm0, s0.copy()
        if bn == 'cf_J_FaceBase':
            s = s * np.array([ab['face_sx'], ab['face_sy'], ab['face_sz']])
            p = p + np.array([0.0, ab['face_py'], ab['face_pz']])
            if abs(ab['face_pitch']) > 1e-9:
                a = math.radians(ab['face_pitch']); ca, sa = math.cos(a), math.sin(a)
                rm = rm @ np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]])
        elif bn == 'cf_J_FaceUp_ty':
            s = s * np.array([ab['up_sx'], ab['up_sy'], ab['up_sz']]); p = p + np.array([0.0, ab['up_py'], ab['up_pz']])
        elif bn == 'cf_J_FaceUp_tz':
            s = s * np.array([ab['uptz_sx'], 1.0, 1.0])
        elif bn == 'cf_J_Eye_tz':
            p = p + np.array([0.0, ab['eyetz_py'], ab['eyetz_pz']])
        elif bn == 'cf_J_Eye_rz_L':
            s = s * np.array([ab['eye_sx'], ab['eye_sy'], 1.0]); p = p + np.array([-ab['eye_tx'], ab['eye_ty'], ab['eye_tz']])
        elif bn == 'cf_J_Eye_rz_R':
            s = s * np.array([ab['eye_sx'], ab['eye_sy'], 1.0]); p = p + np.array([+ab['eye_tx'], ab['eye_ty'], ab['eye_tz']])
        elif bn == 'cf_J_hitomi_tx_L': p = p + np.array([+ab['hitomi_tx'], ab['hitomi_ty'], 0.0])
        elif bn == 'cf_J_hitomi_tx_R': p = p + np.array([-ab['hitomi_tx'], ab['hitomi_ty'], 0.0])
        elif bn == 'cf_J_Mayu_L': p = p + np.array([+ab['mayu_tx'], ab['mayu_py'], 0.0])
        elif bn == 'cf_J_Mayu_R': p = p + np.array([-ab['mayu_tx'], ab['mayu_py'], 0.0])
        elif bn == 'cf_J_MouthBase_ty': p = p + np.array([0.0, ab['mouth_py'], ab['mouth_pz']])
        elif bn == 'cf_J_NoseBase_rx': p = p + np.array([0.0, ab['nose_py'], ab['nose_pz']])
        elif bn in ('cf_J_EarBase_ry_L', 'cf_J_EarBase_ry_R'):
            p = p + np.array([0.0, ab['ear_py'], ab['ear_pz']]); s = s * np.array([ab['ear_sx'], ab['ear_sy'], ab['ear_sz']])
        elif bn == 'cf_J_Chin_Base': p = p + np.array([0.0, ab['chin_py'], 0.0])
        elif bn == 'cf_J_CheekUpBase': s = s * np.array([ab['cheekbase_sx'], 1.0, 1.0])
        locals_cur[bn] = (p, rm, s)
    return rig._fk_from_locals(locals_cur)

def row_max_dx(px, py, edges, y_rows):
    pa = py[edges[:, 0]]; pb = py[edges[:, 1]]; xa = px[edges[:, 0]]; xb = px[edges[:, 1]]; dy = pb - pa
    m = ((pa[:, None] - y_rows[None, :]) * (pb[:, None] - y_rows[None, :]) <= 0.0) & (np.abs(dy)[:, None] > 1e-9)
    safe = np.where(np.abs(dy) > 1e-9, dy, 1.0)[:, None]
    t = np.where(m, (y_rows[None, :] - pa[:, None]) / safe, 0.0)
    xs = xa[:, None] + t * (xb - xa)[:, None]
    adx = np.where(m, np.abs(xs - REF_XC), -1.0)
    out = adx.max(axis=0); out[out < 0] = 0.0; return out

def col_span_y(px, py, edges, x_cols):
    pa = px[edges[:, 0]]; pb = px[edges[:, 1]]; ya = py[edges[:, 0]]; yb = py[edges[:, 1]]; dx = pb - pa
    m = ((pa[:, None] - x_cols[None, :]) * (pb[:, None] - x_cols[None, :]) <= 0.0) & (np.abs(dx)[:, None] > 1e-9)
    safe = np.where(np.abs(dx) > 1e-9, dx, 1.0)[:, None]
    t = np.where(m, (x_cols[None, :] - pa[:, None]) / safe, 0.0)
    ys = ya[:, None] + t * (yb - ya)[:, None]
    return np.where(m, ys, 1e9).min(axis=0), np.where(m, ys, -1e9).max(axis=0)

def side_min_y(z, y, edges, z_rows):
    za = z[edges[:, 0]]; zb = z[edges[:, 1]]; ya = y[edges[:, 0]]; yb = y[edges[:, 1]]; dz = zb - za
    m = ((za[:, None] - z_rows[None, :]) * (zb[:, None] - z_rows[None, :]) <= 0.0) & (np.abs(dz)[:, None] > 1e-9)
    safe = np.where(np.abs(dz) > 1e-9, dz, 1.0)[:, None]
    t = np.where(m, (z_rows[None, :] - za[:, None]) / safe, 0.0)
    ys = ya[:, None] + t * (yb - ya)[:, None]
    return np.where(m, ys, 1e9).min(axis=0)

def measure(vals, abv):
    w = eval_bones_v12(vals, abv)
    vh = rig.deform_mesh_blender('o_head', w)
    px, py = bl_to_ref_px(vh); adx = np.abs(px - REF_XC)
    m = {}
    m['sil'] = row_max_dx(px, py, edges_head, SIL_Y); m['ear'] = row_max_dx(px, py, edges_ear, EAR_Y_S)
    m['y_crown'] = float(py.min()); m['y_chin'] = float(py.max())
    epy = py[ear_L_mask]; m['ear_top'] = float(epy.min()); m['ear_bot'] = float(epy.max()); m['ear_dx_out'] = float(np.percentile(adx[ear_L_mask], 99.5))
    vsc = rig.deform_mesh_blender('o_sclera_L', w); sx, sy = bl_to_ref_px(vsc)
    yt, yb = col_span_y(sx, sy, edges_scl, REF_XC + EYE_COLS); m['eye_yt'] = yt; m['eye_yb'] = yb
    m['eye_top'] = float(sy.min()); m['eye_bot'] = float(sy.max()); m['x_eye_in'] = float(sx.min() - REF_XC); m['x_eye_out'] = float(sx.max() - REF_XC)
    vir = rig.deform_mesh_blender('o_iris_L', w); ix, iy = bl_to_ref_px(vir)
    m['iris_cx'] = float(0.5 * (ix.min() + ix.max()) - REF_XC); m['iris_cy'] = float(0.5 * (iy.min() + iy.max()))
    m['iris_rx'] = float(0.5 * (ix.max() - ix.min())); m['iris_ry'] = float(0.5 * (iy.max() - iy.min()))
    vbr = rig.deform_mesh_blender('o_eyebrow', w); bx, by = bl_to_ref_px(vbr); bdx = bx - REF_XC
    byt, byb = col_span_y(bdx, by, edges_brow_L, BROW_COLS); m['brow_c'] = 0.5 * (byt + byb)
    m['y_brow'] = float(np.median(by[bdx > 0.01]))
    mdx = adx[mouth_loop_idx] * np.sign(px[mouth_loop_idx] - REF_XC); mpy = py[mouth_loop_idx]
    mm = np.zeros(len(MOUTH_BINS))
    for k, b in enumerate(MOUTH_BINS):
        sel = np.abs(mdx - b) < 7.0; mm[k] = float(np.median(mpy[sel])) if np.any(sel) else float(np.median(mpy))
    m['mouth_y'] = mm; m['mouth_w'] = float(px[mouth_loop_idx].max() - px[mouth_loop_idx].min())
    vf = vh[(np.abs(vh[:, 0]) < 0.008) & (vh[:, 2] > 1.525) & (vh[:, 2] < 1.590)]
    i_n = int(np.argmin(vf[:, 1])); _, ny = bl_to_ref_px(vf[i_n:i_n + 1]); m['y_nose'] = float(ny[0]); m['nose_y_m'] = float(vf[i_n, 1])
    m['side_yf'] = side_min_y(vh[:, 2], vh[:, 1], edges_head, SIDE_Z)
    m['eye_y_front'] = float(vsc[:, 1].min())
    vb = vbr[bdx > 0.01]; m['brow_y_front'] = float(vb[:, 1].min()) if len(vb) else 0.0
    m['mouth_y_front'] = float(vh[mouth_loop_idx, 1].min())
    ve = vh[ear_L_mask]; m['ear_y_front'] = float(ve[:, 1].min()); m['ear_y_back'] = float(ve[:, 1].max())
    return m

T = TRUTH
def residuals(vals, abv):
    m = measure(vals, abv); r = []
    r.append((m['sil'] - SIL_T) * 1.0)
    r.append((m['ear'] - EAR_T) * 1.0)
    r.append((m['eye_yt'] - EYE_YT_T) * 1.5); r.append((m['eye_yb'] - EYE_YB_T) * 1.5)
    r.append((m['mouth_y'] - MOUTH_T) * 1.5)
    r.append((m['side_yf'] - SIDE_YF_T) * 1000.0 * PX_PER_MM * 0.8)
    r.append((m['brow_c'] - BROW_C_T) * 1.0)
    lm = [m['y_crown'] - T['y_crown'], m['y_chin'] - T['y_chin'], (m['ear_top'] - T['ear_y_bounds'][0]) * 1.2, (m['ear_bot'] - T['ear_y_bounds'][1]) * 1.2,
          (m['ear_dx_out'] - T['ear_dx_out_max']) * 1.5, (m['eye_top'] - T['eye_top']) * 1.2, (m['eye_bot'] - T['eye_bot']) * 1.2,
          (m['x_eye_in'] - T['eye_in']) * 1.2, (m['x_eye_out'] - T['eye_out']) * 1.2, (m['iris_cx'] - T['iris_cx_dx']) * 1.2,
          (m['iris_cy'] - T['iris_cy']) * 1.2, (m['iris_rx'] - T['iris_rx']) * 1.0, (m['iris_ry'] - T['iris_ry']) * 1.0,
          (m['y_brow'] - T['y_brow']) * 1.0, (m['mouth_w'] - T['w_mouth']) * 1.0, (m['y_nose'] - T['y_nose']) * 1.0]
    r.append(np.array(lm))
    sm = [(m['nose_y_m'] - SLM['nose_y_m']) * 1000.0 * PX_PER_MM * 0.8, (m['eye_y_front'] - SLM['eye_y_front_m']) * 1000.0 * PX_PER_MM * 0.8,
          (m['brow_y_front'] - SLM['brow_y_front_m']) * 1000.0 * PX_PER_MM * 0.8, (m['mouth_y_front'] - SLM['mouth_y_front_m']) * 1000.0 * PX_PER_MM * 0.8,
          (m['ear_y_front'] - SLM['ear_y_front_m']) * 1000.0 * PX_PER_MM * 0.6, (m['ear_y_back'] - SLM['ear_y_back_m']) * 1000.0 * PX_PER_MM * 0.6]
    r.append(np.array(sm))
    r.append((vals - 0.5) * 0.12)
    reg_ab = np.where([k == 'scale' for k in AB_KIND], (abv - 1.0) * 2.0, np.where([k == 'pos' for k in AB_KIND], abv * 120.0, abv * 0.15))
    r.append(reg_ab)
    return np.concatenate(r)

with open(INIT_PARAMS, 'r', encoding='utf-8') as f: INIT = json.load(f)
x_vals = np.array(INIT['faceValues'], float)
old_ab = dict(zip(INIT.get('abmx_names', []), INIT.get('abmx_vec', [])))
x_ab = AB_INIT.copy()
for i, n in enumerate(AB_NAMES):
    if n in old_ab: x_ab[i] = float(old_ab[n])
LO = np.concatenate([np.zeros(52), AB_LO]); HI = np.concatenate([np.ones(52), AB_HI])
LO[33] = 0.42; HI[33] = 0.68; LO[34] = 0.08; HI[34] = 0.80
x = np.concatenate([x_vals, x_ab]); x = np.clip(x, LO, HI)
# scale each param to ~unit so LM conditioning is fine
STEP = np.concatenate([np.full(52, 0.002), np.array([0.002 if k == 'scale' else (0.0005 if k == 'pos' else 0.05) for k in AB_KIND])])

def res_of(x):
    return residuals(x[:52], x[52:])

r = res_of(x); cost = float(r @ r)
print(f'[2/4] initial cost={cost:.1f}  (t={time.time()-t0:.1f}s)')
lam = 1.0
for it in range(30):
    n = len(x); J = np.zeros((len(r), n))
    for i in range(n):
        h = STEP[i]
        xp = x.copy()
        if x[i] + h <= HI[i]: xp[i] += h
        else: xp[i] -= h
        rp = res_of(xp)
        J[:, i] = (rp - r) / (xp[i] - x[i])
    A = J.T @ J; g = J.T @ r
    accepted = False
    for _ in range(8):
        try:
            d = np.linalg.solve(A + lam * np.diag(np.maximum(np.diag(A), 1e-6)), -g)
        except np.linalg.LinAlgError:
            lam *= 10; continue
        xn = np.clip(x + d, LO, HI)
        rn = res_of(xn); cn = float(rn @ rn)
        if cn < cost - 1e-6:
            x = xn; r = rn; cost = cn; lam = max(lam * 0.4, 1e-7); accepted = True; break
        lam *= 5.0
    print(f'  it={it:02d} cost={cost:9.2f} lam={lam:.1e} accepted={accepted} t={time.time()-t0:.1f}s')
    if not accepted or lam > 1e7: break
    if it > 3 and cost > prev_cost * 0.9995: pass
    prev_cost = cost

best_vals = x[:52]; best_abv = x[52:]
m = measure(best_vals, best_abv)
print('\n=== v12 metrics ===')
print('  crown diff %.2f  chin diff %.2f' % (m['y_crown']-T['y_crown'], m['y_chin']-T['y_chin']))
print('  silhouette mean %.2fpx max %.2fpx' % (np.mean(np.abs(m['sil']-SIL_T)), np.max(np.abs(m['sil']-SIL_T))))
print('  ear outer mean %.2fpx max %.2fpx' % (np.mean(np.abs(m['ear']-EAR_T)), np.max(np.abs(m['ear']-EAR_T))))
print('  eye yt %.2fpx yb %.2fpx' % (np.mean(np.abs(m['eye_yt']-EYE_YT_T)), np.mean(np.abs(m['eye_yb']-EYE_YB_T))))
print('  brow center %.2fpx  mouth %.2fpx  side mean %.2fmm max %.2fmm' % (np.mean(np.abs(m['brow_c']-BROW_C_T)), np.mean(np.abs(m['mouth_y']-MOUTH_T)), np.mean(np.abs(m['side_yf']-SIDE_YF_T))*1000, np.max(np.abs(m['side_yf']-SIDE_YF_T))*1000))
print('  iris cx %.2f cy %.2f rx %.2f ry %.2f' % (m['iris_cx']-T['iris_cx_dx'], m['iris_cy']-T['iris_cy'], m['iris_rx']-T['iris_rx'], m['iris_ry']-T['iris_ry']))
print('  ABMX:', {n: round(float(best_abv[i]),5) for i,n in enumerate(AB_NAMES)})
print('  sliders:', [round(float(v),4) for v in best_vals])
print('  t=%.1fs' % (time.time()-t0))
