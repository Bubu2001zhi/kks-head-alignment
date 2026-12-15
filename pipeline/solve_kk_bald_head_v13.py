# -*- coding: utf-8 -*-
r'''v13 Solver: 100% Pure KKS Native 52 Sliders + KKABMX Bone Modifiers (scale/pos/rot on native head bones, ZERO per-vertex warp).'''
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
OUT_PARAMS = os.path.expandvars(r'${KKS_MODEL_DIR}\liangzai_kk_face_params_v13.json')
OUT_MESH_NPZ = r'work\kk_extracted\liangzai_solved_head_v13.npz'

with open(FRONT_JSON, 'r', encoding='utf-8') as f: TRUTH = json.load(f)
with open(SIDE_JSON, 'r', encoding='utf-8') as f: SIDE = json.load(f)

REF_XC = float(TRUTH['xc']); REF_Y_CROWN = float(TRUTH['y_crown']); REF_Y_CHIN = float(TRUTH['y_chin'])
REF_HEAD_H = float(TRUTH['head_h_px']); CROP_BOX = list(TRUTH['crop_box'])
TARGET_HEAD_H_M = 0.2250; PPM_ORIG = REF_HEAD_H / TARGET_HEAD_H_M
CROP_CX_ORIG = 0.5 * (CROP_BOX[0] + CROP_BOX[2]); CROP_CY_ORIG = 0.5 * (CROP_BOX[1] + CROP_BOX[3])
Z_AT_CHIN = 1.4885; Z_AT_CROP_CY = Z_AT_CHIN + (REF_Y_CHIN - CROP_CY_ORIG) / PPM_ORIG
X_OFFSET_CROP_M = (CROP_CX_ORIG - REF_XC) / PPM_ORIG; ORTHO_SCALE = float(CROP_BOX[2] - CROP_BOX[0]) / PPM_ORIG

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

print('[1/5] Loading rig ...')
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

# sample grids (dense, covering full height)
SIL_Y = np.linspace(212.0, 982.0, 46)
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
# kind: 'scale' (xyz triple applied as multipliers on local scale), 'pos' (local translation), 'rot' (deg)
ABMX_SPEC = [
    ('face_sx', 'scale', 0.84, 1.14, 0.881), ('face_sy', 'scale', 0.92, 1.10, 0.965), ('face_sz', 'scale', 0.86, 1.16, 1.044),
    ('face_pitch', 'rot', -9.0, 9.0, 0.0), ('face_py', 'pos', -0.012, 0.012, 0.0), ('face_pz', 'pos', -0.012, 0.012, 0.0),
    ('up_sx', 'scale', 0.78, 1.12, 1.0), ('up_sy', 'scale', 0.92, 1.14, 1.0), ('up_sz', 'scale', 0.78, 1.16, 1.0),
    ('up_py', 'pos', -0.012, 0.018, 0.0), ('up_pz', 'pos', -0.014, 0.014, 0.0),
    ('uptz_sx', 'scale', 0.84, 1.18, 1.0),
    ('eyetz_py', 'pos', -0.014, 0.014, 0.0), ('eyetz_pz', 'pos', -0.010, 0.010, 0.0),
    ('eye_sx', 'scale', 0.78, 1.40, 0.99), ('eye_sy', 'scale', 0.64, 1.12, 0.746),
    ('eye_tx', 'pos', -0.014, 0.014, 0.0002), ('eye_ty', 'pos', -0.018, 0.010, -0.0104), ('eye_tz', 'pos', -0.010, 0.010, 0.0),
    ('hitomi_tx', 'pos', -0.006, 0.006, 0.0), ('hitomi_ty', 'pos', -0.006, 0.006, 0.0),
    ('mayu_tx', 'pos', -0.010, 0.010, 0.0), ('mayu_py', 'pos', -0.018, 0.012, -0.0082),
    ('mouth_py', 'pos', -0.016, 0.010, -0.009), ('mouth_pz', 'pos', -0.010, 0.010, 0.0),
    ('nose_py', 'pos', -0.016, 0.008, -0.011), ('nose_pz', 'pos', -0.010, 0.016, 0.0),
    ('ear_py', 'pos', -0.022, 0.008, -0.0117), ('ear_pz', 'pos', -0.016, 0.016, 0.0),
    ('ear_sx', 'scale', 0.82, 1.20, 1.0), ('ear_sy', 'scale', 0.82, 1.20, 0.937), ('ear_sz', 'scale', 0.82, 1.20, 1.0),
    ('chin_py', 'pos', -0.012, 0.012, 0.0),
    # mid/lower face lateral expanders (native cheek/chin bones, pure ABMX scale)
    ('cheekup_sx', 'scale', 0.80, 1.45, 1.0), ('cheekup2_sx', 'scale', 0.80, 1.45, 1.0), ('cheeklow_sx', 'scale', 0.80, 1.45, 1.0),
    ('facelow_sx', 'scale', 0.80, 1.45, 1.0), ('chin_sx', 'scale', 0.80, 1.45, 1.0), ('chinlow_sx', 'scale', 0.80, 1.45, 1.0),
    ('chinbase_sx', 'scale', 0.80, 1.45, 1.0), ('chintip_sx', 'scale', 0.80, 1.45, 1.0),
    ('cheekup_sz', 'scale', 0.82, 1.25, 1.0), ('chin_sz', 'scale', 0.82, 1.25, 1.0),
]
AB_NAMES = [s[0] for s in ABMX_SPEC]; AB_LO = np.array([s[2] for s in ABMX_SPEC], float); AB_HI = np.array([s[3] for s in ABMX_SPEC], float)
AB_INIT = np.array([s[4] for s in ABMX_SPEC], float); AB_KIND = [s[1] for s in ABMX_SPEC]

SCALE_BONES = {
    'cf_J_CheekUp_s_L': ['cheekup_sx', 'cheekup_sz'], 'cf_J_CheekUp_s_R': ['cheekup_sx', 'cheekup_sz'],
    'cf_J_CheekUp2_L': ['cheekup2_sx'], 'cf_J_CheekUp2_R': ['cheekup2_sx'],
    'cf_J_CheekLow_s_L': ['cheeklow_sx'], 'cf_J_CheekLow_s_R': ['cheeklow_sx'],
    'cf_J_FaceLow_sx': ['facelow_sx'], 'cf_J_Chin_s': ['chin_sx', 'chin_sz'], 'cf_J_ChinLow': ['chinlow_sx'],
    'cf_J_Chin_Base': ['chinbase_sx'], 'cf_J_ChinTip_Base': ['chintip_sx'],
}

def eval_bones_v13(vals, abv):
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
        elif bn in SCALE_BONES:
            for key in SCALE_BONES[bn]:
                if key.endswith('_sx'): s = s * np.array([ab[key], 1.0, 1.0])
                elif key.endswith('_sz'): s = s * np.array([1.0, 1.0, ab[key]])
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
    w = eval_bones_v13(vals, abv)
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
def loss_fn(vals, abv):
    m = measure(vals, abv); l = 0.0
    l += 3.0 * ((m['y_crown'] - T['y_crown'])) ** 2
    l += 3.0 * ((m['y_chin'] - T['y_chin'])) ** 2
    l += 1.6 * float(np.mean((m['sil'] - SIL_T) ** 2)) * 14.0
    l += 1.0 * float(np.mean((m['ear'] - EAR_T) ** 2)) * 8.0
    l += 1.5 * ((m['ear_top'] - T['ear_y_bounds'][0])) ** 2
    l += 1.5 * ((m['ear_bot'] - T['ear_y_bounds'][1])) ** 2
    l += 1.5 * ((m['ear_dx_out'] - T['ear_dx_out_max'])) ** 2
    l += 2.0 * float(np.mean((m['eye_yt'] - EYE_YT_T) ** 2)) * 12.0
    l += 2.0 * float(np.mean((m['eye_yb'] - EYE_YB_T) ** 2)) * 12.0
    l += 1.0 * ((m['eye_top'] - T['eye_top'])) ** 2
    l += 1.0 * ((m['eye_bot'] - T['eye_bot'])) ** 2
    l += 1.2 * ((m['x_eye_in'] - T['eye_in'])) ** 2
    l += 1.2 * ((m['x_eye_out'] - T['eye_out'])) ** 2
    l += 1.5 * ((m['iris_cx'] - T['iris_cx_dx'])) ** 2
    l += 1.5 * ((m['iris_cy'] - T['iris_cy'])) ** 2
    l += 1.0 * float(np.mean((m['brow_c'] - BROW_C_T) ** 2)) * 9.0
    l += 1.5 * float(np.mean((m['mouth_y'] - MOUTH_T) ** 2)) * 6.0
    l += 1.5 * ((m['mouth_w'] - T['w_mouth'])) ** 2
    l += 1.0 * ((m['y_nose'] - T['y_nose'])) ** 2
    l += 1.6 * float(np.mean(((m['side_yf'] - SIDE_YF_T) * 1000.0) ** 2)) * 6.0
    l += 1.5 * ((m['nose_y_m'] - SLM['nose_y_m']) * 1000.0) ** 2
    l += 1.0 * ((m['eye_y_front'] - SLM['eye_y_front_m']) * 1000.0) ** 2
    l += 1.0 * ((m['brow_y_front'] - SLM['brow_y_front_m']) * 1000.0) ** 2
    l += 1.0 * ((m['mouth_y_front'] - SLM['mouth_y_front_m']) * 1000.0) ** 2
    l += 0.8 * ((m['ear_y_front'] - SLM['ear_y_front_m']) * 1000.0) ** 2
    l += 0.8 * ((m['ear_y_back'] - SLM['ear_y_back_m']) * 1000.0) ** 2
    l += float(np.sum((vals - 0.5) ** 2)) * 0.25
    l += float(np.sum((np.where([k=='scale' for k in AB_KIND], abv - 1.0, 0.0)) ** 2)) * 6.0
    l += float(np.sum((np.where([k=='pos' for k in AB_KIND], abv * 1000.0, 0.0)) ** 2)) * 0.15
    return l, m

def ab_step(k, s):
    if k == 'scale': return 0.06 if s >= 0.1 else (0.03 if s >= 0.05 else (0.015 if s >= 0.02 else (0.006 if s >= 0.01 else 0.003)))
    if k == 'rot':   return 2.0 if s >= 0.1 else (1.0 if s >= 0.05 else (0.5 if s >= 0.02 else (0.2 if s >= 0.01 else 0.1)))
    return 0.005 if s >= 0.1 else (0.0025 if s >= 0.05 else (0.0012 if s >= 0.02 else (0.0005 if s >= 0.01 else 0.0002)))

best_vals = np.full(52, 0.5); best_abv = AB_INIT.copy()
best_loss, m0 = loss_fn(best_vals, best_abv)
print(f'[2/5] initial loss={best_loss:.1f} (crown={m0["y_crown"]:.1f} silmean={np.mean(np.abs(m0["sil"]-SIL_T)):.2f})')

for si_step in [0.16, 0.08, 0.04, 0.02, 0.01, 0.005]:
    # ABMX
    for ai in range(len(AB_NAMES)):
        cur = best_abv[ai]; bv = cur; bl = best_loss; k = AB_KIND[ai]; step = ab_step(k, si_step)
        lo, hi = AB_LO[ai], AB_HI[ai]
        for d in (-step, +step):
            cand = max(lo, min(hi, cur + d))
            if abs(cand - cur) < 1e-9: continue
            best_abv[ai] = cand
            l, _ = loss_fn(best_vals, best_abv)
            if l < bl - 1e-6: bl = l; bv = cand
        best_abv[ai] = bv
        if bv != cur: best_loss = bl
    for si in range(52):
        cur = best_vals[si]; bv = cur; bl = best_loss
        lo = 0.42 if si == 33 else (0.08 if si == 34 else 0.0)
        hi = 0.68 if si == 33 else (0.80 if si == 34 else 1.0)
        for d in (-si_step, +si_step):
            cand = max(lo, min(hi, cur + d))
            if abs(cand - cur) < 1e-6: continue
            best_vals[si] = cand
            l, _ = loss_fn(best_vals, best_abv)
            if l < bl - 1e-6: bl = l; bv = cand
        best_vals[si] = bv
        if bv != cur: best_loss = bl
    _, mm = loss_fn(best_vals, best_abv)
    print(f'  step {si_step:5.3f}: loss={best_loss:9.1f} crown={mm["y_crown"]:.1f} silmean={np.mean(np.abs(mm["sil"]-SIL_T)):.2f}px sidemean={np.mean(np.abs(mm["side_yf"]-SIDE_YF_T))*1000:.2f}mm t={time.time()-t0:.1f}s')

mf = measure(best_vals, best_abv)
print('\n=== v13 metrics ===')
print('  crown %.2f (diff %+.2f)  chin %.2f (diff %+.2f)' % (mf['y_crown'], mf['y_crown']-T['y_crown'], mf['y_chin'], mf['y_chin']-T['y_chin']))
print('  silhouette: mean=%.2fpx median=%.2fpx max=%.2fpx' % (np.mean(np.abs(mf['sil']-SIL_T)), np.median(np.abs(mf['sil']-SIL_T)), np.max(np.abs(mf['sil']-SIL_T))))
print('  ear outer : mean=%.2fpx max=%.2fpx  ear_top diff=%+.2f ear_bot diff=%+.2f ear_dx diff=%+.2f' % (np.mean(np.abs(mf['ear']-EAR_T)), np.max(np.abs(mf['ear']-EAR_T)), mf['ear_top']-T['ear_y_bounds'][0], mf['ear_bot']-T['ear_y_bounds'][1], mf['ear_dx_out']-T['ear_dx_out_max']))
print('  eye yt=%.2fpx yb=%.2fpx | eye_top diff=%+.2f eye_bot diff=%+.2f eye_in diff=%+.2f eye_out diff=%+.2f' % (np.mean(np.abs(mf['eye_yt']-EYE_YT_T)), np.mean(np.abs(mf['eye_yb']-EYE_YB_T)), mf['eye_top']-T['eye_top'], mf['eye_bot']-T['eye_bot'], mf['x_eye_in']-T['eye_in'], mf['x_eye_out']-T['eye_out']))
print('  iris cx diff=%+.2f cy diff=%+.2f | brow mean=%.2fpx y_brow diff=%+.2f' % (mf['iris_cx']-T['iris_cx_dx'], mf['iris_cy']-T['iris_cy'], np.mean(np.abs(mf['brow_c']-BROW_C_T)), mf['y_brow']-T['y_brow']))
print('  mouth mean=%.2fpx w diff=%+.2f | nose y diff=%+.2f' % (np.mean(np.abs(mf['mouth_y']-MOUTH_T)), mf['mouth_w']-T['w_mouth'], mf['y_nose']-T['y_nose']))
print('  side front: mean=%.2fmm max=%.2fmm | landmarks mm nose=%+.2f eye=%+.2f brow=%+.2f mouth=%+.2f ear_f=%+.2f ear_b=%+.2f' % (np.mean(np.abs(mf['side_yf']-SIDE_YF_T))*1000, np.max(np.abs(mf['side_yf']-SIDE_YF_T))*1000, (mf['nose_y_m']-SLM['nose_y_m'])*1000, (mf['eye_y_front']-SLM['eye_y_front_m'])*1000, (mf['brow_y_front']-SLM['brow_y_front_m'])*1000, (mf['mouth_y_front']-SLM['mouth_y_front_m'])*1000, (mf['ear_y_front']-SLM['ear_y_front_m'])*1000, (mf['ear_y_back']-SLM['ear_y_back_m'])*1000))
print('  ABMX:', {n: round(float(best_abv[i]),5) for i,n in enumerate(AB_NAMES)})
print('  sliders:', [round(float(v),4) for v in best_vals])

print('[3/5] exporting npz + json ...')
w_final = eval_bones_v13(best_vals, best_abv)
save_dict = {}; sk_summary = {}
for bl_nm, npz_nm, smr_nm in rig.mesh_map:
    v_bl, M_rot = rig.deform_mesh_blender(bl_nm, w_final, return_skin_mats=True)
    save_dict[f'{bl_nm}__verts'] = v_bl.astype(np.float32)
    d = rig.meshes[bl_nm]['npz']
    if 'shape_names' in d:
        snames = [str(s) for s in d['shape_names']]
        save_dict[f'{bl_nm}__shape_names'] = np.array(snames); sk_summary[bl_nm] = len(snames)
        for ki in range(len(snames)):
            idxs = d[f'sk_idx_{ki}'].astype(np.int32); dels_u = d[f'sk_del_{ki}'].astype(np.float64)
            dels_def_u = np.einsum('nij,nj->ni', M_rot[idxs], dels_u)
            dels_bl = np.column_stack([-dels_def_u[:, 0], -dels_def_u[:, 2], dels_def_u[:, 1]])
            save_dict[f'{bl_nm}__sk_idx_{ki}'] = idxs; save_dict[f'{bl_nm}__sk_del_{ki}'] = dels_bl.astype(np.float32)
    else: sk_summary[bl_nm] = 0
vh_f = save_dict['o_head__verts'].astype(np.float64)
neck_drift_mm = float(np.linalg.norm(vh_f[neck_hard_idx] - v_head_raw[neck_hard_idx], axis=1).max() * 1000.0) if len(neck_hard_idx) else 0.0
print('  neck drift mm: %.4f (%d verts)' % (neck_drift_mm, len(neck_hard_idx)))
np.savez_compressed(OUT_MESH_NPZ, **save_dict)

def abmx_cfg_out():
    g = {n: float(best_abv[i]) for i, n in enumerate(AB_NAMES)}
    def sc3(sx, sy, sz): return [round(sx, 5), round(sy, 5), round(sz, 5)]
    def p3(x, y, z): return [round(x, 5), round(y, 5), round(z, 5)]
    out = {
        'cf_J_FaceBase': {'scale': sc3(g['face_sx'], g['face_sy'], g['face_sz']), 'pos': p3(0, g['face_py'], g['face_pz']), 'rot_x_deg': round(g['face_pitch'], 3), 'length': 1.0},
        'cf_J_FaceUp_ty': {'scale': sc3(g['up_sx'], g['up_sy'], g['up_sz']), 'pos': p3(0, g['up_py'], g['up_pz']), 'length': 1.0},
        'cf_J_FaceUp_tz': {'scale': sc3(g['uptz_sx'], 1.0, 1.0), 'pos': [0, 0, 0], 'length': 1.0},
        'cf_J_Eye_tz': {'scale': [1, 1, 1], 'pos': p3(0, g['eyetz_py'], g['eyetz_pz']), 'length': 1.0},
        'cf_J_Eye_rz_L': {'scale': sc3(g['eye_sx'], g['eye_sy'], 1.0), 'pos': p3(-g['eye_tx'], g['eye_ty'], g['eye_tz']), 'length': 1.0},
        'cf_J_Eye_rz_R': {'scale': sc3(g['eye_sx'], g['eye_sy'], 1.0), 'pos': p3(+g['eye_tx'], g['eye_ty'], g['eye_tz']), 'length': 1.0},
        'cf_J_hitomi_tx_L': {'scale': [1, 1, 1], 'pos': p3(+g['hitomi_tx'], g['hitomi_ty'], 0), 'length': 1.0},
        'cf_J_hitomi_tx_R': {'scale': [1, 1, 1], 'pos': p3(-g['hitomi_tx'], g['hitomi_ty'], 0), 'length': 1.0},
        'cf_J_Mayu_L': {'scale': [1, 1, 1], 'pos': p3(+g['mayu_tx'], g['mayu_py'], 0), 'length': 1.0},
        'cf_J_Mayu_R': {'scale': [1, 1, 1], 'pos': p3(-g['mayu_tx'], g['mayu_py'], 0), 'length': 1.0},
        'cf_J_MouthBase_ty': {'scale': [1, 1, 1], 'pos': p3(0, g['mouth_py'], g['mouth_pz']), 'length': 1.0},
        'cf_J_NoseBase_rx': {'scale': [1, 1, 1], 'pos': p3(0, g['nose_py'], g['nose_pz']), 'length': 1.0},
        'cf_J_EarBase_ry_L': {'scale': sc3(g['ear_sx'], g['ear_sy'], g['ear_sz']), 'pos': p3(0, g['ear_py'], g['ear_pz']), 'length': 1.0},
        'cf_J_EarBase_ry_R': {'scale': sc3(g['ear_sx'], g['ear_sy'], g['ear_sz']), 'pos': p3(0, g['ear_py'], g['ear_pz']), 'length': 1.0},
        'cf_J_Chin_Base': {'scale': sc3(g['chinbase_sx'], 1, 1), 'pos': p3(0, g['chin_py'], 0), 'length': 1.0},
        'cf_J_CheekUp_s_L': {'scale': sc3(g['cheekup_sx'], 1, g['cheekup_sz']), 'pos': [0, 0, 0], 'length': 1.0},
        'cf_J_CheekUp_s_R': {'scale': sc3(g['cheekup_sx'], 1, g['cheekup_sz']), 'pos': [0, 0, 0], 'length': 1.0},
        'cf_J_CheekUp2_L': {'scale': sc3(g['cheekup2_sx'], 1, 1), 'pos': [0, 0, 0], 'length': 1.0},
        'cf_J_CheekUp2_R': {'scale': sc3(g['cheekup2_sx'], 1, 1), 'pos': [0, 0, 0], 'length': 1.0},
        'cf_J_CheekLow_s_L': {'scale': sc3(g['cheeklow_sx'], 1, 1), 'pos': [0, 0, 0], 'length': 1.0},
        'cf_J_CheekLow_s_R': {'scale': sc3(g['cheeklow_sx'], 1, 1), 'pos': [0, 0, 0], 'length': 1.0},
        'cf_J_FaceLow_sx': {'scale': sc3(g['facelow_sx'], 1, 1), 'pos': [0, 0, 0], 'length': 1.0},
        'cf_J_Chin_s': {'scale': sc3(g['chin_sx'], 1, g['chin_sz']), 'pos': [0, 0, 0], 'length': 1.0},
        'cf_J_ChinLow': {'scale': sc3(g['chinlow_sx'], 1, 1), 'pos': [0, 0, 0], 'length': 1.0},
        'cf_J_ChinTip_Base': {'scale': sc3(g['chintip_sx'], 1, 1), 'pos': [0, 0, 0], 'length': 1.0},
    }
    return out

params_out = {
    'version': 'v13_pure_kks_sliders_and_kkabmx_bones_zero_vertex_warp',
    'zero_vertex_warp': True, 'full_body_untouched': True,
    'faceValues': [round(float(x), 4) for x in best_vals],
    'named_faceValues': [{'index': i, 'label': rig.face_labels[i], 'value': round(float(best_vals[i]), 4)} for i in range(52)],
    'abmx': abmx_cfg_out(),
    'abmx_vec': [round(float(x), 6) for x in best_abv], 'abmx_names': AB_NAMES,
    'bald_overlay_camera': {
        'ppm_orig': round(PPM_ORIG, 4), 'crop_box': CROP_BOX,
        'ortho_scale_m': round(ORTHO_SCALE, 6), 'center_x_m': round(X_OFFSET_CROP_M, 6),
        'center_z_m': round(Z_AT_CROP_CY, 6), 'ref_xc_orig': round(REF_XC, 3), 'crop_cy_orig': round(CROP_CY_ORIG, 3),
    },
    'side_overlay_camera': SIDE['side_overlay_camera'],
    'metrics': {
        'front_sil_mean_err_px': round(float(np.mean(np.abs(mf['sil']-SIL_T))), 2),
        'front_sil_max_err_px': round(float(np.max(np.abs(mf['sil']-SIL_T))), 2),
        'ear_outer_mean_err_px': round(float(np.mean(np.abs(mf['ear']-EAR_T))), 2),
        'eye_yt_mean_err_px': round(float(np.mean(np.abs(mf['eye_yt']-EYE_YT_T))), 2),
        'eye_yb_mean_err_px': round(float(np.mean(np.abs(mf['eye_yb']-EYE_YB_T))), 2),
        'brow_mean_err_px': round(float(np.mean(np.abs(mf['brow_c']-BROW_C_T))), 2),
        'mouth_mean_err_px': round(float(np.mean(np.abs(mf['mouth_y']-MOUTH_T))), 2),
        'side_front_mean_err_mm': round(float(np.mean(np.abs(mf['side_yf']-SIDE_YF_T))*1000), 2),
        'side_front_max_err_mm': round(float(np.max(np.abs(mf['side_yf']-SIDE_YF_T))*1000), 2),
        'y_crown_diff_px': round(float(mf['y_crown']-T['y_crown']), 2),
        'y_chin_diff_px': round(float(mf['y_chin']-T['y_chin']), 2),
        'ear_top_diff_px': round(float(mf['ear_top']-T['ear_y_bounds'][0]), 2),
        'ear_bot_diff_px': round(float(mf['ear_bot']-T['ear_y_bounds'][1]), 2),
        'iris_cx_diff_px': round(float(mf['iris_cx']-T['iris_cx_dx']), 2),
        'iris_cy_diff_px': round(float(mf['iris_cy']-T['iris_cy']), 2),
        'neck_seam_max_drift_mm': round(neck_drift_mm, 4),
    },
    'shape_keys_preserved': sk_summary,
    'elapsed_sec': round(time.time()-t0, 2),
}
with open(OUT_PARAMS, 'w', encoding='utf-8') as f: json.dump(params_out, f, ensure_ascii=False, indent=2)
print('Saved', OUT_MESH_NPZ, OUT_PARAMS, 'in %.1fs' % (time.time()-t0))
