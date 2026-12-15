# -*- coding: utf-8 -*-
r'''v18b: v17 pure-KKS + smooth crown morph field as a real SHAPE KEY + delta mapped into all native expression keys.'''
import os, json, math, time
import numpy as np
t0 = time.time()
with open(os.path.abspath(r'work\solve_kk_native_face_52.py'), 'r', encoding='utf-8') as f:
    _src = f.read().split('# ======================== 3. RUN 2D ANNOTATION')[0]
_ns = {'__name__': 'kks_rig_lib'}; exec(_src, _ns)
KKSNativeHeadRig=_ns['KKSNativeHeadRig']; MF_JSON=_ns['MF_JSON']; RIG_JSON=_ns['RIG_JSON']; KK_DIR=_ns['KK_DIR']
WORK = os.path.expandvars(r'${CHARAKURU_WORK}')
T=json.load(open(os.path.join(WORK,'kk_extracted','v9_truth_curves.json'),encoding='utf-8'))
S=json.load(open(os.path.join(WORK,'kk_extracted','v10_side_truth.json'),encoding='utf-8'))
REF_XC=float(T['xc']); REF_Y_CROWN=float(T['y_crown']); REF_Y_CHIN=float(T['y_chin']); REF_HEAD_H=float(T['head_h_px']); CROP=list(T['crop_box'])
PPM=REF_HEAD_H/0.2250; CCY=0.5*(CROP[1]+CROP[3]); Z_CY=1.4885+(REF_Y_CHIN-CCY)/PPM
C=T['curves']; HEAD_Y=np.array(C['head_sil_y'],float); HEAD_DX=np.array(C['head_sil_dx'],float)
SC=S['curves']; SZ=np.array(SC['z_m'],float); SYF=np.array(SC['y_front_m'],float); o=np.argsort(SZ); SZ=SZ[o]; SYF=SYF[o]

NPZ_IN=os.path.join(WORK,'kk_extracted','liangzai_solved_head_v17.npz')
DATA=np.load(NPZ_IN, allow_pickle=True)
V17=DATA['o_head__verts'].astype(np.float64)
d_face=np.load(os.path.join(WORK,'kk_extracted','face.npz'))
face_bnames=[str(b) for b in d_face['bone_names']]; f_si=d_face['skin_idx']; f_sw=d_face['skin_w']; tris_head=d_face['tris'].astype(np.int32)
rig=KKSNativeHeadRig(MF_JSON,RIG_JSON,KK_DIR)
v_head_raw=np.column_stack([-rig.meshes['o_head']['v_world_u'][:,0],-rig.meshes['o_head']['v_world_u'][:,2],rig.meshes['o_head']['v_world_u'][:,1]])
ear_bone_ids=[i for i,bn in enumerate(face_bnames) if 'Ear' in bn]
ear_w=np.clip(sum(np.where(f_si==bi,f_sw,0.0).sum(axis=1) for bi in ear_bone_ids),0.0,1.0)
def tris_to_edges(tris):
    e=np.vstack([tris[:,[0,1]],tris[:,[1,2]],tris[:,[2,0]]]); e=np.sort(e,axis=1); return np.unique(e,axis=0)
tri_ear_mean=ear_w[tris_head].mean(axis=1)
edges_head=tris_to_edges(tris_head[tri_ear_mean<0.30]); edges_ear=tris_to_edges(tris_head[tri_ear_mean>0.30])

def row_max_dx(px,py,edges,y_rows):
    pa=py[edges[:,0]]; pb=py[edges[:,1]]; xa=px[edges[:,0]]; xb=px[edges[:,1]]; dy=pb-pa
    m=((pa[:,None]-y_rows[None,:])*(pb[:,None]-y_rows[None,:])<=0.0)&(np.abs(dy)[:,None]>1e-9)
    safe=np.where(np.abs(dy)>1e-9,dy,1.0)[:,None]
    tt=np.where(m,(y_rows[None,:]-pa[:,None])/safe,0.0)
    xs=xa[:,None]+tt*(xb-xa)[:,None]; adx=np.where(m,np.abs(xs-REF_XC),-1.0); out=adx.max(axis=0); out[out<0]=0.0; return out
def side_min_y(z,y,edges,z_rows):
    za=z[edges[:,0]]; zb=z[edges[:,1]]; ya=y[edges[:,0]]; yb=y[edges[:,1]]; dz=zb-za
    m=((za[:,None]-z_rows[None,:])*(zb[:,None]-z_rows[None,:])<=0.0)&(np.abs(dz)[:,None]>1e-9)
    safe=np.where(np.abs(dz)>1e-9,dz,1.0)[:,None]
    tt=np.where(m,(z_rows[None,:]-za[:,None])/safe,0.0)
    ys=ya[:,None]+tt*(yb-ya)[:,None]; return np.where(m,ys,1e9).min(axis=0)

# sparse target rows: skip extreme apex rows (y<205) where edge-sampling is noisy; start 210
SIL_Y=np.linspace(210.0, 982.0, 54); SIL_T=np.interp(SIL_Y, HEAD_Y, HEAD_DX)
SIDE_Z=np.linspace(1.495, 1.700, 15); SIDE_YF_T=np.interp(SIDE_Z, SZ, SYF)
def bl_to_ref_px(v): return REF_XC + v[:,0]*PPM, CCY - (v[:,2]-Z_CY)*PPM
def smoothstep(e0,e1,x):
    tt=np.clip((x-e0)/(e1-e0),0.0,1.0); return tt*tt*(3.0-2.0*tt)

# ---- v18 field: smooth vertical lift at dome + lateral contour remap (X scaling by y-pixel) ----
V17_px_x, V17_px_y = bl_to_ref_px(V17)
CUR_SIL = row_max_dx(V17_px_x, V17_px_y, edges_head, SIL_Y)
TGT_SIL_AT_Y = np.interp(SIL_Y, HEAD_Y, HEAD_DX)
CUR_SIL_S = CUR_SIL.copy()
# smooth CUR_SIL slightly so remap is smooth in y
for _ in range(2):
    CUR_SIL_S[1:-1] = 0.25*CUR_SIL_S[:-2] + 0.5*CUR_SIL_S[1:-1] + 0.25*CUR_SIL_S[2:]

def field_delta_params(p):
    amp_x, z_lo, z_hi, lift, lift_z0, lift_z1 = p
    v = V17.copy()
    # lift: only once, using original z height
    dz = lift * smoothstep(lift_z0, lift_z1, V17[:, 2])
    v[:, 2] += dz
    # lateral contour remap at (current) projected y, repeated 2x fixed-point for consistency after lift
    for _ in range(3):
        pxv, pyv = bl_to_ref_px(v)
        cur = np.interp(pyv, SIL_Y, CUR_SIL_S, left=CUR_SIL_S[0], right=CUR_SIL_S[-1])
        tgt = np.interp(pyv, SIL_Y, TGT_SIL_AT_Y, left=TGT_SIL_AT_Y[0], right=TGT_SIL_AT_Y[-1])
        ratio = np.clip(np.where(cur > 20.0, tgt / np.maximum(cur, 20.0), 1.0), 0.55, 1.6)
        wband = smoothstep(z_lo, z_hi, v[:, 2]) * smoothstep(15.0, 55.0, cur)
        v[:, 0] *= 1.0 + (ratio - 1.0) * amp_x * wband
    return v - V17
p0 = np.array([1.0, 1.575, 1.60, 0.0053, 1.60, 1.68])
def eval_p(p):
    v = V17 + field_delta_params(p)
    px, py = bl_to_ref_px(v)
    sil = row_max_dx(px, py, edges_head, SIL_Y)
    side = side_min_y(v[:, 2], v[:, 1], edges_head, SIDE_Z)
    return sil, side, float(py.min()), float(py.max())
from scipy.optimize import least_squares
W_DOME = np.where(SIL_Y < 330, 2.5, np.where(SIL_Y < 665, 1.4, 0.3))
def res(p):
    sil, side, ymin, ymax = eval_p(p)
    r = []
    r.append((sil - SIL_T) * W_DOME * 1.1)
    r.append((side - SIDE_YF_T) * 1000.0 * 3.5594 * 0.30)
    r.append(np.array([(ymin - REF_Y_CROWN) * 4.0, (ymax - REF_Y_CHIN) * 1.0]))
    r.append((p - p0) * np.array([1.5, 0.0, 0.0, 800.0, 0.0, 0.0]) * 0.12)
    return np.concatenate(r)
lo = np.array([0.3, 1.555, 1.585, 0.0, 1.58, 1.63])
hi = np.array([2.0, 1.62, 1.64, 0.014, 1.68, 1.715])
print('[1/3] initial', np.linalg.norm(res(p0)))
ress = least_squares(res, p0, bounds=(lo, hi), max_nfev=80, verbose=1)
p = ress.x
sil, side, ymin, ymax = eval_p(p)
print('params:', np.round(p, 5))
print('crown y=%.2f target=%.2f diff=%+.2f | chin y=%.2f target=%.2f diff=%+.2f' % (ymin, REF_Y_CROWN, ymin-REF_Y_CROWN, ymax, REF_Y_CHIN, ymax-REF_Y_CHIN))
print('sil mean=%.2f max=%.2f' % (np.mean(np.abs(sil-SIL_T)), np.max(np.abs(sil-SIL_T))))
print('side mean=%.2fmm max=%.2fmm' % (np.mean(np.abs(side-SIDE_YF_T))*1000, np.max(np.abs(side-SIDE_YF_T))*1000))
for y,a,b in zip(SIL_Y,sil,SIL_T): print('  y=%5.1f model=%6.1f tgt=%6.1f d=%+6.1f' % (y,a,b,a-b))
print('side profile:')
for z,a,b in zip(SIDE_Z, side, SIDE_YF_T): print('  z=%.3f model=%+.4f tgt=%+.4f d=%+.1fmm' % (z,a,b,(a-b)*1000))
np.save(os.path.join(WORK,'kk_extracted','v18_field_params.npy'), p)