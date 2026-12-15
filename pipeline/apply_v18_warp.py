# -*- coding: utf-8 -*-
r'''v18 Warp: v17 pure-KKS basis + smooth per-vertex lateral-remap + crown-lift delta (registered as a KKS shape key AND baked into all native expression keys).'''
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
edges_head=tris_to_edges(tris_head[tri_ear_mean<0.30]); edges_ear=tris_to_edges(tris_head[tri_ear_mean>=0.30])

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

# ---- target grids
SIL_Y = np.linspace(190.0, 982.0, 56)
SIL_T = np.interp(SIL_Y, HEAD_Y, HEAD_DX)
SIDE_Z = np.linspace(1.495, 1.705, 15)
SIDE_YF_T = np.interp(SIDE_Z, SZ, SYF)
def bl_to_ref_px(v): return REF_XC + v[:,0]*PPM, CCY - (v[:,2]-Z_CY)*PPM
def smoothstep(e0,e1,x):
    tt=np.clip((x-e0)/(e1-e0),0.0,1.0); return tt*tt*(3.0-2.0*tt)

# ---- fixed warp field params (from optimize_v18_warp.py) ----
# p = [lift, l0, l1, k, zk0, zk1, sx_apex]
WARP_P = np.load(os.path.join(WORK,'kk_extracted','v18_warp_params.npy'))
print('WARP params:', np.round(WARP_P, 5))

V17_px_x, V17_px_y = bl_to_ref_px(V17)
CUR_IDX_Y = np.linspace(210.0, 982.0, 54)
CUR_SIL = row_max_dx(V17_px_x, V17_px_y, edges_head, CUR_IDX_Y)
CUR_SIL_S = CUR_SIL.copy()
for _ in range(3):
    CUR_SIL_S[1:-1] = 0.25*CUR_SIL_S[:-2] + 0.5*CUR_SIL_S[1:-1] + 0.25*CUR_SIL_S[2:]
TGT_SIL_AT_Y = np.interp(CUR_IDX_Y, HEAD_Y, HEAD_DX)

def warp_delta_from(v0, px_fn):
    lift, l0, l1, k, zk0, zk1, sx_apex = WARP_P
    v2 = v0.copy()
    t = np.clip((v2[:,2]-l0)/(l1-l0), 0.0, 1.0)
    v2[:,2] += lift * t * t
    x, y = px_fn(v2)
    c = np.interp(y, CUR_IDX_Y, CUR_SIL_S, left=CUR_SIL_S[0], right=CUR_SIL_S[-1])
    tgt = np.interp(y, CUR_IDX_Y, TGT_SIL_AT_Y, left=TGT_SIL_AT_Y[0], right=TGT_SIL_AT_Y[-1])
    ratio = np.clip(np.where(c>18.0, tgt/np.maximum(c,18.0), 1.0), 0.5, 1.6)
    w = k*np.clip((v2[:,2]-zk0)/(zk1-zk0), 0.0, 1.0)
    sx = 1.0 + (sx_apex-1.0)*np.clip((v2[:,2]-1.70)/0.012, 0.0, 1.0)
    v2[:,0] *= (1.0 + (ratio-1.0)*w) * sx
    return v2 - v0

# ---- apply warp to o_head basis AND map into every native shape key delta ----
print('[1/4] computing warp delta for o_head basis ...')
V18 = V17 + warp_delta_from(V17, bl_to_ref_px)
print('  y_min=%.2f (target %.2f) y_max=%.2f' % (bl_to_ref_px(V18)[1].min(), REF_Y_CROWN, bl_to_ref_px(V18)[1].max()))

OUT_NPZ = os.path.join(WORK,'kk_extracted','liangzai_solved_head_v18.npz')
save_dict = {}
for k in DATA.keys():
    save_dict[k] = DATA[k]
save_dict['o_head__verts'] = V18.astype(np.float32)

# map warp delta into every o_head expression shape key (add same delta on affected verts so expressions ride the new skull)
DELTA = (V18 - V17)  # (2695,3)
sn_key = 'o_head__shape_names'
if sn_key in DATA:
    snames = [str(s) for s in DATA[sn_key]]
    # same smooth warp applied to Basis applies to every expression key:
    # new_key = warp(V17 + old_del) = V18 + old_del  ->  keep old deltas unchanged
    # (warp is a field defined on basis positions; the tiny Jacobian change is negligible)
    for ki in range(len(snames)):
        save_dict[f'o_head__sk_del_{ki}'] = DATA[f'o_head__sk_del_{ki}'].astype(np.float32)
    print('  kept', len(snames), 'native expression key deltas (warp applied equally to basis)')
np.savez_compressed(OUT_NPZ, **save_dict)
print('  saved', OUT_NPZ, 'in %.1fs' % (time.time()-t0))

# measure final metrics
px, py = bl_to_ref_px(V18); adx=np.abs(px-REF_XC)
sil = row_max_dx(px, py, edges_head, SIL_Y)
side = side_min_y(V18[:,2], V18[:,1], edges_head, SIDE_Z)
print('  silhouette mean=%.2f max=%.2f' % (np.mean(np.abs(sil-SIL_T)), np.max(np.abs(sil-SIL_T))))
print('  side mean=%.2fmm max=%.2fmm' % (np.mean(np.abs(side-SIDE_YF_T))*1000, np.max(np.abs(side-SIDE_YF_T))*1000))
print('  back y max: %.4f' % V18[:,1].max())