# -*- coding: utf-8 -*-
import os
import numpy as np, os, json
from scipy.optimize import least_squares
WORK = os.path.expandvars(r'${CHARAKURU_WORK}')
T=json.load(open(os.path.join(WORK,'kk_extracted','v9_truth_curves.json'),encoding='utf-8'))
D=np.load(os.path.join(WORK,'kk_extracted','liangzai_solved_head_v17.npz'), allow_pickle=True)
V=D['o_head__verts'].astype(np.float64)
d_face=np.load(os.path.join(WORK,'kk_extracted','face.npz'))
bn=[str(b) for b in d_face['bone_names']]; f_si=d_face['skin_idx']; f_sw=d_face['skin_w']; tris=d_face['tris'].astype(np.int32)
C=T['curves']; HY=np.array(C['head_sil_y']); HD=np.array(C['head_sil_dx'])
SIL_Y=np.linspace(210, 982, 54); SIL_T=np.interp(SIL_Y, HY, HD)
REF_XC=float(T['xc']); PPM=float(T['head_h_px'])/0.2250; CCY=630.0; Z_CY=1.4885+(float(T['y_chin'])-630.0)/PPM
def tris_to_edges(t):
    e=np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]); e=np.sort(e,axis=1); return np.unique(e,axis=0)
ear_ids=[i for i,b in enumerate(bn) if 'Ear' in b]
ew=np.clip(sum(np.where(f_si==bi,f_sw,0.0).sum(axis=1) for bi in ear_ids),0,1)
edges=tris_to_edges(tris[ew[tris].mean(axis=1)<0.30])
def px(v): return REF_XC+v[:,0]*PPM, CCY-(v[:,2]-Z_CY)*PPM
def rowdx(v):
    x,y=px(v); pa=y[edges[:,0]]; pb=y[edges[:,1]]; xa=x[edges[:,0]]; xb=x[edges[:,1]]; dy=pb-pa
    m=((pa[:,None]-SIL_Y[None,:])*(pb[:,None]-SIL_Y[None,:])<=0.0)&(np.abs(dy)[:,None]>1e-9)
    t=np.where(m,(SIL_Y[None,:]-pa[:,None])/np.where(np.abs(dy)>1e-9,dy,1.0)[:,None],0.0)
    xs=xa[:,None]+t*(xb-xa)[:,None]; adx=np.where(m,np.abs(xs-REF_XC),-1.0); o=adx.max(0); o[o<0]=0; return o
CUR=rowdx(V)
# smooth CUR slightly
CURS=CUR.copy()
for _ in range(3): CURS[1:-1]=0.25*CURS[:-2]+0.5*CURS[1:-1]+0.25*CURS[2:]
def warp(v,p):
    # p=[lift, lift_floor, lift_top, k, zk0, zk1, sx_apex]
    lift, l0, l1, k, zk0, zk1, sx_apex = p
    v2=v.copy()
    t=np.clip((v2[:,2]-l0)/(l1-l0),0,1)
    v2[:,2] += lift * t*t
    x,y=px(v2)
    # lateral remap using CURRENT half-width of THIS y (compute per-vertex only for |x|>0.03 to avoid noisy center)
    c=np.interp(y, SIL_Y, CURS, left=CURS[0], right=CURS[-1])
    tgt=np.interp(y, SIL_Y, SIL_T, left=SIL_T[0], right=SIL_T[-1])
    ratio=np.clip(np.where(c>18.0, tgt/np.maximum(c,18.0), 1.0), 0.5, 1.6)
    w=k*np.clip((v2[:,2]-zk0)/(zk1-zk0),0,1)
    # apex: taper X to zero at exact top for smooth dome
    sx=1.0+(sx_apex-1.0)*np.clip((v2[:,2]-1.70)/0.012,0,1)
    v2[:,0] *= (1.0+(ratio-1.0)*w) * sx
    return v2-v
def res(p):
    v=V+warp(V,p); s=rowdx(v); x,y=px(v)
    r=np.concatenate([(s-SIL_T)*np.where(SIL_Y<665,1.2,0.4), [(y.min()-187.419)*4.0]])
    return r
p0=np.array([0.0055,1.64,1.705,1.0,1.56,1.62,1.0])
bnds=[(0.0,0.016),(1.55,1.70),(1.68,1.72),(0.2,1.6),(1.55,1.62),(1.58,1.68),(0.5,1.3)]
rr=least_squares(res,p0,bounds=([b[0] for b in bnds],[b[1] for b in bnds]),max_nfev=120)
p=rr.x; v=V+warp(V,p); s=rowdx(v); x,y=px(v)
print('cost',rr.cost,'p',np.round(p,4))
print('crown y', y.min(), 'target 187.4 | sil mean', np.mean(np.abs(s-SIL_T)), 'max', np.max(np.abs(s-SIL_T)))
for yy,a,b in zip(SIL_Y,s,SIL_T):
    if yy<680: print('  y=%5.1f m=%6.1f t=%6.1f d=%+6.1f' % (yy,a,b,a-b))
np.save(os.path.join(WORK,'kk_extracted','v18_warp_params.npy'), p)
