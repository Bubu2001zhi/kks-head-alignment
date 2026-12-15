# -*- coding: utf-8 -*-
r'''v19: smooth spline crown field. Lateral amplitude A(z) * gate(|x|,z) + vertical lift H(z), fitted to front+side curves.'''
import os, json, time
import numpy as np
from scipy.optimize import least_squares
t0=time.time()
WORK = os.path.expandvars(r'${CHARAKURU_WORK}')
T=json.load(open(os.path.join(WORK,'kk_extracted','v9_truth_curves.json'),encoding='utf-8'))
S=json.load(open(os.path.join(WORK,'kk_extracted','v10_side_truth.json'),encoding='utf-8'))
REF_XC=float(T['xc']); REF_Y_CROWN=float(T['y_crown']); REF_Y_CHIN=float(T['y_chin']); REF_HEAD_H=float(T['head_h_px']); CROP=list(T['crop_box'])
PPM=REF_HEAD_H/0.2250; CCY=0.5*(CROP[1]+CROP[3]); Z_CY=1.4885+(REF_Y_CHIN-CCY)/PPM
C=T['curves']; HEAD_Y=np.array(C['head_sil_y'],float); HEAD_DX=np.array(C['head_sil_dx'],float)
SC=S['curves']; SZ=np.array(SC['z_m'],float); SYF=np.array(SC['y_front_m'],float); o=np.argsort(SZ); SZ=SZ[o]; SYF=SYF[o]
D=np.load(os.path.join(WORK,'kk_extracted','liangzai_solved_head_v17.npz'), allow_pickle=True)
V=D['o_head__verts'].astype(np.float64)
d_face=np.load(os.path.join(WORK,'kk_extracted','face.npz'))
bn=[str(b) for b in d_face['bone_names']]; si=d_face['skin_idx']; sw=d_face['skin_w']; tris=d_face['tris'].astype(np.int32)
def tris_to_edges(t):
    e=np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]); e=np.sort(e,axis=1); return np.unique(e,axis=0)
ear_ids=[i for i,b in enumerate(bn) if 'Ear' in b]
ew=np.clip(sum(np.where(si==bi,sw,0.0).sum(axis=1) for bi in ear_ids),0,1)
edges_head=tris_to_edges(tris[ew[tris].mean(axis=1)<0.30])
edges_ear=tris_to_edges(tris[ew[tris].mean(axis=1)>=0.30])

SIL_Y=np.linspace(190.0, 700.0, 56); SIL_T=np.interp(SIL_Y, HEAD_Y, HEAD_DX)
SIDE_Z=np.linspace(1.60, 1.705, 12); SIDE_YF_T=np.interp(SIDE_Z, SZ, SYF)
def to_px(v): return REF_XC+v[:,0]*PPM, CCY-(v[:,2]-Z_CY)*PPM
def row_dx(px,py,edges,rows):
    pa=py[edges[:,0]]; pb=py[edges[:,1]]; xa=px[edges[:,0]]; xb=px[edges[:,1]]; dy=pb-pa
    m=((pa[:,None]-rows[None,:])*(pb[:,None]-rows[None,:])<=0.0)&(np.abs(dy)[:,None]>1e-9)
    t=np.where(m,(rows[None,:]-pa[:,None])/np.where(np.abs(dy)>1e-9,dy,1.0)[:,None],0.0)
    xs=xa[:,None]+t*(xb-xa)[:,None]; a=np.where(m,np.abs(xs-REF_XC),-1.0); out=a.max(0); out[out<0]=0; return out
def side_min_y(z,y,edges,rows):
    za=z[edges[:,0]]; zb=z[edges[:,1]]; ya=y[edges[:,0]]; yb=y[edges[:,1]]; dz=zb-za
    m=((za[:,None]-rows[None,:])*(zb[:,None]-rows[None,:])<=0.0)&(np.abs(dz)[:,None]>1e-9)
    t=np.where(m,(rows[None,:]-za[:,None])/np.where(np.abs(dz)>1e-9,dz,1.0)[:,None],0.0)
    ys=ya[:,None]+t*(yb-ya)[:,None]; return np.where(m,ys,1e9).min(0)

ZKN=np.array([1.58,1.60,1.62,1.635,1.65,1.665,1.68,1.695,1.71])   # 9 knots -> diff2 len 7
HKN=np.array([1.60,1.64,1.67,1.69,1.705,1.715])                  # knots for vertical lift
def smoothstep(a,b,x):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def field_apply(V0, p):
    a=p[:len(ZKN)]; h=p[len(ZKN):]
    x=V0[:,0]; y=V0[:,1]; z=V0[:,2]; ax=np.abs(x)
    Az=np.interp(z, ZKN, a)
    Hz=np.interp(z, HKN, h)
    # lateral gate: for z<1.635 only the outer temple (|x|>0.080); opens to all |x| above z=1.67
    gx0 = np.interp(z, [1.58,1.635,1.66,1.68,1.72], [0.082,0.080,0.045,0.012,0.012])
    gx1 = gx0 + np.interp(z, [1.58,1.635,1.66,1.68,1.72], [0.010,0.010,0.030,0.025,0.025])
    gx = smoothstep(gx0, gx1, ax)
    dx = np.sign(x) * Az * gx
    dz = Hz
    return V0 + np.column_stack([dx, np.zeros_like(dx), dz])
def residuals(p):
    V1=field_apply(V,p); x,y=to_px(V1)
    sil=row_dx(x,y,edges_head,SIL_Y)
    side=side_min_y(V1[:,2],V1[:,1],edges_head,SIDE_Z)
    r=[]
    w=np.where(SIL_Y<330,2.2,np.where(SIL_Y<665,1.4,1.0))
    r.append((sil-SIL_T)*w*1.1)
    r.append((side-SIDE_YF_T)*1000.0*3.5594*0.45)
    r.append(np.array([(y.min()-REF_Y_CROWN)*4.0]))
    # smoothness regularizers
    a=p[:len(ZKN)]; h=p[len(ZKN):]
    r.append(np.diff(a,2)*np.array([2500,2500,2000,1500,1500,1500,1500])*0.3)
    r.append(np.diff(h,2)*np.array([2500,1500,1500,1500])*0.3)
    r.append(p* np.array([600]*len(ZKN)+[500]*len(HKN))*0.15)
    return np.concatenate(r)

p0=np.array([0.0,0.0015,0.0025,0.0025,0.0015,0.0008,0.0,-0.0008,0.0] + [0.0,0.0,0.001,0.003,0.0048,0.0053])
lo=np.array([-0.006]*len(ZKN) + [0.0]*len(HKN)); hi=np.array([0.006]*len(ZKN) + [0.012]*len(HKN))
print('init res', np.linalg.norm(residuals(p0)))
res=least_squares(residuals,p0,bounds=(lo,hi),max_nfev=60,verbose=1)
p=res.x; V1=field_apply(V,p); x,y=to_px(V1)
sil=row_dx(x,y,edges_head,SIL_Y); side=side_min_y(V1[:,2],V1[:,1],edges_head,SIDE_Z)
print('params a:', np.round(p[:len(ZKN)],5), ' h:', np.round(p[len(ZKN):],5))
print('crown y %.2f (target %.2f) | sil mean %.2f max %.2f | side mean %.2fmm' % (y.min(), REF_Y_CROWN, np.mean(np.abs(sil-SIL_T)), np.max(np.abs(sil-SIL_T)), np.mean(np.abs(side-SIDE_YF_T))*1000))
for yy,a,b in zip(SIL_Y[::2], sil[::2], SIL_T[::2]): print('  y=%5.1f m=%6.1f t=%6.1f d=%+6.1f' % (yy,a,b,a-b))
np.save(os.path.join(WORK,'kk_extracted','v19_field_params.npy'), p)