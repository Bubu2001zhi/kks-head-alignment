import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from project import *
O,A,S=load(DEMO);dg=C.evaluated_depsgraph_get();P=A.pose.bones;M=A.matrix_world
for f in [1,29,32,43,80,107]:
 S.frame_set(f);print('frame',f)
 for n in ['cf_j_hand_L','cf_j_leg03_L','cf_j_leg03_R','cf_j_hips','cf_j_thigh00_L','cf_j_thigh00_R','cf_j_forearm01_L','cf_j_index01_L','cf_j_spine02','cf_j_head']:
  p=P[n];ma=M@p.matrix;print(n,'loc',np.round(ma.translation*1000,1),'rX,Y,Z',np.round(np.array(ma.to_3x3()).T.flatten(),2),'euler',np.round(np.degrees(p.rotation_euler),2))
 if f==1:
  print('toe contact')
  for m in ['o_body_a_0','Cloth_StirrupSocks']:
   ob=O[m].evaluated_get(dg);v=xyz(ob);print(m,[(round(y),round(v[(abs(v[:,1]-y)<15)&(v[:,0]>0),2].min(),2)) for y in np.linspace(-120,90,9)if np.any((abs(v[:,1]-y)<15)&(v[:,0]>0))])
print('frame 1 IK')
S.frame_set(1);A.animation_data.action=None;C.view_layer.update();orig={n:(M@p.matrix).copy() for n,p in P.items()};
for n in ['IK Arm.L','IK Arm.R','IK Leg.L','IK Leg.R']:A[n]=1.
A.update_tag();C.view_layer.update()
for n in ['cf_j_hand_L','cf_j_hand_R','cf_j_forearm01_L','cf_j_forearm01_R','cf_j_leg03_L','cf_j_leg03_R','cf_j_leg01_L','cf_j_leg01_R']:
 prev=orig[n];ma=M@P[n].matrix;print(n,'position offset mm',round((ma.translation-prev.translation).length*1000,2),'orient deg',round(math.degrees(ma.to_quaternion().rotation_difference(prev.to_quaternion()).angle),2),'prev',np.round(prev.translation*1000,2),'now',np.round(ma.translation*1000,2))
print('frames',S.frame_start,S.frame_end);print('stat',A.animation_data.action,'CMB',S.render.use_compositing)
