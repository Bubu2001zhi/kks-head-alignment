from common import *
from studio import view

def demo(A,S):
 P=A.pose.bones;S.frame_start=1;S.frame_end=121;S.render.fps=24;S.timeline_markers.clear()
 keys={k:tuple(p.rotation_euler)for k,p in P.items() if k.startswith(('cf_j_arm00','cf_j_forearm01','cf_j_hand','cf_j_thigh00','cf_j_leg01','cf_j_leg03','cf_j_spine0','cf_j_neck','cf_j_head','Tail_0','SkirtRib_','Skirt_','Acc_Ear','R3.Pony','cf_j_index0','cf_j_ring0','cf_j_middle0','cf_j_little0'))and not k.endswith('_end')}
 frames=[(1,'人设 · 正立',0,0),(16,'收臂',.32,0),(32,'招手',1,0),(43,'回摆',.86,0),(55,'落手',.25,0),(65,'重心',0,.12),(80,'左迈步',0,1),(93,'落脚',0,0),(107,'右迈步',0,-1),(121,'归位',0,0)]
 for frame,title,w,k in frames:
  S.timeline_markers.new(title,frame=frame);S.frame_set(frame);rot=keys.copy()
  def setr(key,a,b,c):rot[key]=tuple(radians(x)for x in(a,b,c))
  setr('cf_j_head',-4*w,-6*w,6*w+2*k);setr('cf_j_spine03',-2*abs(k),4*k,2*w);setr('cf_j_spine02',0,-3*w,-2.5*abs(k));
  for sg,side in ((1,'L'),(-1,'R')):
   t=k*sg;up=max(0,t);back=max(0,-t);v=w if sg==1 else 0;h=12 if frame==43 else 0
   setr('cf_j_arm00_'+side,sg*2*v,sg*(-14*v+9*t),sg*(-27+51*v-14*abs(k)-23*(w-v)))
   setr('cf_j_forearm01_'+side,0,sg*(-6-19*v-8*abs(k)),sg*(-2+(61-h)*v))
   setr('cf_j_hand_'+side,sg*14*v,sg*(-4-10*v),sg*(5+(9+h)*v))
   setr('cf_j_thigh00_'+side,-1.45-31*up,0,sg*(-.8+6*up));setr('cf_j_leg01_'+side,45*up,0,0);setr('cf_j_leg03_'+side,-5*up,0,0)
   setr('SkirtRib_'+side+'_03',sg*3*w,0,sg*7*t);setr('Acc_Ear'+side+'_01',w*3,sg*(-3*w),0)
   for finger in ('index','middle','ring','little'):
    for j in range(1,4):
     n='cf_j_'+finger+'0'+str(j)+'_'+side
     if n in keys:setr(n,0,0,-sg*(9*(w-v)+7*abs(k)))
   for j in (2,3,4):
    n='R3.Pony.'+side+'.0'+str(j)
    if n in keys:setr(n,1.8*w,1.7*k,1.3*sg*w)
  for j in range(1,6):
   n='Tail_0'+str(j);a,b,c=keys[n];rot[n]=(a+radians(1.5*w),b+radians(-2.6*k),c+radians(2.7*w))
  for name,val in rot.items():
   if name not in keys:continue
   p=P[name];p.rotation_euler=val;p.keyframe_insert(data_path='rotation_euler',frame=frame,group=name)
 ac=A.animation_data.action;ac.name='R5 · 招手与左右抬膝';ac.use_fake_user=True;S.frame_set(1);C.view_layer.update()

