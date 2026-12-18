import sys,os
sys.path.insert(0,os.path.dirname(__file__))
from project import *
from math import radians
O,A,S=load(DEMO);P=A.pose.bones;dg=C.evaluated_depsgraph_get();f=29;S.frame_set(f);M=A.matrix_world
for arm,hand in [(-45,-10),(-56,-12),(-66,-14),(-75,-9)]:
    for yaw in [-6,4,12,21,30]:
        p=P['cf_j_forearm01_L'];p.rotation_euler.x=radians(arm);p=P['cf_j_hand_L'];p.rotation_euler.x=radians(hand);p.rotation_euler.y=radians(yaw);C.view_layer.update();mat=np.asarray((M@p.matrix).to_3x3());o=O['o_body_a_0'];b=geom(o,dg)[0];issues=[len(b.overlap(geom(O[k],dg)[0])) for k in ['R5 袖口 · 双针罗纹','Cloth_Coat','R5 袖花 · 白瓷与金蕊']];print('POSE',arm,hand,yaw,'finger',mat[:,0].round(2),'palm',-mat[:,1].round(2),'contact',issues)
S.frame_set(1);base={k:p.matrix.copy()for k,p in P.items()};body=geom(O['o_body_a_0'],dg);H=[geom(O[k],dg)[0] for k in ['R3_Inner.R','R3_Inner.L','R3_Wave.R','R3_Wave.L','R5 斜裁长飘带.L','R5 斜裁长飘带.R']]
for bone in ['Tail_01','Tail_02','Tail_03','Tail_04']:
    for ang in [-6,-11,-16,-20,-25]:
        S.frame_set(1);C.view_layer.update();p=P[bone];mat=base[bone].copy();pos=mat.translation;mat=Matrix.Translation(pos)@Matrix.Rotation(radians(ang),4,'X')@Matrix.Translation(-pos)@mat;p.matrix=mat;C.view_layer.update();t,v,faces=geom(O['Tail_Main'],dg);h=t.overlap(body[0]);ids=list({i for j,_ in h for i in faces[j]});print(bone,ang,'bounds',v.min(0).round().astype(int),v.max(0).round().astype(int),'body',len(h),int(v[ids,2].min()),'hair',[len(t.overlap(g))for g in H])
