import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from project import *
O,A,S=load(DEMO);P=A.pose.bones;M=A.matrix_world;dg=C.evaluated_depsgraph_get();ref={k:(M@p.matrix).copy() for k,p in P.items()};base=xyz(O['o_body_a_0'].evaluated_get(dg));v0=xyz(O['Cloth_StirrupSocks'].evaluated_get(dg));d={};q=[]
for f in range(1,122):
 S.frame_set(f);L='R' if f<94 else 'L';s=-1 if L=='R'else 1;k='cf_j_leg03_'+L;p=M@P[k].matrix;b=xyz(O['o_body_a_0'].evaluated_get(dg));v=xyz(O['Cloth_StirrupSocks'].evaluated_get(dg));m=(v0[:,2]<70)&(v0[:,0]*s>0);st=(base[:,2]<65)&(base[:,0]*s>0);drift=(p.translation-ref[k].translation).length*1000;db=np.linalg.norm((b-base)[st],axis=1).max();dv=np.linalg.norm((v-v0)[m],axis=1).max();hip=(M@P['cf_j_hips'].head)*1000;d[f]=[round(drift,4),round(float(db),4),round(float(dv),4),round(float(hip[0]),1),round(float(v[:,2].min()),3),round(float(b[:,2].min()),3)];q.append((M@P['cf_j_hand_L'].head)*1000)
 if f%5==0 or f in (1,11,32,36,61,93,94,107,121):print(f,L,d[f],'leg rotations',*[np.round(np.degrees(P['cf_j_thigh00_'+n].rotation_euler),2).tolist()for n in 'LR'],'wink',[(b.name,round(b.value,2))for b in O['o_head'].data.shape_keys.key_blocks[1:] if b.value>.02])
print('support max',np.max(list(d.values()),axis=0));print('min',np.min(list(d.values()),axis=0));print('wrist peak velocity mm/frame',np.linalg.norm(np.diff(np.array(q),axis=0),axis=1).max());print('closing max mm',max(((M@p.matrix).translation-ref[k].translation).length*1000 for k,p in P.items()));report(QA/'support.json',d)
