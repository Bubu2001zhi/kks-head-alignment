import sys,os
sys.path.insert(0,os.path.dirname(__file__))
from project import *
O,A,S=load(DEMO if 'new' in params() else SOURCE);P=A.pose.bones;dg=C.evaluated_depsgraph_get()
for k in ['Acc_KKS_Bell','Cloth_Maid_BackBow','R3_Inner.L','R3_Wave.R','R3_Chest.R','R3_Temple.L','R3_Pony.L','R3_Outer.L','Tail_Main','o_body_a_0','Acc_Ribbon_L']:
    o=O[k];print(k,[(g.name,round(sum(j.weight for v in o.data.vertices for j in v.groups if j.group==g.index),1))for g in o.vertex_groups if k!='o_body_a_0' or g.name.startswith(('cf_j_arm00','cf_d_arm','cf_j_hand_','cf_j_neck','cf_s_hand','cf_j_forearm'))]);
    if k=='Acc_KKS_Bell':
        for group in islands(o):
            v=xyz(o)[group];print(len(v),v.min(0).round(2),v.max(0).round(2))
print('fingers',[(p.name,p.rotation_mode) for p in P if p.name.startswith(('cf_j_index','cf_j_little','cf_j_thumb'))]);print('bones',[(g.name,len(g.bones))for g in A.data.collections]);print('lights',[(o.name,o.data.energy,list(o.data.color),list(o.location))for o in O if o.type=='LIGHT'])
def rng(k,g):
    q=V[k][list({j for i in g for j in F[k][i]})];return [np.round(p).astype(int).tolist()for p in (q.min(0),q.max(0))]
for f in (1,31,80,107):
    S.frame_set(f);print('FRAME',f);V={};F={};B={};W={}
    def get(k):
        if k not in B:
            B[k],W[k],F[k]=geom(O[k],dg);V[k]=xyz(O[k])
        return B[k]
    for n in ['Acc_KKS_Bell','Cloth_Maid_BackBow','Tail_Main','Cloth_Maid_Skirt','Cloth_Maid_Bodice','Cloth_Coat','Cloth_Maid_Apron','R5 拉链 · 翻领与口袋']:
        for k in ['o_body_a_0','Cloth_Coat','Cloth_Maid_Apron','Cloth_Maid_Skirt','R3_Inner.R','R3_Inner.L','R3_Pony.L','R3_Pony.R','R3_Wave.L','R3_Wave.R','R3_Outer.L','R3_Outer.R']:
            if n==k:continue
            h=get(n).overlap(get(k))
            if h:
                a,b=zip(*h);print(n,k,len(h),'base',*rng(n,a),'other',*rng(k,b))
print('clothProfile')
for z in [1170,1150,1125,1100,1075,1050,1025,1000,975,950,925,900,875,850,825,800]:
    line=[]
    for k in ['Cloth_Coat','Cloth_Maid_BackBow','R3_Inner.R','R3_Wave.R','Tail_Main','Cloth_Maid_Skirt']:
        a=xyz(O[k]);a=a[(np.abs(a[:,2]-z)<14)&(np.abs(a[:,0])<125)&(a[:,1]>0)];line.append('/'.join(str(round(q)) for q in [a[:,1].min(),a[:,1].max()])if len(a) else '-')
    print(z,*line)
print('hair pose')
for p in P:
    if p.name.startswith(('R3.','Tail_'))and p.name.endswith(('.01','.02','_01','_02','_03','_04','_05')):print(p.name,p.parent.name,tuple(round(i*57.296,2)for i in p.rotation_euler),np.round(A.matrix_world@p.bone.head_local,3),np.round(A.matrix_world@p.bone.tail_local,3))
