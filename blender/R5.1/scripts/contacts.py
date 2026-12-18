"""Intersection test on Blender-evaluated triangles, in one world space. Ignores attached seams."""
import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from project import *
O,A,S=load(SOURCE if 'old' in params() else (FINAL if 'base' in params() else DEMO));dg=C.evaluated_depsgraph_get()
body='o_body_a_0';hair=[o.name for o in O if o.type=='MESH' and o.name.startswith('R3_')];face=[o.name for o in O if o.name.startswith('o_') and o.type=='MESH' and not o.hide_render and o.name!=body];garments=[o.name for o in O if o.type=='MESH' and not o.hide_render and o.name.startswith(('Cloth_','R5 ','R5.1 '))];extras=['Acc_KKS_Bell','Acc_Ribbon_L','Acc_Ribbon_R'];print('sets',len(hair),face,garments,extras)
cache={};frame_map={};positions={};ground={}
def make(keys):
    a=[];b=[];offset=0
    for k in keys:
        o=O[k].evaluated_get(dg);me=o.data;v=xyz(o)
        if k not in cache:
            t=np.empty(len(me.loop_triangles)*3,dtype=np.int32);me.loop_triangles.foreach_get('vertices',t);cache[k]=t.reshape(-1,3)
        t=cache[k];a.append(v);b.append(t+offset);offset+=len(v)
    verts=np.vstack(a);faces=np.vstack(b);return BVHTree.FromPolygons(verts.tolist(),faces.tolist(),all_triangles=True),verts,faces
full='all' in params();start=1;end=121;frames=list(range(start,end+1))if full else [1,12,24,26,27,28,29,30,31,32,38,43,54,60,73,80,92,97,107,116,121]
if 'base' in params():frames=[1]
for frame in frames:
    S.frame_set(frame);C.view_layer.update();b,B,bf=make([body]);h,H,hf=make(hair);a,V,F=make(face);tail=make(['Tail_Main'])[0];data={};ground[frame]=[round(float(B[(B[:,0]*sg>0)&(B[:,2]<220),2].min()),3) for sg in [1,-1]]
    def test(k,t1,t2):
        hits=t1.overlap(t2)
        if hits:data[k]=len(hits)
    test('发束 / 身体',h,b);test('发束 / 五官',h,a);test('发束 / 尾巴',h,tail)
    for name in garments+extras:
        t,v,f=make([name]);test(name+' / 身体',t,b)
        if name not in extras or name=='Acc_KKS_Bell':test('发束 / '+name,h,t)
        if name=='Cloth_Maid_BackBow':test('背结 / 外套',t,make(['Cloth_Coat'])[0])
    frame_map[frame]=data
    if data or frame%20==0:print('Frame',frame,data,flush=True)
    positions[frame]=round(math.degrees(A.pose.bones['AutoHem.F'].rotation_euler.x),4)
tag=('original' if 'old' in params() else ('base' if 'base' in params() else 'demo'))+('_121'if full else '_sample');issues={}
for f,row in frame_map.items():
    for k,count in row.items():issues.setdefault(k,[]).append(f)
result={'file':Path(D.filepath).name,'sha256':hashlib.sha256(Path(D.filepath).read_bytes()).hexdigest(),'tested_frames':frames,'body_vs':garments+extras,'hair_meshes':hair,'hair_vs':garments+face+['Acc_KKS_Bell','Tail_Main',body],'other_checks':['Cloth_Maid_BackBow vs Cloth_Coat'],'excluded':'附件固定点、尾根与衣料开口、衣料之间的缝合和层叠、发束内部、非整数帧、其他姿势','frames_with_intersection':issues,'overlap_pairs_by_frame':frame_map,'front_hem_deg':positions,'skin_min_z_mm_LR':ground};report(QA/(tag+'.json'),result);print('RESULT',tag,len(frames),'frames',len(issues),'types',list(issues),'worst',max(abs(q)for q in positions.values()),'degrees')
