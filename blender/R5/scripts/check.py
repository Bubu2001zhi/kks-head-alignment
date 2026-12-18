import sys,os,json
sys.path.insert(0,os.path.dirname(__file__))
from common import *
from mathutils.bvhtree import BVHTree
bpy.ops.wm.open_mainfile(filepath=str(R/'靓仔女仆_R5.blend'),load_ui=False,use_scripts=False);S=C.scene;O=D.objects;A=O['Armature'];P=A.pose.bones
objs=[o for o in O if o.type=='MESH' and not o.hide_render and not o.name.startswith('WGT')];weights={}
for o in objs:
 gs={j.index for j in o.vertex_groups if j.name in A.data.bones and A.data.bones[j.name].use_deform};w=[sum(u.weight for u in v.groups if u.group in gs)for v in o.data.vertices];n=max(len(v.groups)for v in o.data.vertices);weights[o.name]=[len(w),round(min(w),6),round(max(w),6),n];assert max(abs(1-v)for v in w)<.001 and n<=4,o.name
print(len(objs),sum(d[0]for d in weights.values()),'weights OK');print('drivers',len(A.animation_data.drivers),[d.data_path for d in A.animation_data.drivers if not d.driver.is_valid]);print('images',[i.name for i in D.images if i.users and i.source=='FILE'and not i.packed_file]);G={}
for k in ['Cloth_StirrupSocks','Cloth_Maid_Skirt','Cloth_Coat','Cloth_Maid_Apron','Cloth_Maid_Bodice','R5 袖口 · 双针罗纹','R5 拉链 · 翻领与口袋','Cloth_Maid_BackBow']:
 V=coords(O[k]);G[k]=V
keys=['sock','skirt','coat','apron','top','cuffs','zip','bow'];report={}
for frame in (range(1,122) if 'all' in sys.argv else (1,16,32,43,55,80,107)):
 S.frame_set(frame);dg=C.evaluated_depsgraph_get();trees={}
 for name in ['o_body_a_0']+list(G):
  o=O[name].evaluated_get(dg);V=coords(o);F=[f.vertices[:]for f in o.data.polygons];trees[name]=(BVHTree.FromPolygons(V,F),V,F)
 b=trees['o_body_a_0'][0];data={}
 for k,name in zip(keys,G):
  t,V,F=trees[name];hits=t.overlap(b);data[k]=len(hits)
  if hits and frame in (1,32,80) and 'all' not in sys.argv:
   a=G[name][list({i for j,_ in hits for i in F[j]})];print(frame,k,len(hits),np.rint(a.min(0)),np.rint(a.max(0)))
 data['skirtAngle']=round(math.degrees(P['AutoHem.F'].rotation_euler.x),2);report[frame]=data
print('peaks',[(k,max((v[k],f) for f,v in report.items()))for k in keys]);print('skirt',[report[f]['skirtAngle'] for f in [1,80,107]])
S.frame_set(1);A.animation_data.action=None;ik={}
for sd,sign in [('L',1),('R',-1)]:
 for ty,b,mid,off in [('Arm','hand','forearm01',(-.115*sign,-.23,-.1)),('Leg','leg03','leg01',(0,-.18,.116))]:
  d=ty+'.'+sd;k='IK '+d;A[k]=1;p=P['IK.'+d];p.location=p.bone.matrix_local.to_3x3().inverted()@A.matrix_world.to_3x3().inverted()@Vector(off);A.update_tag();C.view_layer.update();q=P['cf_j_'+b+'_'+sd];ik[k]=[round((p.head-q.head).length*1000,3),tuple(round(i,3) for i in A.matrix_world@P['cf_j_'+mid+'_'+sd].head)]
print(ik);A['Skirt Follow']=0;A.update_tag();C.view_layer.update();print('follow off',P['AutoHem.F'].rotation_euler.x);assert abs(P['AutoHem.F'].rotation_euler.x)<.0001
(Q/('all.json' if 'all'in sys.argv else 'sample.json')).write_text(json.dumps(dict(mesh_weights=weights,sampleIK_mm_midpoint_m=ik,body_overlap_pairs=report),ensure_ascii=False,indent=1),encoding='utf8')
