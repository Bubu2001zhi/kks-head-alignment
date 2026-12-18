import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from project import *
O,A,S=load(DEMO);dg=C.evaluated_depsgraph_get()
for frame in [1,31,80,107]:
 S.frame_set(frame);R=O['R5 斜裁长飘带.R'];t,v,f=geom(R,dg);M={k:geom(O[k],dg)[0] for k in ['Cloth_Coat','Cloth_Maid_Skirt','Cloth_Maid_BackBow','R3_Inner.R','R3_Wave.R','R3_Outer.R','Tail_Main']}
 print('frame',frame)
 for k,b in M.items():
  hits=t.overlap(b)
  if hits:
   q=v[list({j for i,_ in hits for j in f[i]})];print('contact',k, len(hits),q.min(0).round(1),q.max(0).round(1))
 if frame==1:
  for i in range(0,42,2):
   p=v[9*i+4];x,y,z=p;table=[]
   for k,b in M.items():
    a=b.ray_cast((x,0,z),(0,1,0))[0];c=b.ray_cast((x,900,z),(0,-1,0))[0];table.append('%i/%i'%(a[1],c[1])if a and c else '-')
   print(i,p.round().astype(int),*table)
print('settings',S.render.image_settings.file_format,[(n.identifier,n.name)for n in S.render.image_settings.bl_rna.properties['file_format'].enum_items]);print('ffmpeg',[(n.identifier,n.name)for n in S.render.ffmpeg.bl_rna.properties['format'].enum_items]);print('compositor',[(q.name,q.label,q.type)for q in S.compositing_node_group.nodes]);print('world',[(n.name,n.type,[(s.name,l.from_node.name) for s in n.inputs for l in s.links],n.inputs[0].default_value[:] if n.type=='BACKGROUND' else '') for n in S.world.node_tree.nodes])
print('sock slots',[(n.name,n.type,[(i.name,l.from_node.name)for i in n.inputs for l in i.links])for n in O['Cloth_StirrupSocks'].active_material.node_tree.nodes if n.type in ('MIX_SHADER','UVMAP','MATH','BUMP')]);print('prop',list(A.keys()))
