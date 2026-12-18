import sys,os
sys.path.insert(0,os.path.dirname(__file__))
from project import *
O,A,S=load(DEMO);dg=C.evaluated_depsgraph_get()
print('zipper')
o=O['R5 拉链 · 翻领与口袋'];V=xyz(o);g=islands(o);print('groups',[(i,len(c),V[c].min(0).round().astype(int),V[c].max(0).round().astype(int))for i,c in enumerate(g[:10])]);K=O['Cloth_Coat'];vc=xyz(K);bc=geom(K)[0]
print('sections')
for z in range(950,1460,20):
 a=V[np.abs(V[:,2]-z)<5];a=a[(a[:,0]>80)];a=a[a[:,0]<a[:,0].min()+9];p=a.mean(0);q=bc.find_nearest(p);j=bc.ray_cast((p[0],-500,z),(0,1,0))[0];print(z,p.round(1),np.round(q[0],1),np.round(q[3],2),'ray',round(j.y,1)if j else None)
o=O['Cloth_Maid_Bodice'];G=islands(o);a=xyz(o);b=geom(O['o_body_a_0'])[0];print('straps')
for idx in [1,3]:
 v=a[G[idx]]
 for z in range(1350,1495,10):
  q=v[np.abs(v[:,2]-z)<5];q=q[(q[:,0]>0)&(q[:,1]<20)];
  if len(q):print(z,len(q), np.round(q.min(0),1),np.round(q.max(0),1))
print('body')
for z in range(1340,1470,10):
 print(z,[round(t.y,1) if (t:=b.ray_cast((x,-500,z),(0,1,0))[0]) else None for x in [15,25,35,45,55,65,75,85,95,105]])
for k in ('Cloth_StirrupSocks','Cloth_Maid_Apron','Cloth_Coat'):
 o=O[k];v=xyz(o);print(k,[(i.name,i.active_render) for i in o.data.uv_layers]);print('mats',[(m.name,[(n.name,n.uv_map)for n in m.node_tree.nodes if n.type=='UVMAP'][:10])for m in o.data.materials]);print('colors',[(a.name,a.domain)for a in o.data.attributes][:10])
 if k=='Cloth_StirrupSocks':
  for i in (0,1,2):
   p=v[list({j for f in o.data.polygons if f.material_index==i for j in f.vertices})];print(i,len(p),p.min(0).round(),p.max(0).round())
  for n in o.active_material.node_tree.nodes:
   if n.type in ('BSDF_PRINCIPLED','MATH','VALUE','BUMP'):print(n.name,getattr(n,'operation',''),[(i.name,round(i.default_value,5))for i in n.inputs if i.type=='VALUE'and not i.is_linked and i.enabled][:14],n.outputs[0].default_value if n.type=='VALUE'else '')
print('shading',[(a.spaces.active.shading.type,a.spaces.active.overlay.show_overlays) for a in C.screen.areas if a.type=='VIEW_3D']);print('renderer',S.render.filepath)
