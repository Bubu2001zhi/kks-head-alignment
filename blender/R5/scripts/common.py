import bpy,sys,numpy as np,math,bmesh
from mathutils import Matrix,Vector,Euler
from math import sin,cos,pi,sqrt,atan2,exp,radians
from pathlib import Path
R=Path(__file__).resolve().parents[1]
Q=R/'qa';sys.path.insert(0,str(R/'scripts'))
D=bpy.data;C=bpy.context
def boot():
 bpy.ops.wm.open_mainfile(filepath=str(R.parent/'女仆头发_HairMesh/R4/hair.blend'),load_ui=False,use_scripts=False)
 C.preferences.filepaths.save_version=0
 return D.objects,D.objects['Armature'],C.scene
def islands(o):
 adj=[[] for v in o.data.vertices];left=set(range(len(adj)))
 for e in o.data.edges:
  a,b=e.vertices;adj[a].append(b);adj[b].append(a)
 out=[]
 while left:
  q=[left.pop()]
  for i in q:
   for j in adj[i]:
    if j in left:left.remove(j);q.append(j)
  out.append(q)
 return sorted(out,key=len,reverse=True)
def coords(o):return np.array([o.matrix_world@v.co for v in o.data.vertices])*1000
if __name__=='__main__':
 O,A,S=boot()
 for o in O:
  if not o.name.startswith(('Cloth_','Acc_Coat','o_body')):continue
  V=coords(o);G=islands(o);print(o.name,len(G),','.join(m.name.split('_')[-2] for m in o.data.materials))
  idx={i:k for k,c in enumerate(G) for i in c};mats=[set() for c in G]
  for f in o.data.polygons:mats[idx[f.vertices[0]]].add(f.material_index)
  for k,c in enumerate(G[:21 if 'Zipper' not in o.name else 3]):
   a=V[c];print(k,len(c),''.join(map(str,mats[k])),*np.rint(a.min(0)).astype(int),'/',*np.rint(a.max(0)).astype(int))
 for m in D.materials:
  if m.name in ('EF_Ruri_Cloth_Coat_Dark_PBR','R4 · Face','EF_Ruri_Body','EF_Ruri_Liangzai_Accessories_PBR'):
   print(m.name,[(n.name,l.from_node.name,l.from_socket.name) for n in m.node_tree.nodes if n.type=='OUTPUT_MATERIAL' for l in n.inputs[0].links])
