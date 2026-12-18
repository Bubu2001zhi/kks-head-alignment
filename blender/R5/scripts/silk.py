import os
from common import *
from sew import sm,unit,mix,bind,put,mat

def white(O):
 o=O['Cloth_StirrupSocks'];V=coords(o)
 with D.libraries.load(os.path.expandvars(r'${STOCKING_PIPELINE_BLEND}'),link=False) as (fr,to):to.materials=['StockingWhite']
 m=to.materials[0];m.name='R5 · StockingWhite ｜ 白丝·弹力织纹';t=m.node_tree;N=t.nodes;link=t.links.new
 def connect(a,b):link(a,b)
 def node(kind,x,y,name):
  a=N.new('ShaderNode'+kind);a.location=(x,y);a.label=name;return a
 def calc(op,a,b,x,y,name):
  k=node('Math',x,y,name);k.operation=op
  for i,u in enumerate((a,b)):
   if isinstance(u,(float,int)):k.inputs[i].default_value=u
   else:link(u,k.inputs[i])
  k.use_clamp=True;return k.outputs[0]
 def attr(name,fn,x,y):
  a=o.data.attributes.new(name,'FLOAT','POINT');a.data.foreach_set('value',np.asarray([fn(*p)for p in V],dtype='f'));n=node('Attribute',x,y,name);n.attribute_name=name;return n.outputs['Fac']
 p=N['Principled BSDF'];skin=N['Principled BSDF.001'];bump=N['Bump'];out=N['Material Output'];ms=N['Mix Shader']
 for n in list(N):
  if n.type in ('GROUP','TEX_IMAGE','VERTEX_COLOR','REROUTE') or n.name.startswith('Mix.') or n.name=='Mix' or n.type=='MATH' and n.name not in ['Math','Math.001','Math.002','Math.003','Math.004','Math.005','Math.006','Math.007','Math.010']:N.remove(n)
 for n in [p,skin,ms,out,bump]:n.parent=None
 N['Value'].outputs[0].default_value=725;N['Value.001'].outputs[0].default_value=.000105;N['Value.005'].outputs[0].default_value=.315
 N['RGB.001'].outputs[0].default_value=(.865,.882,.947,1);bump.inputs['Distance'].default_value=.00001;bump.inputs['Strength'].default_value=.092;link(N['Math.002'].outputs[0],bump.inputs['Height'])
 for a,c,strength in [(p,(.85,.864,.95,1),.795),(skin,(.91,.601,.545,1),.72)]:
  a.inputs['Alpha'].default_value=1;a.inputs['Base Color'].default_value=c;a.inputs['Emission Color'].default_value=c;a.inputs['Emission Strength'].default_value=strength
 p.inputs['Sheen Weight'].default_value=.18;p.inputs['Coat Weight'].default_value=.08;p.inputs['Coat Roughness'].default_value=.37;p.inputs['Roughness'].default_value=.37
 at=attr('Stretch_Knee',lambda x,y,z:.12+.3*exp(-((z-518)/53)**2)*sm(35,-22,y)+.14*sm(560,712,z),-170,-580)
 dark=attr('Density_Stirrup',lambda x,y,z:.28+.62*sm(172,65,z)+.36*sm(612,710,z),-170,-870)
 link(at,N['Math.005'].inputs[0]);link(dark,N['Math.007'].inputs[0]);r=N['Color Ramp'].color_ramp;r.elements[0].color=(.32,.32,.32,1);r.elements[1].position=.72
 f=calc('MULTIPLY_ADD',N['Math.006'].outputs[0],.52,512,330,'织纹 / 斜视密度');f.node.inputs[2].default_value=.525
 band=attr('Welt',lambda x,y,z:sm(649,659,z),490,80);f=calc('ADD',f,calc('MULTIPLY',band,.23,705,92,'双层袜口'),899,311,'白丝覆盖度')
 p.location=(1210,0);skin.location=(1210,560);ms.location=(1580,310);out.location=(1820,310);bump.location=(924,-448);link(f,ms.inputs[0]);link(ms.outputs[0],out.inputs['Surface'])
 used=set()
 def visit(n):
  if n in used:return
  used.add(n)
  for s in n.inputs:
   for l in s.links:visit(l.from_node)
 visit(out)
 for n in list(N):
  if n not in used and n.type!='FRAME':N.remove(n)
 o.data.materials[0]=m
 for a in V:
  x,y,z=a;s=1 if x>0 else -1;h=sm(647,666,z);q=(1.006+.015*h+.009*exp(-((z-665)/4)**2));a[0]=s*82+(x-s*82)*q;a[1]=32+(y-32)*q
 b=O['o_body_a_0'];from mathutils.bvhtree import BVHTree
 tree=BVHTree.FromPolygons(coords(b),[f.vertices[:]for f in b.data.polygons])
 for i,p in enumerate(V):
  x,y,z=p;loc,n,_,dist=tree.find_nearest(p);V[i]+=np.array(n)*((1.55*sm(180,65,z)+1.8*exp(-((z-499)/86)**2)+.3)*sm(7,2,dist))
 put(o,V)
 o.data.materials.append(mat('袜口 · 细锁边',(.675,.642,.676),.54));o.data.materials.append(mat('袜口 · 加密织边',(.941,.918,.957),.58,0,.12))
 for face in o.data.polygons:
  z=(o.matrix_world@face.center).z
  if z>.664:face.material_index=1 if z>.701 else 2
 # Keep the same knee field on cloth and skin. Preserve the native ankle and toe deformers.
 for ob in [o,O['o_body_a_0']]:
  W=[];P=coords(ob)
  for p,v in zip(P,ob.data.vertices):
   x,y,z=p;old={ob.vertex_groups[j.group].name:j.weight for j in v.groups};side='L' if x>0 else 'R'
   if 155<z<955:
    d=z-518+min(18,max(-22,(y-23)*.33));q=sm(-86,86,d);new=mix(unit('cf_j_leg01_'+side),unit('cf_j_thigh00_'+side),q);old=mix(old,new,sm(155,260,z)*sm(955,825,z))
   W.append(old)
  bind(ob,W)


