from common import *
from mathutils.bvhtree import BVHTree

def sm(a,b,x):
 t=min(1,max(0,float((x-a)/(b-a))));return t*t*(3-2*t)
def mix(a,b,t):
 return {k:a.get(k,0)*(1-t)+b.get(k,0)*t for k in set(a)|set(b)}
def unit(n):return {n:1.}
def put(o,V):
 inv=o.matrix_world.inverted()
 for v,p in zip(o.data.vertices,V):v.co=inv@(Vector(p)*.001)
 o.data.update()
def bind(o,weights):
 o.vertex_groups.clear();g={}
 for i,w in enumerate(weights):
  w=sorted([(k,float(v))for k,v in w.items() if v>.00005],key=lambda x:-x[1])[:4];s=sum(v for k,v in w)
  assert s>0,(o.name,i)
  for k,v in w:
   if k not in g:g[k]=o.vertex_groups.new(name=k)
   g[k].add([i],v/s,'REPLACE')
def mat(n,col,rough=.55,metal=0,sheen=0):
 m=D.materials.new('R5 · '+n);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');m.diffuse_color=(*col,1)
 for k,v in [('Base Color',(*col,1)),('Metallic',metal),('Roughness',rough),('Sheen Weight',sheen),('Specular IOR Level',.32)]:p.inputs[k].default_value=v
 p.inputs['Emission Color'].default_value=(*col,1);p.inputs['Emission Strength'].default_value=.78 if metal<.4 else .49
 return m
def palette():
 global ink,rib,pearl,gold,blue,navy,silver,thread,jean
 ink=mat('碳黑滚边',(.009,.009,.016),.52);rib=mat('罗纹',(.029,.031,.046),.64,0,.1);pearl=mat('珠白绢花',(.81,.827,.875),.39,0,.09);gold=mat('蜜金',(.89,.54,.155),.24,.78);blue=mat('湖蓝缎带',(.072,.25,.51),.37,.06,.14);navy=mat('缎带包边',(.01,.044,.105),.42);silver=mat('磨砂银',(.53,.56,.63),.35,.56);thread=mat('象牙线',(.43,.46,.55),.56);jean=mat('压线',(.038,.038,.055),.6)
class Sew:
 def __init__(self):self.V=[];self.F=[];self.mi=[];self.M=[]
 def grid(self,rows,m,close=True,loop=False):
  if m not in self.M:self.M.append(m)
  st=len(self.V);w=len(rows[0]);h=len(rows);self.V.extend([tuple(p)for row in rows for p in row]);j=self.M.index(m)
  for k in range(h-1+int(loop)):
   for i in range(w-1+int(close)):
    a=st+k*w;b=st+((k+1)%h)*w;r=(i+1)%w;self.F.append((a+i,a+r,b+r,b+i));self.mi.append(j)
 def tube(self,path,r,m,n=8,loop=False,aspect=1):
  P=list(map(Vector,path));rows=[];u=None
  for i,p in enumerate(P):
   v=(P[(i+1)%len(P) if loop else min(i+1,len(P)-1)]-P[i-1 if loop else max(i-1,0)]).normalized()
   if u is None:u=v.orthogonal().normalized()
   u=(u-u.dot(v)*v).normalized();b=v.cross(u);rad=r(i/(len(P)-1)) if callable(r) else r
   rows.append([p+rad*(u*cos(2*pi*j/n)+b*(aspect*sin(2*pi*j/n))) for j in range(n)])
  self.grid(rows,m,True,loop)
 def bead(self,c,u,v,w,m,n=16,h=10):
  c,u,v,w=map(Vector,(c,u,v,w));rows=[]
  for a in np.linspace(-1.569,1.569,h+1):rows.append([c+w*sin(a)+(u*cos(2*pi*j/n)+v*sin(2*pi*j/n))*cos(a)for j in range(n)])
  self.grid(rows,m)
 def finish(self,name,fn):
  me=D.meshes.new(name);me.from_pydata([(x*.001,y*.001,z*.001) for x,y,z in self.V],[],self.F)
  for m in self.M:me.materials.append(m)
  for f,j in zip(me.polygons,self.mi):f.material_index=j;f.use_smooth=True
  me.update();o=D.objects.new(name,me);coll.objects.link(o);o.parent=rig;o.matrix_parent_inverse=rig.matrix_world.inverted();mod=o.modifiers.new('KKS · 衣装','ARMATURE');mod.object=rig;bind(o,[fn(*p) for p in self.V]);return o

def skirt(x,y,z):
 t=(atan2(x/1.18,10-y)*4/pi)%8;d=int(t);a=sm(0,1,t-d);names=['F','FL','L','BL','B','BR','R','FR','F'];L=sm(1065,968,z)+sm(968,880,z);q=min(1,int(L));b=L-q
 def sec(j):return mix(unit('Skirt_'+names[j]+'_0'+str(q+1)),unit('Skirt_'+names[j]+'_0'+str(q+2)),b)
 return mix(unit('cf_j_waist02'),mix(sec(d),sec(d+1),a),sm(1148,1040,z))
def core(x,y,z):
 if z<1148:return skirt(x,y,z)
 return mix(unit('cf_j_spine01'),mix(unit('cf_j_spine02'),unit('cf_j_spine03'),sm(1240,1340,z)),sm(1150,1240,z))
def arm(x,y,z):
 side='L' if x>0 else 'R';return mix(unit('cf_j_arm00_'+side),unit('cf_j_forearm01_'+side),sm(285,431,abs(x)))
def jacket(x,y,z):
 if z<1200:return core(x,y,z)
 s=sm(128,234,abs(x)+.13*(z-1390))*sm(1230,1340,z)
 return mix(core(x,y,z),arm(x,y,z),s)
def remove(o,indices):
 bm=bmesh.new();bm.from_mesh(o.data);bm.verts.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.verts[i] for i in indices],context='VERTS');bm.to_mesh(o.data);bm.free();o.data.update()
def sampler(o,group=None):
 V=coords(o);ids=set(group) if group is not None else None
 b=BVHTree.FromPolygons(V,[f.vertices[:] for f in o.data.polygons if ids is None or f.vertices[0] in ids]);return lambda x,z: b.ray_cast((x,-500,z),(0,1,0))[0]
def spline(P,n):
 a=np.array(P,float);out=[]
 for i in range(len(a)-1):
  p,q,r,s=a[max(i-1,0)],a[i],a[i+1],a[min(i+2,len(a)-1)]
  out.extend([q+.5*t*((r-p)+t*(2*p-5*q+4*r-s+t*(3*(q-r)+s-p)))for t in np.arange(n)/n])
 return out+[a[-1]]
def knit():
 w=Sew()
 for sg in (1,-1):
  rows=[]
  for x,r in [(555,39),(559,41),(563,41),(566,39),(569,40),(578,39),(592,38),(607,38),(612,39),(614,38),(615,35),(614,34),(610,34),(585,35),(562,36)]:
   rows.append([(sg*x,29+cos(t)*(r+1.75*cos(36*t)),1413+sin(t)*(r*.955+1.35*cos(36*t))) for t in np.arange(216)*2*pi/216])
  w.grid(rows,rib,True,True)
  for x,r in ((565,40),(609,39)):
   w.tube([(sg*x,29+r*cos(t),1413+.955*r*sin(t)) for t in np.arange(96)*pi/48],1,ink,6,True)
 w.finish('R5 袖口 · 双针罗纹',arm)

def flower(w,center,axis,scale,phase):
 c=Vector(center);N=Vector(axis).normalized();u=Vector((1,0,0));v=N.cross(u).normalized();u=v.cross(N)
 for i in range(5):
  t=2*pi*i/5+phase;a=u*cos(t)+v*sin(t);b=v*cos(t)-u*sin(t);rows=[]
  for f in np.linspace(.001,.999,15):
   f=float(f);r=sin(pi*f)**.59; p=c+scale*((2+26*f)*a+(6*f*f+2*sin(pi*f))*N+1.6*f*f*b)
   rows.append([p+scale*(9.5*r*(.72+.39*f)*cos(th)*b+(1.95*r*sin(th)+r*2*cos(th)**2)*N) for th in np.arange(12)*pi/6])
  w.grid(rows,pearl)
 w.bead(c+4*scale*N,5.3*scale*u,5.3*scale*v,3.75*scale*N,gold)
 for t in np.arange(8)*pi/4:w.bead(c+scale*(4.7*(cos(t)*u+sin(t)*v)+5*N),1.27*scale*u,1.27*scale*v,1.5*scale*N,gold,8,5)

def sleeves(o):
 g=islands(o);V=coords(o);kill=set(sum((c for k,c in enumerate(g) if k not in [0,1,2,7,8]),[]));
 for k in (1,2):
  for i in g[k]:
   x,y,z=V[i];h=abs(x);a=atan2(z-1413,y-35);fac=sm(235,295,h)*sm(570,515,h)
   dr=fac*(4.8*sin(.055*h+2.4*sin(a+.051*h))+2.4*sin(4*a+.083*h)-6*exp(-((h-355-23*cos(a))**2/135)))
   dr+=3*exp(-((h-323)/32)**2);q=sm(538,564,h);V[i,1]=35+(y-35+dr*cos(a))*(1-.25*q);V[i,2]=1413+(z-1413+dr*sin(a))*(1-.25*q)
   if h>572:kill.add(i)
 for f in o.data.polygons:
  if f.material_index==1:kill.update(f.vertices[:])
 put(o,V);remove(o,kill);V=coords(o);bind(o,[jacket(*p)for p in V]);knit()
 w=Sew()
 for s in (1,-1):
  flower(w,(s*304,-9,1445),(0,-.754,.66),1.16,.41*s);flower(w,(s*522,-14,1450),(0,-.76,.65),.96,.15*s)
  if s>0:
   for k in (0,1):
    rows=[]
    for t in np.linspace(0,1,22):
     p=Vector((302+(97-18*k)*t,-7-9*t-18*k*t,1443+(6-34*k)*t+7*sin(pi*t)))
     a=Vector((.12,-.63,.78));b=Vector((0,-.78,-.63));rows.append([p+(a*7.3*cos(h)+b*1.25*sin(h)) for h in np.arange(12)*pi/6])
    w.grid(rows,blue)
 w.finish('R5 袖花 · 白瓷与金蕊',arm)
def zipcoat(o):
 w=Sew();probe=sampler(o,max(islands(o),key=len))
 for s in (-1,1):
  P=[]
  for x,z in spline([(169,952),(160,993),(142,1040),(129,1096),(117,1150),(115,1195),(123,1240),(142,1278),(164,1312),(194,1347),(222,1381),(241,1410),(259,1437),(268,1456)],9):
   y=np.interp(z,[952,980,1015,1050,1095,1135,1170,1195,1220,1245,1272,1298,1327,1351,1368,1388],[-141,-145,-146,-140,-132,-124,-118,-112,-104,-92,-84,-75,-67,-62,-56,-51]);y+=sm(1380,1460,z)*37;P.append((s*x,y,z))
  if not P:continue
  P=np.array(P);P[:,1]=np.convolve(np.pad(P[:,1],3,mode='edge'),np.array([1,2,3,4,3,2,1])/16,'valid')-1.9
  w.tube(P,3.7,ink,10);w.tube(P+(0,-3.6,0),1.85,silver,8)
  l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];
  for t in np.arange(0,l[-1],5.1):
   k=min(len(P)-2,np.searchsorted(l,t,side='right')-1);p=P[k]+(P[k+1]-P[k])*(t-l[k])/(l[k+1]-l[k]);v=Vector(P[k+1]-P[k]).normalized();h=Vector((v.z,0,-v.x)).normalized();w.bead(Vector(p)+Vector((0,-4,0)),h*3.05,Vector((0,1.3,0)),v*1.66,silver,8,5)
  for i in (0,1):
   path=[probe(s*x,z)for x,z in spline([(161,1094+i*6),(178,1075+i*6),(201,1052+i*6)],14)];path=[p+Vector((0,-1,0))for p in path if p is not None];w.tube(path,1.5,ink,8)
 w.finish('R5 拉链 · 翻领与口袋',jacket)

def details(O):
 for side in 'LR':
  o=O['Acc_Ribbon_'+side];V=coords(o)
  for p in V:
   x,y,z=p;t=sm(1595,1370,z);p[2]+=147*t;p[1]+=82*t;p[0]-=math.copysign(13*t,x)
  put(o,V)
 for name in ('Acc_SockBow_R','Acc_Coat_Zipper'):D.objects.remove(O[name],do_unlink=True)
 o=O['o_body_a_0'];g=islands(o);ids=set(sum(g[14:24],[]));o.data.materials.append(blue)
 for f in o.data.polygons:
  if f.vertices[0] in ids and abs((o.matrix_world@f.center).x)>.65:f.material_index=len(o.data.materials)-1
 o=O['Cloth_Maid_Bodice'];g=islands(o);remove(o,g[5]+g[6]);o.data.materials[2]=blue;V=coords(o);bind(o,[mix(core(x,y,z),unit('cf_j_neck'),sm(1390,1472,z))for x,y,z in V]);
 o=O['Cloth_Maid_BackBow'];o.data.materials[0]=pearl;V=coords(o);V[:,0]*=.60;V[:,1]+=51;V[:,2]-=9;put(o,V);bind(o,[unit('cf_j_waist02')for _ in V]);

def dress(O,A):
 global coll,rig
 rig=A;coll=D.collections.new('04  ·  定制衣饰    /    Atelier');C.scene.collection.children.link(coll);palette();details(O);sleeves(O['Cloth_Coat']);zipcoat(O['Cloth_Coat']);C.view_layer.update()
def apron(O):
 o=O['Cloth_Maid_Apron'];V=coords(o);g=islands(o);w=Sew()
 for i,p in enumerate(V):
  x,y,z=p;h=abs(x);a=sm(1165,1120,z)*sm(956,1016,z)*sm(142,100,h)*sm(-85,-116,y);f=z-1070-.0049*(x-7)**2
  p[1]-=a*(6+6*sin(.113*f)*exp(-((f-27)/44)**2)+4.2*cos(.087*x-.003*(z-1050)*x/3)*sm(1135,1060,z))
  if i in g[1] and h>34 and y<-60:p[1]-=3*sm(34,55,h)
 put(o,V);probe=sampler(o,g[0]);
 for h in (0,3):
  P=[probe(x,954+h+.00085*x*x+.000000137*x**4) for x in np.linspace(-139,139,139)];P=[p+Vector((0,-.75,0))for p in P if p is not None];w.tube(P,1.15 if h==0 else .6,thread,7)
 for h in (1146,1163):
  P=[probe(x,h+.00049*x*x)for x in range(-116,117,2)];P=[p+Vector((0,-.8,0))for p in P if p is not None];w.tube(P,1.1,thread,8)
 for sg in [-1,1]:
  for z in (1168,1206,1245):
   c=Vector((sg*40,-111,z));w.tube([c+Vector((4.4*cos(t),0,4.4*sin(t))) for t in np.arange(22)*pi/11],1.3,silver,8,True)
  for z in (1168,1206):
   P=[(sg*40*(1-2*t),-111-3*sin(pi*t)-sg*1.5,z+39*t) for t in np.linspace(0,1,24)];w.tube(P,3.1,ink,10)
  p=probe(sg*81,1131)
  if p is not None:w.bead((sg*80,-131,1128),(5,0,0),(0,2.4,0),(0,0,5),jean)
 remove(o,sum(g[10:14],[]));bind(o,[core(*p) for p in coords(o)]);w.finish('R5 围裙 · 双线绗缝与束带',core)
 o=O['Cloth_Maid_Skirt'];V=coords(o);G=islands(o);remove(o,G[2]);V=coords(o)
 for p in V:
  x,y,z=p;t=atan2(x,9-y);q=sm(970,839,z);p[2]+=q*(3.3*sin(22*t)+2.9*sin(12*t+.8));p[0]*=1+.015*q*sin(24*t);p[1]*=1+.015*q*sin(24*t)
 put(o,V);bind(o,[skirt(*p) for p in V]);
 for s,side in ((1,'L'),(-1,'R')):
  w=Sew();rows=[];P=spline([(45,140,1120),(125,157,989),(183,163,882),(211,151,797),(238,141,699),(253,134,597),(256,123,535)],10)
  for i,(x,y,z) in enumerate(P):
   t=i/(len(P)-1);rows.append([(s*(x+18.0*u),y+u*8*sin(5*t)+3*(1-u*u),z+21*u*sm(.79,1,t)-u*9*sm(.55,0,t))for u in np.linspace(-1,1,9)])
  w.grid(rows,blue,False)
  for j in (0,-1):w.tube([r[j] for r in rows],.92,navy,6)
  def tails(x,y,z):
   u=sum(sm(a,a-125,z)for a in [1030,890,750]);i=min(2,int(u));return mix(unit('SkirtRib_'+side+'_0'+str(i+1)),unit('SkirtRib_'+side+'_0'+str(i+2)),u-i)
  ob=w.finish('R5 斜裁长飘带.'+side,tails);mod=ob.modifiers.new('缎面厚度','SOLIDIFY');mod.thickness=.0018;mod.offset=0

