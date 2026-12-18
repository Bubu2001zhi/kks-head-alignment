from common import *
from sew import sm
DIRECTIONS=['F','FL','L','BL','B','BR','R','FR']
def ctrl(name,typ='ring'):
 n=32;V=[];E=[]
 for k in range(3 if typ=='ball' else 1):
  a=len(V)
  for i in range(n):
   t=i*2*pi/n;p=[cos(t),sin(t),0] if typ=='flat' else [cos(t),0,sin(t)]
   if typ=='box':p=[(1 if x>=0 else -1)*abs(x)**.35 for x in p]
   V.append(p[k:]+p[:k]);E.append((a+i,a+(i+1)%n))
 mesh=D.meshes.new(name);mesh.from_pydata(V,E,[]);w=D.objects.new(name,mesh);widgets.objects.link(w);w.hide_render=True;w.hide_set(True);return w

def prop(a,k,v):
 a[k]=float(v);a.id_properties_ui(k).update(min=0.,max=1.,default=float(v))
def driver(owner,attr,index,expr,bones,propkey=None):
 d=(owner.driver_add(attr,index) if index>=0 else owner.driver_add(attr)).driver;d.type='SCRIPTED'
 for var,n,axis in bones:
  v=d.variables.new();v.name=var;v.type='TRANSFORMS';t=v.targets[0];t.id=rig;t.bone_target=n;t.transform_type='ROT_'+axis;t.transform_space='LOCAL_SPACE';t.rotation_mode='XYZ'
 if propkey:
  v=d.variables.new();v.name='f';v.type='SINGLE_PROP';v.targets[0].id=rig;v.targets[0].data_path='["'+propkey+'"]'
 d.expression=expr

def setup(A,S):
 global rig,widgets
 rig=A;widgets=D.collections.new('09  ·  控制器形状    /    Widgets');S.collection.children.link(widgets);widgets.hide_render=True
 W={s:ctrl('WGT · '+s,s)for s in ('ring','flat','box','ball')}
 bpy.ops.object.select_all(action='DESELECT');A.hide_set(False);A.select_set(True);C.view_layer.objects.active=A;A.show_in_front=True;A.data.display_type='STICK'
 A.animation_data_clear();S.frame_set(1);C.view_layer.update();bpy.ops.object.mode_set(mode='EDIT');B=A.data.edit_bones;M=A.matrix_world.inverted()
 def make(n,head,tail,parent=None):
  b=B.new(n);b.head=M@Vector(head);b.tail=M@Vector(tail);b.use_deform=False
  if parent:b.parent=B[parent]
  return b
 for j,d in enumerate(DIRECTIONS):
  n='Skirt_'+d+'_01';b=B[n];h=A.matrix_world@b.head
  q=make('AutoHem.'+d,h,h+Vector((0,.075,0)),'cf_j_waist02');q.align_roll(M.to_3x3()@Vector((0,0,1)));b.parent=q
 iks=[]
 for sg,side in ((1,'L'),(-1,'R')):
  for mode,names,par,offset in [('Leg',['thigh00','leg01','leg03'],'cf_j_waist02',(0,-.51,0)),('Arm',['arm00','forearm01','hand'],'cf_j_shoulder_'+side,(0,.39,-.28))]:
   names=['cf_j_'+s+'_'+side for s in names];a,b,c=[A.matrix_world@B[n].head for n in names];d=mode+'.'+side
   q=make('MCH.Upper.'+d,a,b,par);r=make('MCH.Lower.'+d,b,c,q.name);r.use_connect=True
   goal=make('IK.'+d,c,c+Vector((0,.1,0)),'cf_j_root');goal.align_roll(M.to_3x3()@Vector((0,0,1)))
   target=b+Vector(offset);pole=make('Pole.'+d,target,target+Vector((0,0,.06)),'cf_j_root')
   for i,(n,h) in enumerate(zip(names,(q,r))):
    t=make('MCH.Follow.'+n,a,b,h.name);t.matrix=B[n].matrix.copy();t.length=B[n].length
   iks.append((d,names,offset))
 bpy.ops.object.mode_set(mode='OBJECT');P=A.pose.bones;prop(A,'Skirt Follow',1)
 for j,d in enumerate(DIRECTIONS):
  p=P['AutoHem.'+d];p.rotation_mode='XYZ';ang=j*pi/4;x=sin(ang);y=cos(ang);side='L'if x>=0 else 'R';sign=-1 if x>0 else 1
  if abs(y)>.1:
   vs=[('a','cf_j_thigh00_L','X'),('b','cf_j_thigh00_R','X')];src='a' if x>.2 else 'b';q='-1'if y>0 else '1';v='max(0,'+q+'*a-0.095,'+q+'*b-0.095)' if abs(x)<.2 else 'max(0,'+q+'*'+src+'-0.055)';driver(p,'rotation_euler',0,'f*'+str(round(-.62*y,4))+'*min(1.38,'+v+')',vs,'Skirt Follow')
  if abs(x)>.1:driver(p,'rotation_euler',1,'f*'+str(round(-.69*x,4))+'*max(0,a*'+str(-sign)+'-0.06)',[('a','cf_j_thigh00_'+side,'Z')],'Skirt Follow')
 for d,names,offset in iks:
  k='IK '+d;prop(A,k,0);p=P['MCH.Lower.'+d];co=p.constraints.new('IK');co.target=A;co.subtarget='IK.'+d;co.pole_target=A;co.pole_subtarget='Pole.'+d;co.chain_count=2;co.use_stretch=False
  b=A.data.bones['MCH.Upper.'+d];axis=A.data.bones['MCH.Lower.'+d].tail_local-b.head_local;polevec=A.data.bones['Pole.'+d].head_local-b.head_local;normal=axis.cross(polevec);proj=normal.cross(b.vector);co.pole_angle=-pi/2
  for n in names[:2]:
   t=P[n].constraints.new('COPY_ROTATION');t.name='R5 · '+k;t.target=A;t.subtarget='MCH.Follow.'+n;t.target_space=t.owner_space='POSE';driver(t,'influence',-1,'f',[],k)
 setup_groups(A,W);C.view_layer.update()
 from sew import bind
 o=D.objects['Acc_KKS_Bell'];bind(o,[{o.vertex_groups[g.group].name:g.weight for g in v.groups}for v in o.data.vertices]);
 for d,names,offset in iks:
  h=P['IK.'+d];m=h.matrix.copy();m.translation=P[names[-1]].head;h.matrix=m
 C.view_layer.update()
def setup_groups(A,W):
 P=A.pose.bones
 for c in list(A.data.collections):A.data.collections.remove(c)
 G=[A.data.collections.new(name)for name in ('01 · 身体 FK','02 · 手指','03 · 裙摆八向','04 · 飘带与尾巴','05 · 耳朵与饰品','06 · 发束','07 · 手脚 IK','08 · KKS 形变','09 · 自动联动')]
 for i,g in enumerate(G):g.is_visible=i in [0,2,3]
 for p in P:
  k=p.name;g=7;shape='ball';r=.025;col='THEME04'
  if k.endswith(('_end','_End')):pass
  elif k.startswith(('MCH.','AutoHem.')):g=8
  elif k.startswith(('IK.','Pole.')):g=6;r=.062 if k.startswith('IK.') else .036;col='THEME03'
  elif k.startswith('Skirt_'):g=2;shape='flat';r=.032;col='THEME09'
  elif k.startswith(('SkirtRib_','Tail_')):g=3;r=.034 if k.startswith('Tail_') else .02;col='THEME03'
  elif k.startswith('R3.'):g=5;r=.014;col='THEME02'
  elif k.startswith('Acc_'):g=4;r=.016;col='THEME06'
  elif k.startswith(('cf_j_thumb','cf_j_index','cf_j_middle','cf_j_ring','cf_j_little')):g=1;r=.009;col='THEME05'
  elif k in ('cf_j_hips','cf_j_root','cf_j_spine01','cf_j_spine02','cf_j_spine03','cf_j_neck','cf_j_head','cf_j_waist01','cf_j_waist02'):
   g=0;shape='ring';r={'cf_j_hips':.197,'cf_j_root':.31,'cf_j_head':.168,'cf_j_neck':.068,'cf_j_spine01':.127,'cf_j_waist01':.154}.get(k,.157);col='THEME09'
  elif k.startswith(('cf_j_arm00_','cf_j_forearm01_','cf_j_hand_','cf_j_shoulder_','cf_j_thigh00_','cf_j_leg01_','cf_j_leg03_','cf_j_foot_','cf_j_toes_')):
   g=0;r=.044 if 'hand' not in k and 'foot' not in k else .028;col='THEME04' if k.endswith('L') else 'THEME02'
  G[g].assign(p.bone);p.bone.hide=False
  if g<7:
   p.rotation_mode='XYZ';p.custom_shape=W[shape];p.use_custom_shape_bone_size=False;p.custom_shape_scale_xyz=(r,r,r);p.bone.color.palette=col
 A.data.bones.active=A.data.bones['cf_j_hips']


