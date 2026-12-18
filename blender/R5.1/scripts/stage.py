from project import *
from math import sin,cos,pi

def stage(O,A,S):
    coll=D.collections.new('10  ·  摄影棚    /    Studio');S.collection.children.link(coll)
    # Camera-only seamless studio backdrop with a soft, real-world contact attenuation below each ankle.
    z=.0133;verts=[];faces=[];N=80
    for radius,h in [(3.,z),(4.,z),(4.46,.115),(4.76,.39),(4.95,.7),(5.,1.),(5.,8.)]:
        for j in range(N):verts.append((radius*cos(2*pi*j/N),radius*sin(2*pi*j/N),h))
    faces.append(tuple(range(N)))
    for i in range(6):
        for j in range(N):
            k=(j+1)%N;faces.append((i*N+j,(i+1)*N+j,(i+1)*N+k,i*N+k))
    me=D.meshes.new('无缝背景');me.from_pydata(verts,[],faces);me.update();obj=D.objects.new('Studio · 无缝背景与接地影',me);coll.objects.link(obj);obj.hide_select=True;obj.visible_shadow=False;obj.visible_diffuse=False;obj.visible_glossy=False;obj.hide_set(True)
    m=D.materials.new('Studio · 雾蓝 / 暖灰');m.use_nodes=True;me.materials.append(m);t=m.node_tree;N=t.nodes;N.clear();link=t.links.new
    def new(kind,x,y,title=''):
        n=N.new('ShaderNode'+kind);n.location=x,y;n.label=title
        if title:n.name=title
        return n
    def apply(input,value):
        if isinstance(value,bpy.types.NodeSocket):link(value,input)
        else:input.default_value=value
    def vec(operation,a,b,x,y):
        n=new('VectorMath',x,y);n.operation=operation;apply(n.inputs[0],a)
        if operation not in ['LENGTH','NORMALIZE']:apply(n.inputs['Scale' if operation=='SCALE' else 1],b)
        return n.outputs['Value' if operation in ['LENGTH','DOT_PRODUCT','DISTANCE'] else 'Vector']
    def num(op,a,b,x,y,clamp=False):
        n=new('Math',x,y);n.operation=op;apply(n.inputs[0],a);apply(n.inputs[1],b);n.use_clamp=clamp;return n.outputs[0]
    tex=new('TexCoord',-1420,840,'取景框');grad=vec('SUBTRACT',tex.outputs['Window'],(.493,.555,0),-1190,820);grad=vec('MULTIPLY',grad,(.85,1,0),-975,820);grad=vec('LENGTH',grad,None,-760,820)
    ramp=new('ValToRGB',-480,820,'摄影棚 · 径向渐变');ramp.color_ramp.interpolation='EASE';u,v=ramp.color_ramp.elements;u.position=.045;v.position=.79;u.color=(.192,.27,.375,1);v.color=(.034,.052,.088,1);link(grad,ramp.inputs[0]);
    warm=new('ValToRGB',-480,1170,'暖灰 · 人设对照');warm.color_ramp.interpolation='EASE';u,v=warm.color_ramp.elements;u.position=.1;v.position=.83;u.color=(.88,.831,.76,1);v.color=(.602,.56,.536,1);link(grad,warm.inputs[0])
    colors=new('MixRGB',-100,825,'背景切换 · 0 雾蓝 / 1 暖灰');colors.inputs[0].default_value=0.;link(ramp.outputs[0],colors.inputs[1]);link(warm.outputs[0],colors.inputs[2]);geo=new('NewGeometry',-1440,270,'地面坐标');pos=geo.outputs['Position']
    def shadow(base,width,falloff,x,y):
        a=vec('MULTIPLY',base,width,x,y);b=vec('DOT_PRODUCT',a,a,x+200,y);c=num('MULTIPLY',b,-1.,x+390,y);e=num('EXPONENT',c,0.,x+570,y);return num('MULTIPLY',e,falloff,x+750,y)
    # Broad weight and small foot contacts. Moving location references follow the display rig, including IK.
    a=vec('SUBTRACT',pos,(.097,.135,z),-1220,300);base=shadow(a,(2.56,3.73,11.5),.255,-1000,300)
    for i,side in enumerate(['L','R']):
        ref=D.objects.new('Studio · 足底.'+side,None);coll.objects.link(ref);ref.empty_display_type='PLAIN_AXES';ref.empty_display_size=.02;ref.hide_render=True;ref.hide_select=True;ref.hide_set(True)
        cc=ref.constraints.new('COPY_LOCATION');cc.target=A;cc.subtarget='cf_j_leg03_'+side;cc.target_space=cc.owner_space='WORLD'
        y=-60-450*i;tc=new('TexCoord',-1450,y,'踝点.'+side);tc.object=ref;a=vec('SUBTRACT',tc.outputs['Object'],(0,-.035,-.069),-1210,y)
        soft=shadow(a,(13.,6.8,18.),.4,-985,y);tight=shadow(a,(25.,9.25,38.),.42,-985,y-212)
        edge=num('ADD',soft,tight,-33,y);base=num('ADD',base,edge,215,y)
    w=num('SUBTRACT',1.,num('MINIMUM',base,.79,426,188),660,185);color=vec('SCALE',colors.outputs[0],w,861,725);emit=new('Emission',1080,725,'无缝背景');link(color,emit.inputs[0]);out=new('OutputMaterial',1310,725);link(emit.outputs[0],out.inputs[0]);C.view_layer.update()
    return obj

def background(warm=False):
    m=D.materials['Studio · 雾蓝 / 暖灰'];m.node_tree.nodes['背景切换 · 0 雾蓝 / 1 暖灰'].inputs[0].default_value=float(warm)
