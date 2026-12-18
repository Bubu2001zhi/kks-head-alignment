"""Non-destructive finishing pass over the interrupted R5 file. All dimensions in mm."""
from project import *
from math import radians,cos,sin,pi,exp,atan2
import sew

def garment_fit(O,A):
    # Leave the sleeve seat in place. Create extra clearance at the fluted wrist end.
    o=O['R5 袖口 · 双针罗纹'];v=xyz(o);r=v[:,1:]-[29.,1413.]
    u=np.clip((abs(v[:,0])-578.)/31.,0.,1.);u=u*u*(3-2*u)
    v[:,1:]+=r*(1.88*u/np.maximum(1,np.linalg.norm(r,axis=1)))[:,None];put(o,v)
    # The tiny attachment loop stays inside the collar. Bring the swinging bell forward.
    o=O['Acc_KKS_Bell'];v=xyz(o);v[:,1]-=np.array([9.6*sm(1475,1459,z) for z in v[:,2]]);put(o,v)
    # Refit the centre of the bow to the curved back of the jacket.
    o=O['Cloth_Maid_BackBow'];v=xyz(o);x,y,z=v.T.copy();v[:,0]=x*.87
    v[:,2]=1128+(z-1128)*.84+14
    v[:,1]=np.interp(v[:,2],[1070,1090,1115,1145,1170,1198],[171,158,141,123,119,116])+.44*(y-155)-.00165*x*x
    put(o,v)
    # R5 carried a double contour where the waist ties met the jacket. Keep the ribbon tails behind the side seam.
    for side in ('L','R'):
        o=O['R5 斜裁长飘带.'+side];v=xyz(o)
        for p in v:
            x,y,z=p;t=sm(1110,959,z)*sm(741,905,z);p[1]+=np.interp(z,[720,850,920,965,997,1025,1050,1070,1090,1110,1125],[0,3,7,11,17,26,34,36,29,15,0]);p[0]+=math.copysign(7.*t,x)
        put(o,v)
    # Preserve the temple and front meshes. Round the back locks outward above the shoulders.
    for side,sign in (('L',1),('R',-1)):
        for part in ('Pony','Inner','Wave','Outer'):
            o=O['R3_'+part+'.'+side];v=xyz(o)
            for p in v:
                x,y,z=p
                if part=='Pony':
                    p[1]+=sm(1608,1460,z)*31.+sm(1410,1240,z)*25.
                else:
                    p[1]+=sm(1562,1402,z)*{'Inner':14.,'Wave':17.,'Outer':12.}[part]*sm(1010,1250,z)
                    p[1]+=sm(1360,1150,z)*sm(938,1060,z)*{'Inner':24.,'Wave':15.,'Outer':7.}[part]
                    p[0]+=sign*sm(1155,942,z)*{'Inner':21.,'Wave':17.,'Outer':5.}[part]
            put(o,v)
    C.view_layer.update()

def hair_balance(A):
    # A free parent on the long back locks stabilises root rotation. The existing hair chains stay editable.
    A.hide_set(False);C.view_layer.objects.active=A;A.select_set(True);bpy.ops.object.mode_set(mode='EDIT');B=A.data.edit_bones
    pairs=[]
    for part in ('Inner','Wave','Outer','Pony'):
        for side in ('L','R'):
            key=part+'.'+side;first=B['R3.'+key+'.01'];first.use_connect=False
            for prefix,par in [('MCH.Drape.','cf_j_head'),('MCH.Level.','cf_j_waist02')]:
                bone=B.new(prefix+key);bone.parent=B[par];bone.use_deform=False;bone.head=first.head;bone.tail=bone.head+Vector((0,-.06,0));bone.roll=0
            first.parent=B['MCH.Drape.'+key];pairs.append(key)
    bpy.ops.object.mode_set(mode='OBJECT');A['Hair Settle']=.89;A.id_properties_ui('Hair Settle').update(min=0.,max=1.,default=.89,description='长发随躯干保持垂落的比例。调到 0 可恢复完整随头转动。')
    group=next(c for c in A.data.collections if c.name.startswith('09'))
    for k in pairs:
        for prefix in ['MCH.Drape.','MCH.Level.']:
            b=A.data.bones[prefix+k];[q.unassign(b)for q in list(b.collections)];group.assign(b)
        p=A.pose.bones['MCH.Drape.'+k]
        for kind,fac in [('COPY_ROTATION',1.),('COPY_LOCATION',.61 if 'Pony' not in k else .27)]:
            co=p.constraints.new(kind);co.name='R5.1 · 长发垂落';co.target=A;co.subtarget='MCH.Level.'+k;co.target_space=co.owner_space='POSE'
            dr=co.driver_add('influence').driver;dr.type='SCRIPTED';a=dr.variables.new();a.name='drape';a.type='SINGLE_PROP';a.targets[0].id=A;a.targets[0].data_path='["Hair Settle"]';dr.expression=f'drape*{fac}'
    C.view_layer.update()

def enhance_materials(O):
    # Read the user's CMB Endfield templates, then connect both local hair maps, each through its own UV.
    from ef import upgrade
    fringe=O['R3_Fringe.L'].active_material
    face,hair=upgrade(O);bangs=hair.copy();bangs.name='R5.1 · EF_Ruri_Hair ｜ 中分刘海';hair.name='R5.1 · EF_Ruri_Hair ｜ 香槟金长发';face.name='R5.1 · EF_Ruri_Face ｜ KKS 眉眼'
    bangs.node_tree.nodes['Image Texture'].image=fringe.node_tree.nodes['Image Texture'].image
    for side in 'LR':
        o=O['R3_Fringe.'+side];o.data.materials[0]=bangs
        if 'UV1' not in o.data.uv_layers:o.data.uv_layers.new(name='UV1')
    fringe.use_fake_user=True
    for m,col in [(hair,(.89,.79,.835)),(bangs,(.924,.847,.925))]:
        t=m.node_tree;tex=t.nodes['Image Texture'];links=list(tex.outputs[0].links);n=t.nodes.new('ShaderNodeVectorMath');n.operation='MULTIPLY';n.label='香槟金 · 丝缎染色';n.location=tex.location+Vector((270,40));n.inputs[1].default_value=col
        t.links.new(tex.outputs[0],n.inputs[0]);
        for l in links:t.links.new(n.outputs[0],l.to_socket)
        for g in t.nodes:
            if g.type!='GROUP':continue
            for i in g.inputs:
                if i.is_linked:continue
                if i.name=='_AnisotropyIntensity':i.default_value=1.7
                if i.name=='_UseBumpMap':i.default_value=0.
                if i.name=='_ColorAdjustmentSaturation':i.default_value=.90
    C.view_layer.update()

def assemble(O,A,S):
    S.frame_set(1);garment_fit(O,A);hair_balance(A);enhance_materials(O);S.frame_set(1);C.view_layer.update()
    sew.rig=A;sew.coll=next(c for c in D.collections if c.name.startswith('04 '));zip_fit(O,A);neckline(O,A);knit_shade(O);C.view_layer.update()

def zip_fit(O,A):
    coat=O['Cloth_Coat'];cv=xyz(coat);group=set(islands(coat)[0]);e=np.array([edge.vertices[:] for edge in coat.data.edges if edge.vertices[0] in group]);a=cv[e[:,0]];b=cv[e[:,1]];q=O['R5 拉链 · 翻领与口袋'];V=xyz(q);G=islands(q);out=V.copy()
    # Fit the tape to frontal sections, excluding sleeves and the opposite side of the open lapel.
    for sign,idx in [(-1,0),(1,1)]:
        start=min(G[idx]);cent=V[start:start+1180].reshape(-1,10,3).mean(axis=1);path=[]
        for x,y,z in cent:
            ok=((a[:,2]<z)!=(b[:,2]<z))&(a[:,0]*sign>80)&(a[:,1]<25)
            pa=a[ok];pb=b[ok];p=pa+(pb-pa)*((z-pa[:,2])/(pb[:,2]-pa[:,2]))[:,None]
            eps=.55 if z<1150 else .8
            cost=(p[:,0]-x)**2*eps+(p[:,1]-y)**2;h=p[cost.argmin()].copy();h[1]-=1.58
            path.append(h)
        path=np.array(path);offset=path-cent
        for j in [0,1]:
            for _ in range(3):offset[:,j]=np.convolve(np.pad(offset[:,j],3,mode='edge'),np.array([1,2,3,4,3,2,1])/16,'valid')
        ids=np.flatnonzero(V[:,0]*sign>0);ids=ids[~np.isin(ids,np.hstack(G[4:8]))]
        for j in [0,1]:out[ids,j]+=np.interp(V[ids,2],cent[:,2],offset[:,j])
    put(q,out);bind(q,[sew.jacket(*p)for p in out])
    # The same dye remains on the sleeve and pocket piping. A single slider anchors the open zip.
    w=Sew();silver=D.materials['R5 · 磨砂银'];ink=D.materials['R5 · 碳黑滚边'];
    ids=G[1];c=out[ids][abs(out[ids,2]-986)<3].mean(0);c=Vector(c)+Vector((0,-6.,0))
    u=Vector((.97,.02,.25));v=Vector((-.25,.03,.97));normal=Vector((0,-1,0));w.bead(c,6.6*u,8.2*v,3.2*normal,silver,16,10)
    w.bead(c+.6*v+2.65*normal,3.4*u,4.1*v,1.2*normal,ink,16,10)
    p=c+5*normal-9*v
    w.tube([p+u*(4.35*math.copysign(abs(cos(t))**.57,cos(t)))+v*(10.8*math.copysign(abs(sin(t))**.57,sin(t)))for t in np.linspace(0,2*pi,40,endpoint=False)],1.38,silver,9,True)
    w.finish('R5.1 拉片 · 哑光银',sew.jacket)

def neckline(O,A):
    # Route the halter across the front of the bodice. Retain its side/back attachment points and UVs.
    o=O['Cloth_Maid_Bodice'];g=islands(o);v=xyz(o);a=geom(O['o_body_a_0'])[0]
    for i in g[1]+g[3]:
        x,y,z=v[i];sg=1 if x>0 else -1
        if abs(x)<64 or z<1340:continue
        q=sm(27.,-3.,y)*sm(64.,74.,abs(x))
        x2=x-sg*q*np.interp(z,[1344,1360,1385,1415,1452],[32.,35.,37.,39.,41.])
        y2=y-q*np.interp(z,[1344,1355,1365,1375,1385,1395,1405,1415,1425,1435,1445,1455],[48.,47.,43.,35.,29.,22.,16.,12.,10.,11.,14.,17.])
        new=a.ray_cast((x2,-300,z),(0,1,0))[0]
        if new is not None and q>.01:y2=min(y2,new.y-2.8*q-.6)
        v[i,0]=x2;v[i,1]=y2
    put(o,v)

def knit_shade(O):
    # A low-frequency crease follows the hanging apron fabric, independent of the UV atlas.
    for k,title in [('Cloth_Maid_Apron','围裙 · 褶影'),('Cloth_Coat','夹克 · 收口罗纹')]:
        o=O[k];v=xyz(o);att=o.data.attributes.new('R51_Fold','FLOAT','POINT');values=[]
        for x,y,z in v:
            if 'Apron' in k:
                a=sm(1160,1125,z)*sm(968,1027,z)*sm(134,83,abs(x))*sm(-88,-119,y)
                zz=z-1091-.0038*(x-4)**2
                t=1+a*(.035*sin(zz*.143)-.163*exp(-((zz-23.)/6.6)**2)-.117*exp(-((zz+9.)/10.)**2)-.075*exp(-((abs(x)-73.-.18*(1100-z))/9.)**2))
            else:
                q=sm(1000.,980.,z)*sm(942.,952.,z)
                t=1-q*.24-.14*exp(-((z-983)/3.)**2)
            values.append(t)
        att.data.foreach_set('value',np.array(values,dtype='f'))
        mat=o.data.materials[0];t=mat.node_tree;tex=t.nodes['Image Texture'];old=list(tex.outputs[0].links);attr=t.nodes.new('ShaderNodeAttribute');attr.attribute_name=att.name;attr.label=title;attr.location=tex.location+Vector((0,-310));n=t.nodes.new('ShaderNodeVectorMath');n.operation='SCALE';n.location=tex.location+Vector((290,30));n.label=title;t.links.new(attr.outputs['Fac'],n.inputs['Scale']);t.links.new(tex.outputs[0],n.inputs[0]);
        for l in old:t.links.new(n.outputs[0],l.to_socket)
    o=O['Cloth_StirrupSocks'];m=o.data.materials[0];N=m.node_tree.nodes
    for n in (N['Principled BSDF'],N['Principled BSDF.001']):n.inputs['Subsurface Weight'].default_value=.035
    N['Principled BSDF'].inputs['Emission Strength'].default_value=.945;N['Principled BSDF.001'].inputs['Emission Strength'].default_value=.815
    N['Principled BSDF'].inputs['Roughness'].default_value=.41;N['Principled BSDF'].inputs['Coat Weight'].default_value=.125
    N['RGB.001'].outputs[0].default_value=(.929,.908,.94,1);N['Principled BSDF'].inputs['Emission Color'].default_value=(.914,.898,.932,1)
    N['Math.008'].inputs[2].default_value=.57;N['Value'].outputs[0].default_value=460;N['Bump'].inputs['Strength'].default_value=.065
    for j,col,em in [(1,(.69,.658,.687),.895),(2,(.974,.948,.968),.915)]:
        n=o.data.materials[j].node_tree.nodes['Principled BSDF'];n.inputs['Emission Strength'].default_value=em;n.inputs['Emission Color'].default_value=(*col,1);n.inputs['Base Color'].default_value=(*col,1)


