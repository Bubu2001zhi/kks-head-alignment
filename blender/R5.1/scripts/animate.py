"""Make the existing greeting usable as an animation test and leave the main file free to pose."""
from project import *
from math import radians,pi,sin,cos

def key(p,path,frame):
    p.keyframe_insert(data_path=path,frame=frame,group=p.name)

def face_pose(O,S):
    shapes={}
    for name in ['o_head','o_eyeline_up','o_eyeline_low','o_sclera_L','o_sclera_R','o_noseline']:
        o=O[name];k=o.data.shape_keys
        if not k:continue
        for sub in list(k.key_blocks)[1:]:
            blink=sub.name.startswith('eye_') and sub.name.endswith('00_def_cl')
            smile=sub.name.startswith('kuti_') and sub.name.endswith('00_egao_op')
            happy=sub.name.startswith('eye_') and sub.name.endswith('00_egao_cl')
            if not any([blink,smile,happy]): continue
            if blink:keys=[(1,0),(9,0),(11,1),(12,.94),(15,0),(59,0),(61,1),(62,.88),(65,0),(91,0),(93,1),(94,.9),(97,0),(121,0)]
            if smile:keys=[(1,0),(9,0),(20,.19),(29,.39),(36,.62),(43,.44),(51,.17),(62,.02),(74,.11),(85,.09),(94,.025),(105,.105),(114,.08),(121,0)]
            if happy:keys=[(1,0),(25,0),(30,.12),(33,.48),(36,1),(40,.99),(45,.14),(50,0),(121,0)]
            shapes.setdefault(name,[]).append(sub.name)
            for frame,value in keys:
                sub.value=value;sub.keyframe_insert(data_path='value',frame=frame,group='眨眼与微笑')
        if k.animation_data and k.animation_data.action:
            k.animation_data.action.name='R5.1 · 表情 · '+name
    S.frame_set(1);return shapes

def wave(A,S):
    P=A.pose.bones
    # Two arcs, eased at either end. Limit ulnar deviation and let the elbow lead the hand.
    for f,ex,ey,ez,wx,wy,wz in [(22,-22,-18,33,-4,1,5),(25,-43,-21,49,-9,8,8),(29,-56,-24,61,-11,-6,12),(34,-57,-23,47,-10,15,5),(39,-53,-22,59,-12,-6,14),(45,-46,-21,43,-9,13,6),(50,-20,-15,28,-4,3,4)]:
        for n,r in [('cf_j_forearm01_L',(ex,ey,ez)),('cf_j_hand_L',(wx,wy,wz))]:
            p=P[n];p.rotation_euler=tuple(radians(v)for v in r);key(p,'rotation_euler',f)
    # Remove only the former two keyed extremes on the two resampled controls.
    action=A.animation_data.action
    for curve in action.layers[0].strips[0].channelbags[0].fcurves:
        if curve.data_path not in ['pose.bones["cf_j_forearm01_L"].rotation_euler','pose.bones["cf_j_hand_L"].rotation_euler']:continue
        for point in list(curve.keyframe_points)[::-1]:
            if int(point.co[0]) in (32,43):curve.keyframe_points.remove(point)
        curve.update()
    for f,w in [(1,0),(16,.18),(25,.78),(32,1.),(43,.88),(55,.12),(65,0),(121,0)]:
        for finger,deg in [('index',-6.),('middle',-1.7),('ring',2.7),('little',7.4)]:
            p=P['cf_j_'+finger+'01_L'];p.rotation_euler[1]=radians(w*deg);p.keyframe_insert(data_path='rotation_euler',index=1,frame=f,group=p.name)
    for side,sg in [('L',1),('R',-1)]:
        for f,w in [(1,0),(15,.04),(21,.25),(30,1.),(35,.76),(40,.9),(46,.55),(57,.02),(66,0),(121,0)]:
            p=P['Acc_Ear'+side+'_01'];p.rotation_euler[2]=radians(-sg*w*(3.35 if sg==1 else 1.95));p.keyframe_insert(data_path='rotation_euler',index=2,frame=f,group=p.name)
    S.frame_set(1)

def support(A,S):
    P=A.pose.bones;hip=P['cf_j_hips'];M=A.matrix_world;mi=M.to_3x3().inverted()
    def sample(f):
        S.frame_set(f);C.view_layer.update();return {p.name:p.matrix.copy() for p in P if p.name.startswith(('cf_j_leg03','cf_j_hips','cf_j_thigh00'))}
    F=range(60,122);base={f:sample(f)for f in F};S.frame_set(1)
    # Ankle positions from the imported planted stance. Preserve the original lifted foot in the swing phase.
    table={}
    for f in F:
        # Keep the support leg straight. Weight transfers before toe-off and finishes on landing.
        swing='L' if f<94 else 'R';foot='R' if swing=='L' else 'L';sg=1 if swing=='L' else -1
        u=sm(60,76,f)*sm(93,84,f) if f<94 else sm(93,103,f)*sm(121,110,f)
        p=P['cf_j_thigh00_'+foot];ank=P['cf_j_leg03_'+foot];src=base[f]
        m=src[p.name].copy();a=m.translation.copy();a0=src[ank.name].translation;delta=Matrix.Rotation(radians(3.5*sg*u),4,'Z');d=a0-a-delta.to_3x3()@(a0-a)
        table[f]=(p.name,ank.name,d,Matrix.Translation(a+d)@delta@Matrix.Translation(-a)@m,src[ank.name])
    for f in F:
        S.frame_set(f);n,k,d,m,ma=table[f];H=base[f][hip.name].copy();H.translation+=d;hip.matrix=H;key(hip,'location',f);C.view_layer.update()
        p=P[n];p.matrix=m;key(p,'rotation_euler',f);C.view_layer.update();ank=P[k];ank.matrix=ma;key(ank,'rotation_euler',f);C.view_layer.update()
    S.frame_set(1);C.view_layer.update()

def animate(O,A,S):
    wave(A,S);support(A,S);tail_pose(A,S);shapes=face_pose(O,S)
    A.animation_data.action.name='R5.1 · 招手、笑眼与左右抬膝';A.animation_data.action.use_fake_user=True
    for m in list(S.timeline_markers):
        if m.frame in [32,43,80,107]:m.name={32:'招手',43:'回摆',80:'左抬膝',107:'右抬膝'}[m.frame]
    S.timeline_markers.new('笑眼',frame=36);S.timeline_markers.new('眨眼',frame=61);S.frame_set(1);C.view_layer.update();return shapes

def detach(O,A,S):
    S.frame_set(1);C.view_layer.update();A.animation_data.action=None
    for o in O:
        if o.type!='MESH' or o.data.shape_keys is None or not o.name.startswith('o_'):continue
        k=o.data.shape_keys
        if k.animation_data and k.animation_data.action:
            k.animation_data.action=None
    S.timeline_markers.clear();S.frame_set(1);C.view_layer.update()

def tail_pose(A,S):
    # Preserve the brush shape and use the second caudal link to aim the tip down, as in the profile sheet.
    P=A.pose.bones;p=P['Tail_02'];table={}
    for f in (1,10,16,24,32,39,43,51,55,65,71,80,87,93,100,107,114,121):
        S.frame_set(f);C.view_layer.update();m=p.matrix.copy();v=m.translation.copy();a=(f-1)/120.
        rot=Matrix.Rotation(radians(-16.5+1.9*sin(2*pi*a*2)),4,'X')@Matrix.Rotation(radians(2.35*sin(2*pi*a*3)),4,'Y')
        mat=Matrix.Translation(v)@rot@Matrix.Translation(-v)@m;p.matrix=mat;table[f]=p.rotation_euler.copy()
    for f,r in table.items():p.rotation_euler=r;key(p,'rotation_euler',f)
    S.frame_set(1);C.view_layer.update()
