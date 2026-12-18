import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from project import *
S=None

def match(A,S,tune=True):
    P=A.pose.bones;M=A.matrix_world;S.frame_set(1);C.view_layer.update()
    orig={n:p.matrix.copy()for n,p in P.items()}
    desc=[]
    for side in ['L','R']:
        for mode,limb in [('Arm',['arm00','forearm01','hand']),('Leg',['thigh00','leg01','leg03'])]:
            n=[f'cf_j_{b}_{side}' for b in limb];d=mode+'.'+side;goal=P['IK.'+d];pole=P['Pole.'+d]
            a,b,c=[orig[j].translation.copy() for j in n];ax=(c-a).normalized();spin=((b-a)-ax.dot(b-a)*ax).normalized();mat=pole.matrix.copy();mat.translation=b+spin*(.455 if mode=='Leg'else .405);pole.matrix=mat;desc.append((d,n))
            print('axis',d,np.round(M.to_3x3()@spin,3),'pole',np.round(M@mat.translation,3))
    C.view_layer.update()
    for d,n in desc:A['IK '+d]=1.
    A.update_tag();C.view_layer.update()
    for iteration in range(2):
        for d,n in desc:
            for name in n:
                m=orig[name];new=P[name].matrix;print(iteration,d,name,'mm',round(1000*(m.translation-new.translation).length,5),'deg',round(math.degrees(m.to_quaternion().rotation_difference(new.to_quaternion()).angle),5))
        if iteration==0 and tune:
            for d,n in desc:
                for name in n[:2]:
                    follower=P['MCH.Follow.'+name];mat=orig[name].copy();mat.translation=follower.matrix.translation;follower.matrix=mat
            C.view_layer.update()
    for d,n in desc:A['IK '+d]=0.
    A.update_tag();C.view_layer.update()
    return desc

def test(A,S,desc):
    P=A.pose.bones;M=A.matrix_world
    S.frame_set(1);A.animation_data.action=None;C.view_layer.update()
    for side,sg in [('L',1),('R',-1)]:
        for d,n in desc:
            if d[-1]!=side:continue
            A['IK '+d]=1.;p=P['IK.'+d];delta=(-.115*sg,-.23,-.1)if d.startswith('Arm')else(0,-.18,.116)
            p.location=p.bone.matrix_local.to_3x3().inverted()@M.to_3x3().inverted()@Vector(delta);A.update_tag();C.view_layer.update();print('trial',d,'mm',(p.head-P[n[-1]].head).length*1000,'mid',np.round(M@P[n[1]].head,3))
if __name__=='__main__':
    O,A,S=load(DEMO);d=match(A,S);test(A,S,d)

def target_rotation(A,S):
    S.frame_set(1);C.view_layer.update();P=A.pose.bones;targets=[]
    for side in ['L','R']:
        for mode,eff in [('Arm','hand'),('Leg','leg03')]:
            d=mode+'.'+side;name='cf_j_'+eff+'_'+side;targets.append((d,name,P[name].matrix.copy()))
    C.view_layer.objects.active=A;A.select_set(True);bpy.ops.object.mode_set(mode='EDIT');B=A.data.edit_bones
    for d,name,mat in targets:
        p=B.new('MCH.Orient.'+d);p.parent=B['IK.'+d];p.use_deform=False;p.head=B['IK.'+d].head;p.tail=p.head+Vector((0,.055,0));mat.translation=p.head;p.matrix=mat;p.length=.055
    bpy.ops.object.mode_set(mode='OBJECT');P=A.pose.bones;group=next(c for c in A.data.collections if c.name.startswith('09'))
    for d,name,mat in targets:
        ctrl=P['IK.'+d];ctrl.custom_shape=D.objects['WGT · box'];ctrl.custom_shape_scale_xyz=(.054,.054,.054)
        b=A.data.bones['MCH.Orient.'+d];[g.unassign(b)for g in list(b.collections)];group.assign(b)
        co=P[name].constraints.new('COPY_ROTATION');co.name='R5.1 · 末端朝向 '+d;co.target=A;co.subtarget=b.name;co.target_space=co.owner_space='POSE'
        dr=co.driver_add('influence').driver;dr.type='SCRIPTED';dr.expression='ik';v=dr.variables.new();v.name='ik';v.type='SINGLE_PROP';v.targets[0].id=A;v.targets[0].data_path='["IK '+d+'"]'
        A.id_properties_ui('IK '+d).update(description='0 使用 FK，1 用 IK.'+d+' 控制位置和朝向。Pole.'+d+' 控制弯曲方向。',min=0.,max=1.,default=0.)
    A.id_properties_ui('Skirt Follow').update(min=0.,max=1.,default=1.,description='0 只使用手动裙骨，1 叠加大腿抬起和侧展。')
    C.view_layer.update()
