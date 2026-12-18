import sys,os
sys.path.insert(0,os.path.dirname(__file__))
from project import *
O,A,S=load();dg=C.evaluated_depsgraph_get();P=A.pose.bones
print('scene',S.name, S.frame_current, S.render.engine,S.view_settings.view_transform,S.view_settings.exposure,S.render.use_compositing,S.render.film_transparent,S.world.name, S.camera.name, S.camera.data.ortho_scale)
print('objects',[(o.name,o.type,o.hide_render,o.hide_get())for o in O if o.type!='MESH' and o.type!='CURVE'][:55]);print('collections',[(c.name,len(c.objects),c.hide_viewport,c.hide_render)for c in D.collections]);print('data',len(D.images),len(D.materials),len(D.node_groups),len(A.pose.bones));print('actions',[(a.name,a.users) for a in D.actions]);print('texts',list(D.texts.keys()))
print('bpy',bpy.app.version_string,'rigmat',A.matrix_world)
for name in ['o_head','o_sclera_L','o_iris_L','o_eyeline_up','o_eyebrow','o_eyeline_low']:
    keys=O[name].data.shape_keys
    if keys:print('shapes',name,len(keys.key_blocks),[(k.name,round(k.value,3)) for k in keys.key_blocks if k.value>.0001 or k.name.endswith(('00_def_cl','00_egao_cl','00_egao_op','00_winkl_op'))])
for o in O:
    if o.type!='MESH' or o.name.startswith('WGT'):continue
    V=xyz(o);a=xyz(o.evaluated_get(dg));print('object',o.name,'v',len(V),'bounds',np.rint(V.min(0)).astype(int),np.rint(V.max(0)).astype(int),'posed',np.rint(a.min(0)).astype(int),np.rint(a.max(0)).astype(int),'mods',[(m.type,m.show_viewport,m.show_render)for m in o.modifiers], 'mats', [m.name for m in o.data.materials if m], 'tex',[(n.image.name)for n in o.active_material.node_tree.nodes if n.type=='TEX_IMAGE'and n.image][:1] if o.active_material else [])
for k in ['Cloth_Coat','Cloth_StirrupSocks','Cloth_Maid_Apron','Cloth_Maid_Bodice','Cloth_Maid_BackBow','Cloth_Maid_Skirt','R5 袖口 · 双针罗纹','o_body_a_0','Acc_Ribbon_L','Acc_Ribbon_R']:
    o=O[k];V=xyz(o);G=islands(o);print('ISLANDS',o.name,len(G))
    for j,g in enumerate(G[:22]):
        a=V[g];print(j,len(g),*np.rint(a.min(0)).astype(int),'/',*np.rint(a.max(0)).astype(int))
print('P bones')
for p in P:
    if p.name.startswith(('cf_j_hand_L','cf_j_leg01_L','cf_j_arm00_L','cf_j_forearm01_L','cf_j_thigh00_L','cf_j_leg03_L','cf_j_root','cf_j_hips','Skirt_F_','SkirtRib_L','Tail_','IK.','Pole.','R3.Pony.L','cf_j_spine03','cf_j_shoulder_L')):
        print(p.name, p.parent.name if p.parent else None, p.rotation_mode,'rest',np.round((A.matrix_world@p.bone.head_local)*1000,2),'posed',np.round((A.matrix_world@p.head)*1000,2))
print('world',[(n.type,n.name,n.label) for n in S.world.node_tree.nodes]);print('post',[(n.type,n.name,n.label) for n in S.compositing_node_group.nodes][:30] if S.compositing_node_group else None)
for frame in [1,27,31,32,43,80,107]:
    S.frame_set(frame)
    ob=O['R5 袖口 · 双针罗纹'];vb=xyz(ob);b,B,F=geom(O['o_body_a_0'],dg);t,V,H=geom(ob,dg);pairs=t.overlap(b);br=xyz(O['o_body_a_0']);print('frame',frame,'ground',B[:,2].min(),'cuffs',len(pairs),'maxZ',B[:,2].max())
    if pairs:
        print('overlap',[(i,j) for i,j in pairs][:5]);ii=list({v for i,j in pairs for v in H[i]});jj=list({v for i,j in pairs for v in F[j]});print(np.round(vb[ii],2),np.round(br[jj],2))
    at=[((Vector(v)-p).dot(n),i)for i,v in enumerate(V)if (p:=b.find_nearest(v)[0]) is not None and (n:=b.find_nearest(v)[1]) is not None];print('near cuff',[(round(d,3),i,vb[i].round(1).tolist())for d,i in sorted(at)[:4]])
