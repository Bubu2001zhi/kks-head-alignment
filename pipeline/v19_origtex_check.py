# -*- coding: utf-8 -*-
r'''Test: v18 geometry (v18 npz) + ORIGINAL v6/Endfield-style textures (liangzai_*.png from endfield_renders), rendered with hair.'''
import os, sys, time
import numpy as np
from PIL import Image, ImageDraw
import bpy
from mathutils import Vector
t0=time.time()
ADDON_PARENT = os.path.expandvars(r'%APPDATA%\Blender Foundation\Blender\5.3\scripts\addons')
if ADDON_PARENT not in sys.path: sys.path.insert(0, ADDON_PARENT)
from character_material_bridge_user import lighting as cmb_lighting, rig_runtime as cmb_rig, world_tint as cmb_world_tint

SRC = os.path.expandvars(r'${KKS_MODEL_DIR}\靓仔全套_终末地渲染.blend')
SOLVED = os.path.expandvars(r'${CHARAKURU_WORK}\kk_extracted\liangzai_solved_head_v18.npz')
OUT = os.path.expandvars(r'${KKS_MODEL_DIR}\endfield_renders')
TEX_ORIG = os.path.expandvars(r'${KKS_MODEL_DIR}\endfield_renders')
HEAD_MESH_NAMES = ['o_head','o_eyeline_up','o_eyeline_low','o_eyebrow','o_iris_L','o_iris_R','o_sclera_L','o_sclera_R','o_noseline']

bpy.ops.wm.open_mainfile(filepath=SRC)
scene = bpy.context.scene
solved = np.load(SOLVED, allow_pickle=True)
for nm in HEAD_MESH_NAMES:
    ob = bpy.data.objects.get(nm)
    if not ob or f'{nm}__verts' not in solved: continue
    verts_w = solved[f'{nm}__verts'].astype(np.float64)
    if ob.data.shape_keys:
        for kb in list(ob.data.shape_keys.key_blocks)[::-1]: ob.shape_key_remove(kb)
    inv_mw = ob.matrix_world.inverted()
    local_cos = np.array([list(inv_mw @ Vector(p)) for p in verts_w], dtype=np.float32)
    ob.data.vertices.foreach_set('co', local_cos.ravel()); ob.data.update()
    sn_key = f'{nm}__shape_names'
    if sn_key in solved:
        snames = [str(s) for s in solved[sn_key]]
        if len(snames) > 0:
            ob.shape_key_add(name='Basis', from_mix=False)
            rot3 = np.array(inv_mw.to_3x3(), dtype=np.float32)
            for ki, sname in enumerate(snames):
                kb = ob.shape_key_add(name=sname, from_mix=False)
                idxs = solved[f'{nm}__sk_idx_{ki}']; dels_w = solved[f'{nm}__sk_del_{ki}']
                co_arr = local_cos.copy()
                if len(idxs): co_arr[idxs] += dels_w.astype(np.float32) @ rot3.T
                kb.data.foreach_set('co', co_arr.ravel()); kb.value = 0.0
    for poly in ob.data.polygons: poly.use_smooth = True
    ob.data.update()
print('swapped head meshes into v18 geometry')

# Hide body/clothes/tail, keep hair + accessories
for o in bpy.data.objects:
    if o.name.startswith('Cloth_') or o.name == 'o_body_a_0' or o.name.startswith('Tail_') or o.name in ('Acc_Coat_Zipper','Acc_SockBow_R') or o.name.startswith('Backup_'):
        o.hide_render = True; o.hide_viewport = True

bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
try:
    cmb_lighting.initialize(scene); deps = bpy.context.evaluated_depsgraph_get()
    cmb_world_tint.invalidate_receivers(scene); cmb_world_tint.synchronize(scene, deps, receivers=True)
    cmb_rig.sync_scene(scene, deps); cmb_lighting.sync_scene(scene, deps, for_render=True, force=True)
except Exception as e: print('[Warn] CMB sync skipped:', e)

cam_o = bpy.data.objects.get('_EF_Camera')
if cam_o is None:
    cam_data=bpy.data.cameras.new('_EF_Camera'); cam_o=bpy.data.objects.new('_EF_Camera', cam_data); scene.collection.objects.link(cam_o)
scene.camera = cam_o
scene.render.image_settings.file_format='PNG'; scene.render.film_transparent=True; scene.render.image_settings.color_mode='RGBA'
def render_persp(loc, target, out_path, res=900, lens=85.0):
    cam_o.data.type='PERSP'; cam_o.data.lens=lens; cam_o.location=Vector(loc)
    cam_o.rotation_euler=(Vector(target)-cam_o.location).to_track_quat('-Z','Y').to_euler()
    scene.render.resolution_x=res; scene.render.resolution_y=res; scene.render.resolution_percentage=100
    bpy.context.view_layer.update(); scene.render.filepath=out_path
    bpy.ops.render.render(write_still=True)
head_c=(0.0,-0.01,1.60)
p_front=os.path.join(OUT,'_v19t_front.png'); p_45=os.path.join(OUT,'_v19t_45.png'); p_side=os.path.join(OUT,'_v19t_90.png')
render_persp((0.0,-0.62,1.60), head_c, p_front)
render_persp((0.44,-0.50,1.63), head_c, p_45)
render_persp((0.62,0.0,1.60), head_c, p_side)
def comp(rgba, bg=(232,232,236)):
    arr=np.asarray(Image.open(rgba).convert('RGBA'),dtype=np.float32)/255.0
    b=np.array(bg,dtype=np.float32)[None,None,:]/255.0
    return Image.fromarray((np.clip(arr[:,:,:3]*arr[:,:,3:4]+b*(1-arr[:,:,3:4]),0,1)*255).astype(np.uint8),'RGB')
SM=760
sheet=Image.new('RGB',(SM*3+40, SM+50),(20,22,28))
for i,(p,lb) in enumerate([(p_front,'v18 geo + ORIGINAL textures (front)'),(p_45,'v18 geo + ORIGINAL textures (3/4)'),(p_side,'v18 geo + ORIGINAL textures (90)')]):
    sheet.paste(comp(p).resize((SM,SM),Image.Resampling.LANCZOS),(i*(SM+14)+8,44))
    ImageDraw.Draw(sheet).text((i*(SM+14)+16,14), lb, fill=(235,240,248))
sheet.save(os.path.join(OUT,'18_v18geo_original_textures_check.png'))
print('saved 18_v18geo_original_textures_check.png in %.1fs' % (time.time()-t0))
