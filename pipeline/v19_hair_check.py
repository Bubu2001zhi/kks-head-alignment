# -*- coding: utf-8 -*-
r'''v19_hair_check: load full-body KKS blend, replace head meshes with v18 solved npz, bind v18 textures, hide body/clothes/tail, render with hair & accessories visible.'''
import os, sys, json, time
import numpy as np
from PIL import Image, ImageDraw
import bpy
from mathutils import Vector
t0=time.time()
ADDON_PARENT = os.path.expandvars(r'%APPDATA%\Blender Foundation\Blender\5.3\scripts\addons')
if ADDON_PARENT not in sys.path: sys.path.insert(0, ADDON_PARENT)
from character_material_bridge_user import lighting as cmb_lighting, rig_runtime as cmb_rig, world_tint as cmb_world_tint

SRC_BLEND = os.path.expandvars(r'${KKS_MODEL_DIR}\靓仔全套_终末地渲染.blend')
SOLVED_NPZ = os.path.expandvars(r'${CHARAKURU_WORK}\kk_extracted\liangzai_solved_head_v18.npz')
OUT_DIR = os.path.expandvars(r'${KKS_MODEL_DIR}\endfield_renders')
TEX_DIR = os.path.join(OUT_DIR, 'v19_textures')
HEAD_MESH_NAMES = ['o_head','o_eyeline_up','o_eyeline_low','o_eyebrow','o_iris_L','o_iris_R','o_sclera_L','o_sclera_R','o_noseline']

bpy.ops.wm.open_mainfile(filepath=SRC_BLEND)
scene = bpy.context.scene
solved = np.load(SOLVED_NPZ, allow_pickle=True)

# 1) swap head meshes with v18 geometry + shape keys
for nm in HEAD_MESH_NAMES:
    ob = bpy.data.objects.get(nm)
    if not ob or f'{nm}__verts' not in solved:
        print('WARN missing', nm); continue
    verts_w = solved[f'{nm}__verts'].astype(np.float64)
    if ob.data.shape_keys:
        for kb in list(ob.data.shape_keys.key_blocks)[::-1]:
            ob.shape_key_remove(kb)
    inv_mw = ob.matrix_world.inverted()
    local_cos = np.array([list(inv_mw @ Vector(p)) for p in verts_w], dtype=np.float32)
    ob.data.vertices.foreach_set('co', local_cos.ravel())
    ob.data.update()
    sk_cnt = 0
    sn_key = f'{nm}__shape_names'
    if sn_key in solved:
        snames = [str(s) for s in solved[sn_key]]
        if len(snames) > 0:
            ob.shape_key_add(name='Basis', from_mix=False)
            rot3 = np.array(inv_mw.to_3x3(), dtype=np.float32)
            for ki, sname in enumerate(snames):
                kb = ob.shape_key_add(name=sname, from_mix=False)
                idxs = solved[f'{nm}__sk_idx_{ki}']
                dels_w = solved[f'{nm}__sk_del_{ki}']
                co_arr = local_cos.copy()
                if len(idxs): co_arr[idxs] += dels_w.astype(np.float32) @ rot3.T
                kb.data.foreach_set('co', co_arr.ravel()); kb.value = 0.0
            sk_cnt = len(snames)
    for poly in ob.data.polygons: poly.use_smooth = True
    ob.data.update()
    print('  swapped', nm, 'verts', len(verts_w), 'keys', sk_cnt)

# 2) bind v18 textures (same material names as EF blend uses)
def load_img(path):
    im = bpy.data.images.load(path, check_existing=False); im.colorspace_settings.name='sRGB'; im.pack(); return im
def rebind_basemap(mat, img):
    if not mat or not mat.node_tree: return
    for n in mat.node_tree.nodes:
        if n.type=='TEX_IMAGE' and n.label=='_BaseMap': n.image = img
def rebind_alpha_card(mat, img):
    if not mat or not mat.node_tree: return
    nt=mat.node_tree; bsdf=next((n for n in nt.nodes if n.type=='BSDF_PRINCIPLED'),None); tex=next((n for n in nt.nodes if n.type=='TEX_IMAGE'),None)
    if not bsdf or not tex: return
    tex.image=img
    for lk in list(nt.links):
        if lk.to_node==bsdf and lk.to_socket.name in ('Base Color','Alpha'): nt.links.remove(lk)
    nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color']); nt.links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha'])
    if 'Roughness' in bsdf.inputs: bsdf.inputs['Roughness'].default_value=0.72
    if 'Specular IOR Level' in bsdf.inputs: bsdf.inputs['Specular IOR Level'].default_value=0.02
    if hasattr(mat,'surface_render_method'): mat.surface_render_method='BLENDED'
    if hasattr(mat,'use_transparent_shadow'): mat.use_transparent_shadow=False
rebind_basemap(bpy.data.materials.get('EF_Ruri_Face'), load_img(os.path.join(TEX_DIR,'v19_face_albedo.png')))
m0 = bpy.data.materials.get('EF_Ruri_Iris')
if m0:
    ml=m0.copy(); ml.name='EF_Ruri_Iris_L'; mr=m0.copy(); mr.name='EF_Ruri_Iris_R'
    rebind_basemap(ml, load_img(os.path.join(TEX_DIR,'v19_iris_L.png')))
    rebind_basemap(mr, load_img(os.path.join(TEX_DIR,'v19_iris_R.png')))
    for on, mm in (('o_iris_L',ml),('o_iris_R',mr)):
        o=bpy.data.objects.get(on)
        if o: o.data.materials.clear(); o.data.materials.append(mm)
rebind_alpha_card(bpy.data.materials.get('EF_LashUp'), load_img(os.path.join(TEX_DIR,'v19_eyeline_up.png')))
rebind_alpha_card(bpy.data.materials.get('EF_LashLow'), load_img(os.path.join(TEX_DIR,'v19_eyeline_low.png')))
rebind_alpha_card(bpy.data.materials.get('EF_Brow'), load_img(os.path.join(TEX_DIR,'v19_eyebrow.png')))

# 3) hide body, clothes, tail (keep hair + accessories to see how hair covers the skull)
for o in bpy.data.objects:
    if o.name.startswith('Cloth_') or o.name == 'o_body_a_0' or o.name.startswith('Tail_') or o.name == 'Acc_Coat_Zipper' or o.name == 'Acc_SockBow_R' or o.name.startswith('Backup_'):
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
p_front=os.path.join(OUT_DIR,'_v19hair_front.png')
p_45=os.path.join(OUT_DIR,'_v19hair_45.png')
p_side=os.path.join(OUT_DIR,'_v19hair_90.png')
p_34L=os.path.join(OUT_DIR,'_v19hair_34L.png')
p_back=os.path.join(OUT_DIR,'_v19hair_back.png')
render_persp((0.0,-0.62,1.60), head_c, p_front)
render_persp((0.44,-0.50,1.63), head_c, p_45)
render_persp((0.62,0.0,1.60), head_c, p_side)
render_persp((-0.44,-0.50,1.63), head_c, p_34L)
render_persp((0.0,0.64,1.62), head_c, p_back)

def comp(rgba, bg=(232,232,236)):
    arr=np.asarray(Image.open(rgba).convert('RGBA'),dtype=np.float32)/255.0
    b=np.array(bg,dtype=np.float32)[None,None,:]/255.0
    return Image.fromarray((np.clip(arr[:,:,:3]*arr[:,:,3:4]+b*(1-arr[:,:,3:4]),0,1)*255).astype(np.uint8),'RGB')
panels=[comp(p_front), comp(p_45), comp(p_side), comp(p_34L), comp(p_back)]
SM=720
sheet=Image.new('RGB',(SM*5+80, SM+50),(20,22,28))
for i,im in enumerate(panels): sheet.paste(im.resize((SM,SM),Image.Resampling.LANCZOS),(i*(SM+16)+8,44))
d=ImageDraw.Draw(sheet)
labels=['1) FRONT (hair + headdress)','2) 3/4 RIGHT','3) 90-DEG LEFT SIDE','4) 3/4 LEFT','5) BACK']
for i,t in enumerate(labels): d.text((i*(SM+16)+16,14), t, fill=(235,240,248))
out_sheet=os.path.join(OUT_DIR,'16_v19_hair_attached_check.png')
sheet.save(out_sheet)
print('saved', out_sheet, 'in %.1fs' % (time.time()-t0))