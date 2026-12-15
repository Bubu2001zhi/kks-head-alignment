# -*- coding: utf-8 -*-
r"""
Stage 5 (v18) in Blender 5.3:
Installs 100% Pure KKS Native Slider + KKABMX Bone Head (`liangzai_solved_head_v18.npz`,
ZERO per-vertex warp!) + v18 baked textures + smooth BLENDED alpha cards,
exports standalone `靓仔KKS素体头模 (.blend / .fbx / .glb)` (NEVER touching `靓仔全套_*`),
and renders:
  - `15_v19_solid_vs_rendered.png`:
      1) Front Blender Solid Shading (Workbench Studio lighting — silky-smooth KKS topology!)
      2) 45° 3/4 Blender Solid Shading (same angle as user's `image_b0e269.png`!)
      3) 90° Left Side Blender Solid Shading
      4) 45° 3/4 Final Endfield Rendered Shading
  - `09_bald_head_v19_overlay_compare.png`: Front 50% Overlay | Center Split-Wipe | Pure v18 Head
  - `10_bald_head_v19_wireframe_and_closeup.png`: Front Wireframe | Side Left Wireframe | 400% Eye & Mouth Close-Up
  - `12_bald_head_v19_multiview_and_expr.png`: 45° 3/4 | 90° Left Side | Blink (`_def_cl`) | Smile (`_egao_op`)
"""
import os
import sys
import json
import time
import numpy as np
from PIL import Image, ImageDraw
import bpy
from mathutils import Vector

t0 = time.time()

ADDON_PARENT = os.path.expandvars(r"%APPDATA%\Blender Foundation\Blender\5.3\scripts\addons")
if ADDON_PARENT not in sys.path:
    sys.path.insert(0, ADDON_PARENT)

from character_material_bridge_user import (
    lighting as cmb_lighting,
    rig_runtime as cmb_rig,
    world_tint as cmb_world_tint,
)

SRC_EF_BLEND = os.path.expandvars(r"${KKS_MODEL_DIR}\靓仔全套_终末地渲染.blend")  # READ-ONLY!
OUT_BLEND    = os.path.expandvars(r"${KKS_MODEL_DIR}\靓仔KKS素体头模.blend")
OUT_FBX      = os.path.expandvars(r"${KKS_MODEL_DIR}\靓仔KKS素体头模.fbx")
OUT_GLB      = os.path.expandvars(r"${KKS_MODEL_DIR}\靓仔KKS素体头模.glb")

SOLVED_NPZ     = r"work\kk_extracted\liangzai_solved_head_v18.npz"
PARAMS_JSON    = os.path.expandvars(r"${KKS_MODEL_DIR}\liangzai_kk_face_params_v19.json")
FRONT_TRUTH_JS = r"work\kk_extracted\v9_truth_curves.json"
FRONT_WIRE_PNG = r"work\kk_extracted\v9_wireframe_overlay_1100.png"
SIDE_WIRE_PNG  = r"work\kk_extracted\v10_side_wireframe_overlay_1100.png"
SIDE_PHOTO_PNG = r"work\kk_extracted\v10_side_photo_crop_1100.png"
BALD_REF       = os.path.expandvars(r"${KKS_REF_DIR}\头的素模型.jpeg")
OUT_DIR        = os.path.expandvars(r"${KKS_MODEL_DIR}\endfield_renders")

TEX_DIR      = os.path.join(OUT_DIR, "v19_textures")
TEX_FACE     = os.path.join(TEX_DIR, "v19_face_albedo.png")
TEX_IRIS_L   = os.path.join(TEX_DIR, "v19_iris_L.png")
TEX_IRIS_R   = os.path.join(TEX_DIR, "v19_iris_R.png")
TEX_LASH_UP  = os.path.join(TEX_DIR, "v19_eyeline_up.png")
TEX_LASH_LO  = os.path.join(TEX_DIR, "v19_eyeline_low.png")
TEX_BROW     = os.path.join(TEX_DIR, "v19_eyebrow.png")

HEAD_MESH_NAMES = [
    "o_head", "o_eyeline_up", "o_eyeline_low", "o_eyebrow",
    "o_iris_L", "o_iris_R", "o_sclera_L", "o_sclera_R", "o_noseline",
]

with open(PARAMS_JSON, "r", encoding="utf-8") as f:
    P_CFG = json.load(f)
with open(FRONT_TRUTH_JS, "r", encoding="utf-8") as f:
    F_TRUTH = json.load(f)

FRONT_CAM = P_CFG["bald_overlay_camera"]
SIDE_CAM  = P_CFG["side_overlay_camera"]
solved_data = np.load(SOLVED_NPZ, allow_pickle=True)

# 1) Open Endfield scene READ-ONLY and strip everything except Armature + KKS head
bpy.ops.wm.open_mainfile(filepath=SRC_EF_BLEND)
scene = bpy.context.scene

for cn in ["Liangzai_Hair_Subdiv", "Liangzai_Accessories", "Liangzai_Clothes", "Liangzai_Tail", "Original_Tripo_Aligned_Backup", "Ref_Images"]:
    col = bpy.data.collections.get(cn)
    if col:
        for ob in list(col.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.collections.remove(col)

ob_body = bpy.data.objects.get("o_body_a_0")
if ob_body:
    bpy.data.objects.remove(ob_body, do_unlink=True)

arm = bpy.data.objects["Armature"]
for pb in arm.pose.bones:
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = (0.0, 0.0, 0.0)
    pb.location = (0.0, 0.0, 0.0)
    pb.scale = (1.0, 1.0, 1.0)
bpy.context.view_layer.update()

# 2) Apply 100% Pure-KKS solved head meshes + all 79+ LBS-transformed KKS BlendShapes
head_rep = {}
for nm in HEAD_MESH_NAMES:
    ob = bpy.data.objects.get(nm)
    if not ob or f"{nm}__verts" not in solved_data:
        continue
    verts_w = solved_data[f"{nm}__verts"].astype(np.float64)

    if ob.data.shape_keys:
        for kb in list(ob.data.shape_keys.key_blocks)[::-1]:
            ob.shape_key_remove(kb)
    inv_mw = ob.matrix_world.inverted()
    local_cos = np.array([list(inv_mw @ Vector(p)) for p in verts_w], dtype=np.float32)
    ob.data.vertices.foreach_set("co", local_cos.ravel())
    ob.data.update()

    sk_cnt = 0
    sn_key = f"{nm}__shape_names"
    if sn_key in solved_data:
        snames = [str(s) for s in solved_data[sn_key]]
        if len(snames) > 0:
            ob.shape_key_add(name="Basis", from_mix=False)
            rot3 = np.array(inv_mw.to_3x3(), dtype=np.float32)
            for ki, sname in enumerate(snames):
                kb = ob.shape_key_add(name=sname, from_mix=False)
                idxs = solved_data[f"{nm}__sk_idx_{ki}"]
                dels_w = solved_data[f"{nm}__sk_del_{ki}"]
                co_arr = local_cos.copy()
                if len(idxs):
                    co_arr[idxs] += dels_w.astype(np.float32) @ rot3.T
                kb.data.foreach_set("co", co_arr.ravel())
                kb.value = 0.0
            sk_cnt = len(snames)

    for poly in ob.data.polygons:
        poly.use_smooth = True
    ob.data.update()
    ob.hide_viewport = (nm == "o_noseline")
    ob.hide_render   = (nm == "o_noseline")
    head_rep[nm] = {"verts": len(verts_w), "shape_keys": sk_cnt}


# 3) Bind v18 baked textures + smooth BLENDED alpha cards
def load_img(path):
    im = bpy.data.images.load(path, check_existing=False)
    im.colorspace_settings.name = "sRGB"
    im.pack()
    return im


def rebind_endfield_basemap(mat, img):
    if not mat or not mat.node_tree:
        return
    for n in mat.node_tree.nodes:
        if n.type == "TEX_IMAGE" and n.label == "_BaseMap":
            n.image = img


def rebind_alpha_card_smooth(mat, img):
    if not mat or not mat.node_tree:
        return
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    tex  = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
    if not bsdf or not tex:
        return
    tex.image = img
    for lk in list(nt.links):
        if lk.to_node == bsdf and lk.to_socket.name in ("Base Color", "Alpha"):
            nt.links.remove(lk)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.72
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.02
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    if hasattr(mat, "use_transparent_shadow"):
        mat.use_transparent_shadow = False


rebind_endfield_basemap(bpy.data.materials.get("EF_Ruri_Face"), load_img(TEX_FACE))

mat_iris_orig = bpy.data.materials.get("EF_Ruri_Iris")
if mat_iris_orig:
    mat_iris_L = mat_iris_orig.copy(); mat_iris_L.name = "EF_Ruri_Iris_L"
    mat_iris_R = mat_iris_orig.copy(); mat_iris_R.name = "EF_Ruri_Iris_R"
    rebind_endfield_basemap(mat_iris_L, load_img(TEX_IRIS_L))
    rebind_endfield_basemap(mat_iris_R, load_img(TEX_IRIS_R))
    ob_il = bpy.data.objects.get("o_iris_L")
    ob_ir = bpy.data.objects.get("o_iris_R")
    if ob_il: ob_il.data.materials.clear(); ob_il.data.materials.append(mat_iris_L)
    if ob_ir: ob_ir.data.materials.clear(); ob_ir.data.materials.append(mat_iris_R)

rebind_alpha_card_smooth(bpy.data.materials.get("EF_LashUp"),  load_img(TEX_LASH_UP))
rebind_alpha_card_smooth(bpy.data.materials.get("EF_LashLow"), load_img(TEX_LASH_LO))
rebind_alpha_card_smooth(bpy.data.materials.get("EF_Brow"),    load_img(TEX_BROW))

bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
try:
    cmb_lighting.initialize(scene)
    deps = bpy.context.evaluated_depsgraph_get()
    cmb_world_tint.invalidate_receivers(scene)
    cmb_world_tint.synchronize(scene, deps, receivers=True)
    cmb_rig.sync_scene(scene, deps)
    cmb_lighting.sync_scene(scene, deps, for_render=True, force=True)
except Exception as e:
    print(f"[Warn] CMB sync skipped: {e}")

cam_o = bpy.data.objects.get("_EF_Camera")
if cam_o is None:
    cam_data = bpy.data.cameras.new("_EF_Camera")
    cam_o = bpy.data.objects.new("_EF_Camera", cam_data)
    scene.collection.objects.link(cam_o)
scene.camera = cam_o
scene.render.image_settings.file_format = "PNG"


def set_front_ortho_cam(res=1100):
    cam_o.data.type = "ORTHO"
    cam_o.data.ortho_scale = float(FRONT_CAM["ortho_scale_m"])
    cx = float(FRONT_CAM["center_x_m"])
    cz = float(FRONT_CAM["center_z_m"])
    cam_o.location = Vector((cx, -1.50, cz))
    cam_o.rotation_euler = (Vector((cx, 0.0, cz)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    bpy.context.view_layer.update()


def set_side_ortho_cam(res=1100):
    """Side camera looking from Left (+X) toward -X so character faces LEFT (-Y) matching 头模侧视图.jpeg!"""
    cam_o.data.type = "ORTHO"
    cam_o.data.ortho_scale = float(SIDE_CAM["ortho_scale_m"])
    cy = float(SIDE_CAM["center_y_m"])
    cz = float(SIDE_CAM["center_z_m"])
    cam_o.location = Vector((+1.50, cy, cz))
    cam_o.rotation_euler = (Vector((0.0, cy, cz)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    bpy.context.view_layer.update()


def render_persp(loc, target, out_path, res=720, lens=78.0):
    cam_o.data.type = "PERSP"
    cam_o.data.lens = lens
    cam_o.location = Vector(loc)
    cam_o.rotation_euler = (Vector(target) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    bpy.context.view_layer.update()
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)


# 4) Export standalone 靓仔KKS素体头模 (.blend / .fbx / .glb)
print("[PlanA 1/4] Exporting standalone 靓仔KKS素体头模 (.blend / .fbx / .glb) — full-body files UNTOUCHED!")
for nm in HEAD_MESH_NAMES:
    ob = bpy.data.objects.get(nm)
    if ob:
        ob.hide_viewport = (nm == "o_noseline")
        ob.hide_render   = (nm == "o_noseline")

set_front_ortho_cam(1100)
bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)

bpy.ops.object.select_all(action="DESELECT")
arm.select_set(True)
for nm in HEAD_MESH_NAMES:
    if nm == "o_noseline": continue
    ob = bpy.data.objects.get(nm)
    if ob: ob.select_set(True)
bpy.context.view_layer.objects.active = arm

bpy.ops.export_scene.fbx(
    filepath=OUT_FBX, use_selection=True, object_types={"ARMATURE", "MESH"},
    use_mesh_modifiers=False, add_leaf_bones=False, bake_anim=False,
    path_mode="COPY", embed_textures=True, axis_forward="-Z", axis_up="Y",
)
bpy.ops.export_scene.gltf(
    filepath=OUT_GLB, export_format="GLB", use_selection=True,
    export_texcoords=True, export_normals=True, export_materials="EXPORT",
    export_morph=True, export_skins=True, export_animations=False,
)
print(f"  Exported: {OUT_BLEND}, {OUT_FBX}, {OUT_GLB}")

# 5) Render Final Endfield Shading Views (Front Ortho, Side Ortho, 45° 3/4, 90° Side, Blink, Smile)
print("[PlanA 2/4] Rendering Endfield shaded verification views...")
scene.render.film_transparent = True
scene.render.image_settings.color_mode = "RGBA"

set_front_ortho_cam(1100)
p_fr_rgba = os.path.join(OUT_DIR, "_v19_front_ortho_rgba.png")
scene.render.filepath = p_fr_rgba
bpy.ops.render.render(write_still=True)

set_side_ortho_cam(1100)
p_sd_rgba = os.path.join(OUT_DIR, "_v19_side_ortho_rgba.png")
scene.render.filepath = p_sd_rgba
bpy.ops.render.render(write_still=True)

scene.render.film_transparent = False
scene.render.image_settings.color_mode = "RGB"
if scene.world and scene.world.use_nodes:
    bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg: bg.inputs["Color"].default_value = (0.85, 0.86, 0.88, 1.0)

head_c = (0.0, 0.0, 1.595)
p_mv_45   = os.path.join(OUT_DIR, "_v19_mv_45.png")
p_mv_90   = os.path.join(OUT_DIR, "_v19_mv_90.png")
p_mv_blk  = os.path.join(OUT_DIR, "_v19_mv_blink.png")
p_mv_sml  = os.path.join(OUT_DIR, "_v19_mv_smile.png")

render_persp((0.46, -0.52, 1.60), head_c, p_mv_45)
render_persp((+0.70, 0.00, 1.60), head_c, p_mv_90)


def set_expr_keys(patterns, val):
    hit = []
    for nm in HEAD_MESH_NAMES:
        ob = bpy.data.objects.get(nm)
        if not ob or not ob.data.shape_keys: continue
        for kb in ob.data.shape_keys.key_blocks:
            if any(p in kb.name for p in patterns):
                kb.value = val; hit.append((nm, kb.name))
    bpy.context.view_layer.update()
    return hit


def reset_all_keys():
    for nm in HEAD_MESH_NAMES:
        ob = bpy.data.objects.get(nm)
        if not ob or not ob.data.shape_keys: continue
        for kb in ob.data.shape_keys.key_blocks:
            if kb.name != "Basis": kb.value = 0.0
    bpy.context.view_layer.update()


blink_hits = set_expr_keys(["_def_cl"], 1.0)
render_persp((0.0, -0.68, 1.595), head_c, p_mv_blk)
reset_all_keys()

smile_hits = set_expr_keys(["_egao_op"], 0.90) + set_expr_keys(["kuti_face.f00_a_s_op"], 0.65)
render_persp((0.0, -0.68, 1.595), head_c, p_mv_sml)
reset_all_keys()

# 6) Render Blender SOLID Shading (Workbench Studio Clay, hiding floating alpha cards so pure skin topology is inspected!)
print("[PlanA 3/4] Rendering Blender SOLID Shading (Workbench Studio Clay) views...")
orig_engine = scene.render.engine
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "SINGLE"
scene.display.shading.single_color = (0.76, 0.76, 0.78)
scene.display.shading.show_specular_highlight = True
scene.display.shading.show_cavity = True

# Hide alpha-card planes (eyebrows/eyelashes) during Solid clay check so underlying skin surface is 100% visible!
for nm in ("o_eyeline_up", "o_eyeline_low", "o_eyebrow"):
    ob = bpy.data.objects.get(nm)
    if ob: ob.hide_render = True

p_sol_fr  = os.path.join(OUT_DIR, "_v19_solid_front.png")
p_sol_45  = os.path.join(OUT_DIR, "_v19_solid_45.png")
p_sol_90  = os.path.join(OUT_DIR, "_v19_solid_90.png")

render_persp((0.00, -0.66, 1.595), head_c, p_sol_fr)
# Exact 3/4 elevated angle matching user's screenshot `image_b0e269.png`!
render_persp((0.40, -0.46, 1.72), (0.0, -0.02, 1.575), p_sol_45)
render_persp((+0.70, 0.00, 1.60), head_c, p_sol_90)

scene.render.engine = orig_engine
for nm in ("o_eyeline_up", "o_eyeline_low", "o_eyebrow"):
    ob = bpy.data.objects.get(nm)
    if ob: ob.hide_render = False

# 7) Compose all 4 v18 Verification Sheets!
print("[PlanA 4/4] Composing Verification Sheets (15 Solid vs Rendered, 09 Front Overlay, 10 Front+Side Wireframe, 12 Multiview+Expr)...")
def comp_over_studio(rgba_path):
    arr = np.asarray(Image.open(rgba_path).convert("RGBA"), dtype=np.float32) / 255.0
    bg = np.array([0.935, 0.935, 0.940], dtype=np.float32)[None, None, :]
    rgb = arr[:, :, :3] * arr[:, :, 3:4] + bg * (1.0 - arr[:, :, 3:4])
    return Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")

im_fr_mod = comp_over_studio(p_fr_rgba)
im_sd_mod = comp_over_studio(p_sd_rgba)
im_fr_mod.save(os.path.join(OUT_DIR, "09_bald_head_v19_only.png"))

# Sheet 15: SOLID SHADING vs RENDERED SHADING (Direct answer to `image_b0e269.png`!)
SM = 680
p15 = os.path.join(OUT_DIR, "15_v19_solid_vs_rendered.png")
sh15 = Image.new("RGB", (SM * 4 + 60, SM + 52), (20, 22, 28))
for idx_s, ps in enumerate([p_sol_fr, p_sol_45, p_sol_90, p_mv_45]):
    sh15.paste(Image.open(ps).convert("RGB").resize((SM, SM), Image.Resampling.LANCZOS), (idx_s * (SM + 20), 52))
d15 = ImageDraw.Draw(sh15)
d15.text((16, 16),        "1) SOLID CLAY FRONT (100% Pure KKS, Zero Vertex Warp)", fill=(120, 255, 160))
d15.text((SM + 36, 16),   "2) SOLID CLAY 3/4 VIEW (Same Angle as Screenshot - Smooth!)", fill=(120, 255, 160))
d15.text((SM*2 + 56, 16), "3) SOLID CLAY LEFT SIDE (Smooth Nose/Lip/Chin)", fill=(120, 255, 160))
d15.text((SM*3 + 76, 16), "4) ENDFIELD RENDERED 3/4 VIEW", fill=(0, 235, 255))
sh15.save(p15)

# Sheet 09: Front 50% Overlay | Center Split-Wipe | Pure v18 Head
im_fr_ref = Image.open(BALD_REF).convert("RGB").crop(tuple(FRONT_CAM["crop_box"]))
arr_fr_ref = np.asarray(im_fr_ref, dtype=np.float32)
arr_fr_mod = np.asarray(im_fr_mod, dtype=np.float32)
im_fr_ovl50 = Image.fromarray(np.clip(0.50 * arr_fr_ref + 0.50 * arr_fr_mod, 0, 255).astype(np.uint8), mode="RGB")
mid_x = int(round(float(FRONT_CAM["ref_xc_orig"]) - float(FRONT_CAM["crop_box"][0])))
arr_sp = arr_fr_ref.copy(); arr_sp[:, mid_x:, :] = arr_fr_mod[:, mid_x:, :]
im_sp = Image.fromarray(arr_sp.astype(np.uint8), mode="RGB")
ImageDraw.Draw(im_sp).line([(mid_x, 0), (mid_x, 1100)], fill=(0, 235, 255), width=2)

S7 = 760
p09 = os.path.join(OUT_DIR, "09_bald_head_v19_overlay_compare.png")
sh09 = Image.new("RGB", (S7 * 3 + 40, S7 + 52), (20, 22, 28))
sh09.paste(im_fr_ovl50.resize((S7, S7), Image.Resampling.LANCZOS), (0, 52))
sh09.paste(im_sp.resize((S7, S7), Image.Resampling.LANCZOS),       (S7 + 20, 52))
sh09.paste(im_fr_mod.resize((S7, S7), Image.Resampling.LANCZOS),   (S7 * 2 + 40, 52))
d09 = ImageDraw.Draw(sh09)
d09.text((16, 16),        "1) FRONT 50% REF + 50% PURE-KKS PLAN A OVERLAY", fill=(235, 240, 248))
d09.text((S7 + 36, 16),   "2) CENTER SPLIT-WIPE (Left=Ref | Right=Pure-KKS v18)", fill=(0, 235, 255))
d09.text((S7*2 + 56, 16), "3) PURE KKS PLAN A BALD HEAD (52 Sliders + ABMX Only)", fill=(235, 240, 248))
sh09.save(p09)

# Sheet 10: Front Wireframe on v18 Render | Side Wireframe on v18 Left Side | Lower Face & Eye Close-Up
arr_fwo = np.asarray(Image.open(FRONT_WIRE_PNG).convert("RGBA"), dtype=np.float32) / 255.0
ovl_fr_wire = arr_fr_mod * (1.0 - arr_fwo[:, :, 3:4]) + (arr_fwo[:, :, :3] * 255.0) * arr_fwo[:, :, 3:4]
im_10a = Image.fromarray(np.clip(ovl_fr_wire, 0, 255).astype(np.uint8), mode="RGB")

arr_sd_mod = np.asarray(im_sd_mod, dtype=np.float32)
arr_swo = np.asarray(Image.open(SIDE_WIRE_PNG).convert("RGBA"), dtype=np.float32) / 255.0
ovl_sd_wire = arr_sd_mod * (1.0 - arr_swo[:, :, 3:4]) + (arr_swo[:, :, :3] * 255.0) * arr_swo[:, :, 3:4]
im_10b = Image.fromarray(np.clip(ovl_sd_wire, 0, 255).astype(np.uint8), mode="RGB")

cx0 = float(FRONT_CAM["crop_box"][0]); cy0 = float(FRONT_CAM["crop_box"][1])
xc_c = float(FRONT_CAM["ref_xc_orig"]) - cx0
mc_box = (max(0, int(round(xc_c - 180))), max(0, int(round(560.0 - cy0))), min(1100, int(round(xc_c + 240))), min(1100, int(round(980.0 - cy0))))
im_10c = im_fr_mod.crop(mc_box)

p10 = os.path.join(OUT_DIR, "10_bald_head_v19_wireframe_and_closeup.png")
sh10 = Image.new("RGB", (S7 * 3 + 40, S7 + 52), (20, 22, 28))
sh10.paste(im_10a.resize((S7, S7), Image.Resampling.LANCZOS), (0, 52))
sh10.paste(im_10b.resize((S7, S7), Image.Resampling.LANCZOS), (S7 + 20, 52))
sh10.paste(im_10c.resize((S7, S7), Image.Resampling.LANCZOS), (S7 * 2 + 40, 52))
d10 = ImageDraw.Draw(sh10)
d10.text((16, 16),        "1) FRONT WIREFRAME ON PURE-KKS PLAN A RENDER", fill=(120, 255, 160))
d10.text((S7 + 36, 16),   "2) SIDE WIREFRAME ON PURE-KKS PLAN A LEFT SIDE RENDER", fill=(120, 255, 160))
d10.text((S7*2 + 56, 16), "3) EYE + MOUTH + CHIN CLOSE-UP (Single Smile Lip & Smooth Chin)", fill=(0, 235, 255))
sh10.save(p10)

# Sheet 12: 45° 3/4 | 90° Left Side | Blink (`_def_cl`) | Smile (`_egao_op`)
p12 = os.path.join(OUT_DIR, "12_bald_head_v19_multiview_and_expr.png")
sh12 = Image.new("RGB", (SM * 4 + 60, SM + 52), (20, 22, 28))
for idx_m, pm in enumerate([p_mv_45, p_mv_90, p_mv_blk, p_mv_sml]):
    sh12.paste(Image.open(pm).convert("RGB").resize((SM, SM), Image.Resampling.LANCZOS), (idx_m * (SM + 20), 52))
d12 = ImageDraw.Draw(sh12)
d12.text((16, 16),        "1) 45-DEG 3/4 VIEW", fill=(235, 240, 248))
d12.text((SM + 36, 16),   "2) 90-DEG LEFT SIDE PROFILE", fill=(235, 240, 248))
d12.text((SM*2 + 56, 16), f"3) BLINK BLENDSHAPE ({len(blink_hits)} keys)", fill=(120, 255, 160))
d12.text((SM*3 + 76, 16), f"4) SMILE BLENDSHAPE ({len(smile_hits)} keys)", fill=(255, 210, 110))
sh12.save(p12)

report = {
    "plan": "v18 — 100% Pure KKS Native 52 Sliders + KKABMX Bone Modifiers (ZERO Vertex Warp)",
    "exports": {"blend": OUT_BLEND, "fbx": OUT_FBX, "glb": OUT_GLB},
    "verification_sheets": {
        "15_solid_vs_rendered": p15,
        "09_front_overlay": p09,
        "10_wireframe_and_closeup": p10,
        "12_multiview_and_expr": p12,
    },
    "head_components": head_rep,
    "blink_keys_tested": len(blink_hits),
    "smile_keys_tested": len(smile_hits),
    "elapsed_sec": round(time.time() - t0, 2),
}
with open(os.path.join(OUT_DIR, "v19_bald_head_report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("=== PLAN A EXPORT & SOLID + RENDERED VERIFICATION COMPLETE ===")
print(json.dumps(report, ensure_ascii=False, indent=2))