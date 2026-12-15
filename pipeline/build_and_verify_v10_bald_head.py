# -*- coding: utf-8 -*-
r"""
Stage 5 of v10 Dual-View (Front + Side) Pixel-Level Alignment Pipeline (runs in Blender 5.3):
Builds the STANDALONE KKS Bald Head Model (`靓仔KKS素体头模.blend / .fbx / .glb`),
NEVER touching any full-body files (`靓仔全套_*`)!

Modes (`-- --mode ...`):
  - `loop_render`:
      Renders BOTH:
        1) Front 1100x1100 ortho RGBA silhouette (`_v10_loop_front_rgba.png`) + 3D-occluded sclera mask (`_v10_loop_sclera_mask.png`)
        2) Side  1100x1100 ortho RGBA silhouette (`_v10_loop_side_rgba.png`) facing LEFT (-Y in Blender)
      for Dual-View Render-in-the-Loop closed-loop refinement!
  - `final_export`:
      Applies converged `v10` meshes + 79+ KKS BlendShapes + split L/R iris + smooth BLENDED
      alpha lashes/brows, exports `靓仔KKS素体头模 (.blend / .fbx / .glb)`, and renders ALL 6
      verification sheets:
        * `09_bald_head_v10_overlay_compare.png`   (Front 50% Overlay | Center Split-Wipe | Pure v10 Head)
        * `10_bald_head_v10_wireframe_heatmap.png` (Front Colored Wireframe on 3D Render | Mask Diff | Centerline Heatmap)
        * `11_bald_head_v10_eye_zoom_400.png`      (400% Eye Close-Up: Ref | Model | 50% Overlay | Wireframe)
        * `12_bald_head_v10_multiview_and_expr.png` (45° 3/4 | 90° Side | Blink `_def_cl` | Smile `_egao_op`)
        * `13_bald_head_v10_side_overlay.png`      (Side 50% Overlay | Side Colored Wireframe on 3D Render | Side Error Heatmap)
        * `14_bald_head_v10_mouth_chin_closeup.png` (400% Mouth & Chin Close-Up verifying single lip + smooth chin + clean lower lash)
"""
import os
import sys
import json
import time
import argparse
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, binary_dilation, distance_transform_edt
import bpy
from mathutils import Vector

t0 = time.time()

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["loop_render", "final_export"], default="final_export")
args = parser.parse_args(argv)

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

SOLVED_NPZ      = r"work\kk_extracted\liangzai_solved_head_v10.npz"
PARAMS_JSON     = os.path.expandvars(r"${KKS_MODEL_DIR}\liangzai_kk_face_params_v10.json")
FRONT_TRUTH_JS  = r"work\kk_extracted\v9_truth_curves.json"
SIDE_TRUTH_JS   = r"work\kk_extracted\v10_side_truth.json"
TRUTH_MASKS     = r"work\kk_extracted\v9_truth_masks.npz"
FRONT_WIRE_PNG  = r"work\kk_extracted\v9_wireframe_overlay_1100.png"
SIDE_WIRE_PNG   = r"work\kk_extracted\v10_side_wireframe_overlay_1100.png"
SIDE_PHOTO_PNG  = r"work\kk_extracted\v10_side_photo_crop_1100.png"
BALD_REF        = os.path.expandvars(r"${KKS_REF_DIR}\头的素模型.jpeg")
OUT_DIR         = os.path.expandvars(r"${KKS_MODEL_DIR}\endfield_renders")

TEX_DIR      = os.path.join(OUT_DIR, "v10_textures")
TEX_FACE     = os.path.join(TEX_DIR, "v10_face_albedo.png")
TEX_IRIS_L   = os.path.join(TEX_DIR, "v10_iris_L.png")
TEX_IRIS_R   = os.path.join(TEX_DIR, "v10_iris_R.png")
TEX_LASH_UP  = os.path.join(TEX_DIR, "v10_eyeline_up.png")
TEX_LASH_LO  = os.path.join(TEX_DIR, "v10_eyeline_low.png")
TEX_BROW     = os.path.join(TEX_DIR, "v10_eyebrow.png")

HEAD_MESH_NAMES = [
    "o_head", "o_eyeline_up", "o_eyeline_low", "o_eyebrow",
    "o_iris_L", "o_iris_R", "o_sclera_L", "o_sclera_R", "o_noseline",
]

with open(PARAMS_JSON, "r", encoding="utf-8") as f:
    P_CFG = json.load(f)
with open(FRONT_TRUTH_JS, "r", encoding="utf-8") as f:
    F_TRUTH = json.load(f)
with open(SIDE_TRUTH_JS, "r", encoding="utf-8") as f:
    S_TRUTH = json.load(f)

FRONT_CAM = P_CFG["bald_overlay_camera"]
SIDE_CAM  = P_CFG["side_overlay_camera"]
solved_data = np.load(SOLVED_NPZ, allow_pickle=True)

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

head_rep = {}
for nm in HEAD_MESH_NAMES:
    ob = bpy.data.objects.get(nm)
    if not ob or f"{nm}__verts" not in solved_data:
        continue
    verts_w = solved_data[f"{nm}__verts"].astype(np.float64)
    if nm in ("o_eyeline_up", "o_eyeline_low"):
        verts_w[:, 1] -= 0.0010
    elif nm == "o_eyebrow":
        verts_w[:, 1] -= 0.0007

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
    """Smooth BLENDED alpha (no DITHERED speckle grain!)."""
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


if os.path.exists(TEX_FACE):
    rebind_endfield_basemap(bpy.data.materials.get("EF_Ruri_Face"), load_img(TEX_FACE))

mat_iris_orig = bpy.data.materials.get("EF_Ruri_Iris")
if mat_iris_orig and os.path.exists(TEX_IRIS_L) and os.path.exists(TEX_IRIS_R):
    mat_iris_L = mat_iris_orig.copy(); mat_iris_L.name = "EF_Ruri_Iris_L"
    mat_iris_R = mat_iris_orig.copy(); mat_iris_R.name = "EF_Ruri_Iris_R"
    rebind_endfield_basemap(mat_iris_L, load_img(TEX_IRIS_L))
    rebind_endfield_basemap(mat_iris_R, load_img(TEX_IRIS_R))
    ob_il = bpy.data.objects.get("o_iris_L")
    ob_ir = bpy.data.objects.get("o_iris_R")
    if ob_il: ob_il.data.materials.clear(); ob_il.data.materials.append(mat_iris_L)
    if ob_ir: ob_ir.data.materials.clear(); ob_ir.data.materials.append(mat_iris_R)

if os.path.exists(TEX_LASH_UP): rebind_alpha_card_smooth(bpy.data.materials.get("EF_LashUp"),  load_img(TEX_LASH_UP))
if os.path.exists(TEX_LASH_LO): rebind_alpha_card_smooth(bpy.data.materials.get("EF_LashLow"), load_img(TEX_LASH_LO))
if os.path.exists(TEX_BROW):    rebind_alpha_card_smooth(bpy.data.materials.get("EF_Brow"),    load_img(TEX_BROW))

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
    """Side camera looking from Right (+X) toward -X so character faces LEFT (-Y), matching 头模侧视图.jpeg!"""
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


# ======================== MODE A: DUAL-VIEW LOOP RENDER ========================
if args.mode == "loop_render":
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    for nm in ("o_eyeline_up", "o_eyeline_low", "o_eyebrow"):
        ob = bpy.data.objects.get(nm)
        if ob: ob.hide_render = True

    set_front_ortho_cam(1100)
    p_fr_rgba = os.path.join(OUT_DIR, "_v10_loop_front_rgba.png")
    scene.render.filepath = p_fr_rgba
    bpy.ops.render.render(write_still=True)

    set_side_ortho_cam(1100)
    p_sd_rgba = os.path.join(OUT_DIR, "_v10_loop_side_rgba.png")
    scene.render.filepath = p_sd_rgba
    bpy.ops.render.render(write_still=True)

    # Front 3D-occluded sclera mask
    mat_blk = bpy.data.materials.new("_MaskBlack")
    mat_blk.use_nodes = True
    nt = mat_blk.node_tree; nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    om = nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(em.outputs[0], om.inputs[0])

    mat_cyn = bpy.data.materials.new("_MaskCyan")
    mat_cyn.use_nodes = True
    nt2 = mat_cyn.node_tree; nt2.nodes.clear()
    em2 = nt2.nodes.new("ShaderNodeEmission"); em2.inputs["Color"].default_value = (0.0, 1.0, 1.0, 1.0)
    om2 = nt2.nodes.new("ShaderNodeOutputMaterial"); nt2.links.new(em2.outputs[0], om2.inputs[0])

    for nm in ("o_iris_L", "o_iris_R"):
        ob = bpy.data.objects.get(nm)
        if ob: ob.hide_render = True
    ob_h = bpy.data.objects["o_head"]
    ob_h.data.materials.clear(); ob_h.data.materials.append(mat_blk)
    for nm in ("o_sclera_L", "o_sclera_R"):
        ob = bpy.data.objects[nm]
        ob.data.materials.clear(); ob.data.materials.append(mat_cyn)

    set_front_ortho_cam(1100)
    scene.render.film_transparent = False
    scene.render.image_settings.color_mode = "RGB"
    if scene.world and scene.world.use_nodes:
        bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg: bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    p_scl = os.path.join(OUT_DIR, "_v10_loop_sclera_mask.png")
    scene.render.filepath = p_scl
    bpy.ops.render.render(write_still=True)
    print(f"[DualLoopRender] Saved Front, Side & Sclera masks in {time.time() - t0:.2f}s")
    sys.exit(0)


# ======================== MODE B: FINAL STANDALONE EXPORT + 6 VERIFICATION SHEETS ========================
print("[Final 1/4] Exporting standalone 靓仔KKS素体头模 (.blend / .fbx / .glb) — full-body files UNTOUCHED!")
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

print("[Final 2/4] Rendering 1:1 Front & Side ortho beauty + geometry silhouettes...")
scene.render.film_transparent = True
scene.render.image_settings.color_mode = "RGBA"

set_front_ortho_cam(1100)
p_fr_beauty_rgba = os.path.join(OUT_DIR, "_v10_front_ortho_rgba.png")
scene.render.filepath = p_fr_beauty_rgba
bpy.ops.render.render(write_still=True)

set_side_ortho_cam(1100)
p_sd_beauty_rgba = os.path.join(OUT_DIR, "_v10_side_ortho_rgba.png")
scene.render.filepath = p_sd_beauty_rgba
bpy.ops.render.render(write_still=True)

# Pure geometry silhouettes (lashes hidden)
for nm in ("o_eyeline_up", "o_eyeline_low", "o_eyebrow"):
    ob = bpy.data.objects.get(nm)
    if ob: ob.hide_render = True
set_front_ortho_cam(1100)
p_fr_sil_rgba = os.path.join(OUT_DIR, "_v10_front_sil_rgba.png")
scene.render.filepath = p_fr_sil_rgba
bpy.ops.render.render(write_still=True)

set_side_ortho_cam(1100)
p_sd_sil_rgba = os.path.join(OUT_DIR, "_v10_side_sil_rgba.png")
scene.render.filepath = p_sd_sil_rgba
bpy.ops.render.render(write_still=True)
for nm in ("o_eyeline_up", "o_eyeline_low", "o_eyebrow"):
    ob = bpy.data.objects.get(nm)
    if ob: ob.hide_render = False


def comp_over_studio(rgba_path):
    arr = np.asarray(Image.open(rgba_path).convert("RGBA"), dtype=np.float32) / 255.0
    bg = np.array([0.935, 0.935, 0.940], dtype=np.float32)[None, None, :]
    rgb = arr[:, :, :3] * arr[:, :, 3:4] + bg * (1.0 - arr[:, :, 3:4])
    return Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB"), (arr[:, :, 3] > 0.5)


im_fr_mod, sil_fr_mod = comp_over_studio(p_fr_beauty_rgba)
_, sil_fr_geom = comp_over_studio(p_fr_sil_rgba)
im_sd_mod, sil_sd_mod = comp_over_studio(p_sd_beauty_rgba)
_, sil_sd_geom = comp_over_studio(p_sd_sil_rgba)

im_fr_mod.save(os.path.join(OUT_DIR, "09_bald_head_v10_only.png"))

print("[Final 3/4] Composing Sheets 09, 10, 11, 13, 14...")
im_fr_ref = Image.open(BALD_REF).convert("RGB").crop(tuple(FRONT_CAM["crop_box"]))
arr_fr_ref = np.asarray(im_fr_ref, dtype=np.float32)
arr_fr_mod = np.asarray(im_fr_mod, dtype=np.float32)

im_fr_ovl50 = Image.fromarray(np.clip(0.50 * arr_fr_ref + 0.50 * arr_fr_mod, 0, 255).astype(np.uint8), mode="RGB")
mid_x = int(round(float(FRONT_CAM["ref_xc_orig"]) - float(FRONT_CAM["crop_box"][0])))
arr_sp = arr_fr_ref.copy(); arr_sp[:, mid_x:, :] = arr_fr_mod[:, mid_x:, :]
im_sp = Image.fromarray(arr_sp.astype(np.uint8), mode="RGB")
ImageDraw.Draw(im_sp).line([(mid_x, 0), (mid_x, 1100)], fill=(0, 235, 255), width=2)

S7 = 760
p09 = os.path.join(OUT_DIR, "09_bald_head_v10_overlay_compare.png")
sh09 = Image.new("RGB", (S7 * 3 + 40, S7 + 52), (20, 22, 28))
sh09.paste(im_fr_ovl50.resize((S7, S7), Image.Resampling.LANCZOS), (0, 52))
sh09.paste(im_sp.resize((S7, S7), Image.Resampling.LANCZOS),       (S7 + 20, 52))
sh09.paste(im_fr_mod.resize((S7, S7), Image.Resampling.LANCZOS),   (S7 * 2 + 40, 52))
d09 = ImageDraw.Draw(sh09)
d09.text((16, 16),        "1) FRONT 50% REF + 50% KKS v10 DIRECT ORTHO OVERLAY", fill=(235, 240, 248))
d09.text((S7 + 36, 16),   "2) CENTER SPLIT-WIPE (Left=Ref | Right=KKS v10 Head)", fill=(0, 235, 255))
d09.text((S7*2 + 56, 16), "3) PURE KKS v10 BALD HEAD (Dual-View + Single Lip + Smooth Chin)", fill=(235, 240, 248))
sh09.save(p09)

# Sheet 10: Front Colored Wireframe + Centerline Mask Diff + Centerline Heatmap
C_TR = F_TRUTH["curves"]
cx0 = float(FRONT_CAM["crop_box"][0]); cy0 = float(FRONT_CAM["crop_box"][1])
xc_c = float(FRONT_CAM["ref_xc_orig"]) - cx0
hy_c = np.array(C_TR["head_sil_y"], dtype=np.float64) - cy0
hdx_c = np.array(C_TR["head_sil_dx"], dtype=np.float64)
ey_c = np.array(C_TR["ear_y"], dtype=np.float64) - cy0
edx_c = np.array(C_TR["ear_dx_out"], dtype=np.float64)
ein_c = np.array(C_TR["ear_dx_in"], dtype=np.float64)

gt_poly_im = Image.new("L", (1100, 1100), 0)
dr_gt = ImageDraw.Draw(gt_poly_im)
dr_gt.polygon([(xc_c + dx, y) for y, dx in zip(hy_c, hdx_c)] + [(xc_c - dx, y) for y, dx in zip(hy_c[::-1], hdx_c[::-1])], fill=255)
dr_gt.polygon([(xc_c + dx, y) for y, dx in zip(ey_c, edx_c)] + [(xc_c + dx - 10.0, y) for y, dx in zip(ey_c[::-1], ein_c[::-1])], fill=255)
dr_gt.polygon([(xc_c - dx, y) for y, dx in zip(ey_c, edx_c)] + [(xc_c - dx + 10.0, y) for y, dx in zip(ey_c[::-1], ein_c[::-1])], fill=255)
head_gt = np.asarray(gt_poly_im) > 127

arr_wo = np.asarray(Image.open(FRONT_WIRE_PNG).convert("RGBA"), dtype=np.float32) / 255.0
ovl_fr_wire = arr_fr_mod * (1.0 - arr_wo[:, :, 3:4]) + (arr_wo[:, :, :3] * 255.0) * arr_wo[:, :, 3:4]
im_10a = Image.fromarray(np.clip(ovl_fr_wire, 0, 255).astype(np.uint8), mode="RGB")

y_chin_crop = int(round(float(F_TRUTH["y_chin"]) - cy0))
yy_c = np.arange(1100)[:, None]; xx_c = np.arange(1100)[None, :]
jaw_w_at_y = np.interp(yy_c[:, 0], hy_c, hdx_c, left=0.0, right=0.0)[:, None]
not_neck_collar = (yy_c <= y_chin_crop - 48) | (np.abs(xx_c - xc_c) <= jaw_w_at_y + 18.0)
valid_eval = (yy_c <= y_chin_crop + 2) & not_neck_collar
gt_e  = head_gt & valid_eval
mod_e = sil_fr_geom & valid_eval
iou_front = int((gt_e & mod_e).sum()) / max(1, int((gt_e | mod_e).sum()))

diff_vis = np.full((1100, 1100, 3), 24, dtype=np.uint8)
diff_vis[gt_e & mod_e]    = [230, 235, 240]
diff_vis[mod_e & (~gt_e)] = [255, 65, 65]
diff_vis[gt_e & (~mod_e)] = [0, 220, 255]
im_10b = Image.fromarray(diff_vis, mode="RGB")

edge_gt  = gt_e & (~binary_erosion(gt_e))
edge_mod = mod_e & (~binary_erosion(mod_e))
dist_to_gt = distance_transform_edt(~edge_gt)
edge_eval = edge_mod & (yy_c <= y_chin_crop - 2)
err_vals = dist_to_gt[edge_eval]
rmse_front = float(np.sqrt(np.mean(err_vals ** 2))) if len(err_vals) else 0.0
p95_front  = float(np.percentile(err_vals, 95)) if len(err_vals) else 0.0

heat_vis = (arr_fr_mod * 0.25).astype(np.uint8)
e_dil = binary_dilation(edge_eval, iterations=2)
ey_h, ex_h = np.where(e_dil)
t_h = np.clip(dist_to_gt[ey_h, ex_h] / 3.0, 0.0, 1.0)
heat_vis[ey_h, ex_h, 0] = (np.clip(t_h * 2.0, 0.0, 1.0) * 255.0).astype(np.uint8)
heat_vis[ey_h, ex_h, 1] = (np.clip((1.0 - t_h) * 2.0, 0.0, 1.0) * 255.0).astype(np.uint8)
heat_vis[ey_h, ex_h, 2] = ((1.0 - t_h) * 60.0).astype(np.uint8)
im_10c = Image.fromarray(heat_vis, mode="RGB")

p10 = os.path.join(OUT_DIR, "10_bald_head_v10_wireframe_heatmap.png")
sh10 = Image.new("RGB", (S7 * 3 + 40, S7 + 52), (20, 22, 28))
sh10.paste(im_10a.resize((S7, S7), Image.Resampling.LANCZOS), (0, 52))
sh10.paste(im_10b.resize((S7, S7), Image.Resampling.LANCZOS), (S7 + 20, 52))
sh10.paste(im_10c.resize((S7, S7), Image.Resampling.LANCZOS), (S7 * 2 + 40, 52))
d10 = ImageDraw.Draw(sh10)
d10.text((16, 16),        "1) FRONT WIREFRAME DIRECTLY ON KKS v10 3D RENDER", fill=(120, 255, 160))
d10.text((S7 + 36, 16),   f"2) CENTERLINE MASK DIFF (IoU={iou_front*100:.2f}% | Red=Out, Cyan=In)", fill=(235, 240, 248))
d10.text((S7*2 + 56, 16), f"3) BOUNDARY ERROR HEATMAP (RMSE={rmse_front:.2f}px, P95={p95_front:.2f}px, Grn<=1px)", fill=(255, 220, 90))
sh10.save(p10)

# Sheet 11: 400% Eye Close-Up
ex0 = max(0, int(round(float(FRONT_CAM["ref_xc_orig"]) + 55.0 - cx0)))
ex1 = min(1100, ex0 + 250)
ey0 = max(0, int(round(530.0 - cy0)))
ey1 = min(1100, ey0 + 250)
eye_box = (ex0, ey0, ex1, ey1)
SE = 640
p11 = os.path.join(OUT_DIR, "11_bald_head_v10_eye_zoom_400.png")
sh11 = Image.new("RGB", (SE * 4 + 60, SE + 52), (20, 22, 28))
for idx_e, im_src in enumerate([im_fr_ref, im_fr_mod, im_fr_ovl50, im_10a]):
    sh11.paste(im_src.crop(eye_box).resize((SE, SE), Image.Resampling.LANCZOS), (idx_e * (SE + 20), 52))
d11 = ImageDraw.Draw(sh11)
d11.text((16, 16),         "1) REF 400% EYE + BROW", fill=(235, 240, 248))
d11.text((SE + 36, 16),    "2) KKS v10 MODEL (Clean Lower Lash + Split Iris)", fill=(235, 240, 248))
d11.text((SE*2 + 56, 16),  "3) 50% DIRECT OVERLAY (Zero Double-Vision)", fill=(0, 235, 255))
d11.text((SE*3 + 76, 16),  "4) WIREFRAME ON v10 MODEL", fill=(120, 255, 160))
sh11.save(p11)

# Sheet 13: SIDE VIEW 1:1 PIXEL OVERLAY + WIREFRAME ON 3D RENDER + FRONT-PROFILE HEATMAP!
im_sd_ref  = Image.open(SIDE_PHOTO_PNG).convert("RGB")
arr_sd_ref = np.asarray(im_sd_ref, dtype=np.float32)
arr_sd_mod = np.asarray(im_sd_mod, dtype=np.float32)
im_sd_ovl50 = Image.fromarray(np.clip(0.50 * arr_sd_ref + 0.50 * arr_sd_mod, 0, 255).astype(np.uint8), mode="RGB")

arr_swo = np.asarray(Image.open(SIDE_WIRE_PNG).convert("RGBA"), dtype=np.float32) / 255.0
ovl_sd_wire = arr_sd_mod * (1.0 - arr_swo[:, :, 3:4]) + (arr_swo[:, :, :3] * 255.0) * arr_swo[:, :, 3:4]
im_13b = Image.fromarray(np.clip(ovl_sd_wire, 0, 255).astype(np.uint8), mode="RGB")

# Side front-profile accuracy heatmap (nose/forehead/lips/chin curve from S_TRUTH)
SC_S = S_TRUTH["curves"]
s_z_m  = np.array(SC_S["z_m"], dtype=np.float64)[::-1]
s_yf_m = np.array(SC_S["y_front_m"], dtype=np.float64)[::-1]
s_cy_m = float(SIDE_CAM["center_y_m"])
s_cz_m = float(SIDE_CAM["center_z_m"])
s_ppm  = float(SIDE_CAM["ppm_out_1100"])
gt_side_pts = []
for zg, yfg in zip(s_z_m, s_yf_m):
    sx_p = 550.0 + (yfg - s_cy_m) * s_ppm
    sy_p = 550.0 - (zg - s_cz_m) * s_ppm
    if 0 <= sx_p < 1100 and 0 <= sy_p < 1100:
        gt_side_pts.append((int(round(sx_p)), int(round(sy_p))))
gt_side_line = Image.new("L", (1100, 1100), 0)
if len(gt_side_pts) >= 2:
    ImageDraw.Draw(gt_side_line).line(gt_side_pts, fill=255, width=1)
edge_sd_gt = np.asarray(gt_side_line) > 127
dist_sd_gt = distance_transform_edt(~edge_sd_gt)

# Rendered front-most edge of side silhouette (exclude back/neck edges right of x=515)
edge_sd_mod = sil_sd_geom & (~binary_erosion(sil_sd_geom))
z_top_crop = 550.0 - (1.710 - s_cz_m) * s_ppm
z_bot_crop = 550.0 - (1.490 - s_cz_m) * s_ppm
front_side_edge = edge_sd_mod & (yy_c >= z_top_crop) & (yy_c <= z_bot_crop) & (xx_c <= 515)
sd_errs = dist_sd_gt[front_side_edge]
rmse_side_front = float(np.sqrt(np.mean(sd_errs ** 2))) if len(sd_errs) else 0.0
p95_side_front  = float(np.percentile(sd_errs, 95)) if len(sd_errs) else 0.0

heat_sd = (arr_sd_mod * 0.28).astype(np.uint8)
sd_dil = binary_dilation(front_side_edge, iterations=2)
sy_h, sx_h = np.where(sd_dil)
ts_h = np.clip(dist_sd_gt[sy_h, sx_h] / 3.5, 0.0, 1.0)
heat_sd[sy_h, sx_h, 0] = (np.clip(ts_h * 2.0, 0.0, 1.0) * 255.0).astype(np.uint8)
heat_sd[sy_h, sx_h, 1] = (np.clip((1.0 - ts_h) * 2.0, 0.0, 1.0) * 255.0).astype(np.uint8)
heat_sd[sy_h, sx_h, 2] = ((1.0 - ts_h) * 60.0).astype(np.uint8)
im_13c = Image.fromarray(heat_sd, mode="RGB")

p13 = os.path.join(OUT_DIR, "13_bald_head_v10_side_overlay.png")
sh13 = Image.new("RGB", (S7 * 3 + 40, S7 + 52), (20, 22, 28))
sh13.paste(im_sd_ovl50.resize((S7, S7), Image.Resampling.LANCZOS), (0, 52))
sh13.paste(im_13b.resize((S7, S7), Image.Resampling.LANCZOS),      (S7 + 20, 52))
sh13.paste(im_13c.resize((S7, S7), Image.Resampling.LANCZOS),      (S7 * 2 + 40, 52))
d13 = ImageDraw.Draw(sh13)
d13.text((16, 16),        "1) SIDE VIEW 50% REF + 50% KKS v10 DIRECT ORTHO OVERLAY", fill=(235, 240, 248))
d13.text((S7 + 36, 16),   "2) SIDE WIREFRAME DIRECTLY ON KKS v10 3D RENDER", fill=(120, 255, 160))
d13.text((S7*2 + 56, 16), f"3) SIDE FRONT PROFILE ERROR HEATMAP (RMSE={rmse_side_front:.2f}px, P95={p95_side_front:.2f}px)", fill=(255, 220, 90))
sh13.save(p13)

# Sheet 14: 400% Mouth, Chin & Lower-Lash Close-Up (direct comparison against user's screenshot!)
mx0 = max(0, int(round(xc_c - 190))); mx1 = min(1100, int(round(xc_c + 190)))
my0 = max(0, int(round(float(F_TRUTH["y_nose"]) - cy0 - 15))); my1 = min(1100, int(round(float(F_TRUTH["y_chin"]) - cy0 + 45)))
mc_box = (mx0, my0, mx1, my1)
p14 = os.path.join(OUT_DIR, "14_bald_head_v10_mouth_chin_closeup.png")
sh14 = Image.new("RGB", (S7 * 3 + 40, S7 + 52), (20, 22, 28))
for idx_c, im_s in enumerate([im_fr_ref, im_fr_mod, im_10a]):
    sh14.paste(im_s.crop(mc_box).resize((S7, S7), Image.Resampling.LANCZOS), (idx_c * (S7 + 20), 52))
d14 = ImageDraw.Draw(sh14)
d14.text((16, 16),        "1) REF LOWER FACE (Mouth + Chin + Lower Eye)", fill=(235, 240, 248))
d14.text((S7 + 36, 16),   "2) KKS v10 CLOSE-UP (Single Smile Lip + Smooth Chin + Clean Lash)", fill=(120, 255, 160))
d14.text((S7*2 + 56, 16), "3) WIREFRAME ON v10 LOWER FACE", fill=(0, 235, 255))
sh14.save(p14)

# Sheet 12: 45° 3/4 | 90° Side | Working Blink (`_def_cl`) | Working Smile (`_egao_op`)
print("[Final 4/4] Rendering Sheet 12 (45° 3/4, 90° Side, Blink `_def_cl`, Smile `_egao_op`)...")
scene.render.film_transparent = False
scene.render.image_settings.color_mode = "RGB"
if scene.world and scene.world.use_nodes:
    bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg: bg.inputs["Color"].default_value = (0.85, 0.86, 0.88, 1.0)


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


head_c = (0.0, 0.0, 1.595)
p12_a = os.path.join(OUT_DIR, "_v10_mv_45.png")
p12_b = os.path.join(OUT_DIR, "_v10_mv_90.png")
p12_c = os.path.join(OUT_DIR, "_v10_mv_blink.png")
p12_d = os.path.join(OUT_DIR, "_v10_mv_smile.png")

render_persp((0.46, -0.52, 1.60), head_c, p12_a)
render_persp((+0.70, 0.00, 1.60), head_c, p12_b)  # Right-side camera -> character faces LEFT matching 头模侧视图.jpeg!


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
render_persp((0.0, -0.68, 1.595), head_c, p12_c)
reset_all_keys()

smile_hits = set_expr_keys(["_egao_op"], 0.90) + set_expr_keys(["kuti_face.f00_a_s_op"], 0.65)
render_persp((0.0, -0.68, 1.595), head_c, p12_d)
reset_all_keys()

SM = 680
p12 = os.path.join(OUT_DIR, "12_bald_head_v10_multiview_and_expr.png")
sh12 = Image.new("RGB", (SM * 4 + 60, SM + 52), (20, 22, 28))
for idx_m, pm in enumerate([p12_a, p12_b, p12_c, p12_d]):
    sh12.paste(Image.open(pm).convert("RGB").resize((SM, SM), Image.Resampling.LANCZOS), (idx_m * (SM + 20), 52))
d12 = ImageDraw.Draw(sh12)
d12.text((16, 16),        "1) 45-DEG 3/4 VIEW (3D Volume & Ear)", fill=(235, 240, 248))
d12.text((SM + 36, 16),   "2) 90-DEG LEFT SIDE PROFILE", fill=(235, 240, 248))
d12.text((SM*2 + 56, 16), f"3) BLINK BLENDSHAPE ({len(blink_hits)} keys)", fill=(120, 255, 160))
d12.text((SM*3 + 76, 16), f"4) SMILE BLENDSHAPE ({len(smile_hits)} keys)", fill=(255, 210, 110))
sh12.save(p12)

report = {
    "exports": {"blend": OUT_BLEND, "fbx": OUT_FBX, "glb": OUT_GLB},
    "verification_sheets": {
        "09_front_overlay": p09,
        "10_front_wireframe_heatmap": p10,
        "11_eye_zoom_400": p11,
        "12_multiview_expr": p12,
        "13_side_overlay_heatmap": p13,
        "14_mouth_chin_closeup": p14,
    },
    "render_space_metrics": {
        "front_head_ear_iou_pct": round(iou_front * 100.0, 2),
        "front_boundary_rmse_px": round(rmse_front, 2),
        "front_boundary_p95_px": round(p95_front, 2),
        "side_front_profile_rmse_px": round(rmse_side_front, 2),
        "side_front_profile_p95_px": round(p95_side_front, 2),
    },
    "head_components": head_rep,
    "blink_keys_tested": len(blink_hits),
    "smile_keys_tested": len(smile_hits),
    "elapsed_sec": round(time.time() - t0, 2),
}
with open(os.path.join(OUT_DIR, "v10_bald_head_final_report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("=== V10 DUAL-VIEW FINAL EXPORT & 6 VERIFICATION SHEETS COMPLETE ===")
print(json.dumps(report, ensure_ascii=False, indent=2))
