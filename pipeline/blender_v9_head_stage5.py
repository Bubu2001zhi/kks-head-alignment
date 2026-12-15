# -*- coding: utf-8 -*-
r"""
Stage 5 Blender 5.3 Script for v9 Pixel-Level Standalone KKS Bald Head:
- Opens `靓仔全套_终末地渲染.blend` READ-ONLY (NEVER overwrites any `靓仔全套_*` file!).
- Strips all non-head objects (hair, clothes, accessories, tail, body, backups, ref images),
  keeping ONLY `Armature` + 9 native KKS head components + studio lighting/camera.
- Applies `work/kk_extracted/liangzai_solved_head_v9.npz` vertices + ALL Jacobian-mapped
  KKS BlendShapes (o_head 79, eyeline 26x2, eyebrow 33, sclera 25x2, noseline 60).
- Splits `EF_Ruri_Iris` into independent `EF_Ruri_Iris_L` & `EF_Ruri_Iris_R` bound to
  `v9_iris_L.png` & `v9_iris_R.png`, and binds `v9_face_albedo.png`, `v9_eyeline_up.png`,
  `v9_eyeline_low.png`, `v9_eyebrow.png`.
- Modes:
  * `--mode probe` : Renders fast 1100x1100 RGBA orthographic silhouette & sclera masks for
                     Render-in-the-Loop closed-loop residual correction.
  * `--mode export`: Saves `靓仔KKS素体头模.blend`, exports `.fbx` & `.glb`, and renders
                     all raw verification frames (ortho front, 45deg, 90deg, blink & smile).
"""
import os
import sys
import json
import math
import time
import numpy as np
import bpy
from mathutils import Vector

t0 = time.time()

argv = sys.argv
mode = "probe"
if "--" in argv:
    extra = argv[argv.index("--") + 1:]
    for i, a in enumerate(extra):
        if a == "--mode" and i + 1 < len(extra):
            mode = extra[i + 1]

ADDON_PARENT = os.path.expandvars(r"%APPDATA%\Blender Foundation\Blender\5.3\scripts\addons")
if ADDON_PARENT not in sys.path:
    sys.path.insert(0, ADDON_PARENT)

from character_material_bridge_user import (
    lighting as cmb_lighting,
    rig_runtime as cmb_rig,
    world_tint as cmb_world_tint,
)

SOLVED_NPZ  = os.path.abspath(r"work\kk_extracted\liangzai_solved_head_v9.npz")
PARAMS_JSON = os.path.expandvars(r"${KKS_MODEL_DIR}\liangzai_kk_face_params_v9.json")
OUT_DIR     = os.path.expandvars(r"${KKS_MODEL_DIR}\endfield_renders")
TEX_DIR     = os.path.join(OUT_DIR, "v9_textures")
PROBE_DIR   = os.path.abspath(r"work\kk_extracted")

OUT_BLEND   = os.path.expandvars(r"${KKS_MODEL_DIR}\靓仔KKS素体头模.blend")
OUT_FBX     = os.path.expandvars(r"${KKS_MODEL_DIR}\靓仔KKS素体头模.fbx")
OUT_GLB     = os.path.expandvars(r"${KKS_MODEL_DIR}\靓仔KKS素体头模.glb")

HEAD_MESH_NAMES = [
    "o_head", "o_eyeline_up", "o_eyeline_low", "o_eyebrow",
    "o_iris_L", "o_iris_R", "o_sclera_L", "o_sclera_R", "o_noseline",
]
KEEP_OBJ_NAMES = set(["Armature"] + HEAD_MESH_NAMES)

with open(PARAMS_JSON, "r", encoding="utf-8") as f:
    P_CFG = json.load(f)
BALD_CAM = P_CFG["bald_overlay_camera"]

# 1) Strip all non-head meshes/collections (NEVER touch full-body files on disk!)
remove_cols = [
    "Liangzai_Hair_Subdiv", "Liangzai_Accessories", "Liangzai_Clothes",
    "Liangzai_Tail", "Original_Tripo_Aligned_Backup", "Ref_Images",
]
for cn in remove_cols:
    c = bpy.data.collections.get(cn)
    if c:
        for ob in list(c.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.collections.remove(c)

# Also remove o_body_a_0 from KKS_Base so this file is strictly the standalone KKS Head!
ob_body = bpy.data.objects.get("o_body_a_0")
if ob_body:
    bpy.data.objects.remove(ob_body, do_unlink=True)

# Reset Armature pose bones to exact neutral rest pose
arm = bpy.data.objects.get("Armature")
if arm:
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
bpy.context.view_layer.update()

# 2) Install v9 solved vertices + Jacobian-mapped KKS BlendShapes
solved_data = np.load(SOLVED_NPZ, allow_pickle=True)
for nm in HEAD_MESH_NAMES:
    ob = bpy.data.objects.get(nm)
    if not ob or f"{nm}__verts" not in solved_data:
        continue
    verts_w = solved_data[f"{nm}__verts"].astype(np.float64)
    # Tiny forward -Y offset (toward camera) on lash/brow so skin never z-fights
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

    sn_key = f"{nm}__shape_names"
    if sn_key in solved_data:
        snames = [str(s) for s in solved_data[sn_key]]
        if len(snames) > 0:
            ob.shape_key_add(name="Basis", from_mix=False)
            rot3 = inv_mw.to_3x3()
            for ki, sname in enumerate(snames):
                kb = ob.shape_key_add(name=sname, from_mix=False)
                idxs = solved_data[f"{nm}__sk_idx_{ki}"]
                dels_w = solved_data[f"{nm}__sk_del_{ki}"]
                co_arr = local_cos.copy()
                for vi, dw in zip(idxs, dels_w):
                    dl = rot3 @ Vector((float(dw[0]), float(dw[1]), float(dw[2])))
                    co_arr[int(vi)] += np.array([dl.x, dl.y, dl.z], dtype=np.float32)
                kb.data.foreach_set("co", co_arr.ravel())
                kb.value = 0.0
    for p in ob.data.polygons:
        p.use_smooth = True
    ob.data.update()

nos = bpy.data.objects.get("o_noseline")
if nos:
    nos.hide_viewport = True
    nos.hide_render = True

# 3) Bind Stage 4 v9 UV-baked textures (and split EF_Ruri_Iris -> L & R independent materials!)
def load_img_srgb(path):
    im = bpy.data.images.load(path, check_existing=False)
    im.colorspace_settings.name = "sRGB"
    return im


def rebind_endfield_basemap(mat, img_path):
    if not mat or not mat.node_tree:
        return
    im = load_img_srgb(img_path)
    for n in mat.node_tree.nodes:
        if n.type == "TEX_IMAGE" and n.label == "_BaseMap":
            n.image = im


def rebind_alpha_card_mat(mat, img_path, tint_rgba=None, rough=0.62):
    if not mat or not mat.node_tree:
        return
    im = load_img_srgb(img_path)
    nt = mat.node_tree
    tex_node = None
    bsdf = None
    for n in nt.nodes:
        if n.type == "TEX_IMAGE":
            tex_node = n
            n.image = im
        elif n.type == "BSDF_PRINCIPLED":
            bsdf = n
    if tex_node and bsdf:
        # Connect Color directly from baked RGBA image if tint is None, else use calibrated tint
        if tint_rgba is not None:
            for l in list(nt.links):
                if l.to_node == bsdf and l.to_socket.name == "Base Color":
                    nt.links.remove(l)
            bsdf.inputs["Base Color"].default_value = tint_rgba
        else:
            nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = rough
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.08
        # Ensure Alpha is linked
        nt.links.new(tex_node.outputs["Alpha"], bsdf.inputs["Alpha"])


p_face   = os.path.join(TEX_DIR, "v9_face_albedo.png")
p_iris_l = os.path.join(TEX_DIR, "v9_iris_L.png")
p_iris_r = os.path.join(TEX_DIR, "v9_iris_R.png")
p_lash_u = os.path.join(TEX_DIR, "v9_eyeline_up.png")
p_lash_l = os.path.join(TEX_DIR, "v9_eyeline_low.png")
p_brow   = os.path.join(TEX_DIR, "v9_eyebrow.png")

if os.path.exists(p_face):
    rebind_endfield_basemap(bpy.data.materials.get("EF_Ruri_Face"), p_face)

# Split EF_Ruri_Iris into independent EF_Ruri_Iris_L & EF_Ruri_Iris_R
mat_iris_base = bpy.data.materials.get("EF_Ruri_Iris")
if mat_iris_base and os.path.exists(p_iris_l) and os.path.exists(p_iris_r):
    mat_iris_L = mat_iris_base.copy()
    mat_iris_L.name = "EF_Ruri_Iris_L"
    rebind_endfield_basemap(mat_iris_L, p_iris_l)

    mat_iris_R = mat_iris_base.copy()
    mat_iris_R.name = "EF_Ruri_Iris_R"
    rebind_endfield_basemap(mat_iris_R, p_iris_r)

    ob_il = bpy.data.objects.get("o_iris_L")
    ob_ir = bpy.data.objects.get("o_iris_R")
    if ob_il:
        ob_il.data.materials.clear()
        ob_il.data.materials.append(mat_iris_L)
    if ob_ir:
        ob_ir.data.materials.clear()
        ob_ir.data.materials.append(mat_iris_R)

if os.path.exists(p_lash_u):
    rebind_alpha_card_mat(bpy.data.materials.get("EF_LashUp"), p_lash_u, tint_rgba=None, rough=0.58)
if os.path.exists(p_lash_l):
    rebind_alpha_card_mat(bpy.data.materials.get("EF_LashLow"), p_lash_l, tint_rgba=None, rough=0.62)
if os.path.exists(p_brow):
    rebind_alpha_card_mat(bpy.data.materials.get("EF_Brow"), p_brow, tint_rgba=None, rough=0.65)

scene = bpy.context.scene
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
cmb_lighting.initialize(scene)
deps = bpy.context.evaluated_depsgraph_get()
cmb_world_tint.invalidate_receivers(scene)
cmb_world_tint.synchronize(scene, deps, receivers=True)
cmb_rig.sync_scene(scene, deps)
cmb_lighting.sync_scene(scene, deps, for_render=True, force=True)

# 4) Exact 1:1 Orthographic Camera matching crop_box [788, 80, 1888, 1180] (1100x1100)
cam_o = bpy.data.objects["_EF_Camera"]
scene.camera = cam_o
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.film_transparent = True


def set_ortho_1to1():
    cam_o.data.type = "ORTHO"
    cam_o.data.ortho_scale = float(BALD_CAM["ortho_scale_m"])
    cx = float(BALD_CAM["center_x_m"])
    cz = float(BALD_CAM["center_z_m"])
    cam_o.location = Vector((cx, -1.50, cz))
    cam_o.rotation_euler = (Vector((cx, 0.0, cz)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x = 1100
    scene.render.resolution_y = 1100
    bpy.context.view_layer.update()


def render_sclera_mask(out_path):
    """Render ONLY o_sclera_L & o_sclera_R with film_transparent=True so alpha is exact sclera contour."""
    prev_h = {}
    for nm in HEAD_MESH_NAMES:
        ob = bpy.data.objects.get(nm)
        if not ob:
            continue
        prev_h[nm] = ob.hide_render
        ob.hide_render = nm not in ("o_sclera_L", "o_sclera_R")
    set_ortho_1to1()
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    for nm, h in prev_h.items():
        ob = bpy.data.objects.get(nm)
        if ob:
            ob.hide_render = h


if mode == "probe":
    set_ortho_1to1()
    # Render pure head+ear silhouette + color pass
    scene.render.filepath = os.path.join(PROBE_DIR, "v9_probe_head_rgba.png")
    bpy.ops.render.render(write_still=True)
    # Render exact sclera mask pass
    render_sclera_mask(os.path.join(PROBE_DIR, "v9_probe_sclera_rgba.png"))
    print(f"[Blender Stage 5 PROBE] Done in {time.time()-t0:.2f}s")

elif mode == "export":
    # A) Render exact 1100x1100 RGBA front ortho + sclera mask
    set_ortho_1to1()
    scene.render.filepath = os.path.join(PROBE_DIR, "v9_raw_front_ortho.png")
    bpy.ops.render.render(write_still=True)
    render_sclera_mask(os.path.join(PROBE_DIR, "v9_raw_sclera_mask.png"))

    # B) Render 45-deg 3/4 view & 90-deg side view (with clean studio background!)
    scene.render.resolution_x = 900
    scene.render.resolution_y = 900
    cam_o.data.type = "PERSP"
    cam_o.data.lens = 85.0
    cz = float(BALD_CAM["center_z_m"])

    # 45-degree 3/4 view
    dist = 0.72
    ang45 = math.radians(42.0)
    cam_o.location = Vector((dist * math.sin(ang45), -dist * math.cos(ang45), cz + 0.01))
    cam_o.rotation_euler = (Vector((0.0, 0.0, cz - 0.005)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(PROBE_DIR, "v9_raw_view_45.png")
    bpy.ops.render.render(write_still=True)

    # 90-degree side profile view
    cam_o.location = Vector((dist, 0.0, cz + 0.01))
    cam_o.rotation_euler = (Vector((0.0, 0.0, cz - 0.005)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(PROBE_DIR, "v9_raw_view_90.png")
    bpy.ops.render.render(write_still=True)

    # C) Render KKS BlendShape expression checks (Blink & Smile/Open) from front ortho
    def set_shape_keys_by_substr(substrs, val):
        hit = []
        for nm in HEAD_MESH_NAMES:
            ob = bpy.data.objects.get(nm)
            if not ob or not ob.data.shape_keys:
                continue
            for kb in ob.data.shape_keys.key_blocks:
                if kb.name == "Basis":
                    continue
                low = kb.name.lower()
                if any(s in low for s in substrs):
                    kb.value = val
                    hit.append((nm, kb.name))
        return hit

    def reset_all_shape_keys():
        for nm in HEAD_MESH_NAMES:
            ob = bpy.data.objects.get(nm)
            if not ob or not ob.data.shape_keys:
                continue
            for kb in ob.data.shape_keys.key_blocks:
                if kb.name != "Basis":
                    kb.value = 0.0

    # Front perspective portrait camera for expression tests
    cam_o.data.type = "PERSP"
    cam_o.data.lens = 85.0
    cam_o.location = Vector((0.0, -0.72, cz + 0.005))
    cam_o.rotation_euler = (Vector((0.0, 0.0, cz - 0.005)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()

    # Check exact available eye-close and smile shape key names on o_head
    ob_h = bpy.data.objects.get("o_head")
    sk_names = [kb.name for kb in ob_h.data.shape_keys.key_blocks] if (ob_h and ob_h.data.shape_keys) else []
    print("Sample KKS shape keys on o_head:", sk_names[:20])

    # Expression 1: Blink / Eye Close (KKS uses `eyes_close` or `kuti_a` / `eye_face.f00_close` / `hitomi` etc.)
    reset_all_shape_keys()
    blink_cands = [s for s in sk_names if ("close" in s.lower() or "wink" in s.lower() or "smile" in s.lower()) and ("eye" in s.lower() or "mabataki" in s.lower())]
    blink_key = next((s for s in sk_names if "eye" in s.lower() and "close" in s.lower() and "_l" not in s.lower() and "_r" not in s.lower()), None)
    if blink_key is None:
        blink_key = next((s for s in sk_names if "close" in s.lower() or "mabataki" in s.lower()), None)
    if blink_key:
        # Apply exact matching key across all head components that share that key name
        for nm in HEAD_MESH_NAMES:
            ob = bpy.data.objects.get(nm)
            if ob and ob.data.shape_keys:
                for kb in ob.data.shape_keys.key_blocks:
                    if kb.name == blink_key or (blink_key.split(".")[-1] in kb.name and "eye" in kb.name.lower()):
                        kb.value = 1.0
    else:
        set_shape_keys_by_substr(["close"], 1.0)
    print(f"Applied blink key: {blink_key}")
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(PROBE_DIR, "v9_raw_expr_blink.png")
    bpy.ops.render.render(write_still=True)

    # Expression 2: Smile / Happy Open Mouth
    reset_all_shape_keys()
    smile_key = next((s for s in sk_names if ("smile" in s.lower() or "happy" in s.lower() or "kuti_a" in s.lower() or "a_l" in s.lower() or "mouth_a" in s.lower()) and "eye" not in s.lower()), None)
    if smile_key is None:
        smile_key = next((s for s in sk_names if "kuti" in s.lower() or "mouth" in s.lower() or "egao" in s.lower()), None)
    if smile_key:
        for nm in HEAD_MESH_NAMES:
            ob = bpy.data.objects.get(nm)
            if ob and ob.data.shape_keys:
                for kb in ob.data.shape_keys.key_blocks:
                    if kb.name == smile_key:
                        kb.value = 0.85
    # Also gently smile eyes if available
    eye_smile = next((s for s in sk_names if "eye" in s.lower() and ("smile" in s.lower() or "egao" in s.lower() or "happy" in s.lower())), None)
    if eye_smile:
        for nm in HEAD_MESH_NAMES:
            ob = bpy.data.objects.get(nm)
            if ob and ob.data.shape_keys:
                for kb in ob.data.shape_keys.key_blocks:
                    if kb.name == eye_smile or (eye_smile.split(".")[-1] in kb.name and "eye" in kb.name.lower()):
                        kb.value = 0.65
    print(f"Applied smile keys: mouth={smile_key}, eye={eye_smile}")
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(PROBE_DIR, "v9_raw_expr_smile.png")
    bpy.ops.render.render(write_still=True)

    # Reset ALL shape keys to 0.0 and camera back to clean 1:1 ortho before saving!
    reset_all_shape_keys()
    set_ortho_1to1()

    # D) Save standalone .blend (pack textures for portability!)
    try:
        bpy.ops.file.pack_all()
    except Exception as e:
        print("Warning pack_all:", e)
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"Saved standalone Blend: {OUT_BLEND}")

    # E) Export standalone .fbx (Armature + visible KKS head meshes)
    bpy.ops.object.select_all(action="DESELECT")
    if arm:
        arm.select_set(True)
    for nm in HEAD_MESH_NAMES:
        ob = bpy.data.objects.get(nm)
        if ob and nm != "o_noseline":
            ob.hide_viewport = False
            ob.hide_render = False
            ob.select_set(True)
    if arm:
        bpy.context.view_layer.objects.active = arm

    bpy.ops.export_scene.fbx(
        filepath=OUT_FBX,
        use_selection=True,
        object_types={"ARMATURE", "MESH"},
        use_mesh_modifiers=False,
        add_leaf_bones=False,
        bake_anim=False,
        path_mode="COPY",
        embed_textures=True,
        axis_forward="-Z",
        axis_up="Y",
    )
    print(f"Saved standalone FBX: {OUT_FBX}")

    # F) Export standalone .glb (with morph targets / shape keys & skinning)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        use_selection=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_skins=True,
        export_morph=True,
        export_morph_normal=True,
        export_yup=True,
    )
    print(f"Saved standalone GLB: {OUT_GLB}")
    print(f"[Blender Stage 5 EXPORT] COMPLETE in {time.time()-t0:.2f}s")
