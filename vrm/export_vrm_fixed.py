# -*- coding: utf-8 -*-
"""Complete fixed VRM export (full pipeline from original export_vrm.py, with the
texture-before-mtoon ordering bug fixed)."""
import os, json, bpy

SRC = os.path.expandvars(r"${KKS_MODEL_DIR}\靓仔女仆_R5.1.blend")
OUT = os.path.expandvars(r"${VRM_OUT_DIR}\Liangzai_Maid_R5.1.vrm")

bpy.ops.wm.open_mainfile(filepath=SRC)
arm = bpy.data.objects["Armature"]

# 1. Reset pose & disable IK custom props
for k in ("IK Leg.L", "IK Arm.L", "IK Leg.R", "IK Arm.R"):
    if k in arm:
        arm[k] = 0.0
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="POSE")
for pb in arm.pose.bones:
    pb.location = (0.0, 0.0, 0.0)
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    pb.rotation_euler = (0.0, 0.0, 0.0)
    pb.scale = (1.0, 1.0, 1.0)
bpy.ops.object.mode_set(mode="OBJECT")

# 2. Keep only Armature and visible character meshes parented to Armature
keep_objs = {arm}
for o in bpy.data.objects:
    if o.type == "MESH" and o.parent == arm and o.visible_get() and not o.hide_render:
        keep_objs.add(o)
for o in list(bpy.data.objects):
    if o not in keep_objs:
        bpy.data.objects.remove(o, do_unlink=True)

# 3. Apply non-ARMATURE modifiers, clean weights/shape keys
for o in list(keep_objs):
    if o.type != "MESH":
        continue
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    for mod in list(o.modifiers):
        if mod.type != "ARMATURE":
            try:
                bpy.ops.object.modifier_apply(modifier=mod.name)
            except Exception as e:
                print(f"Warn applying {mod.name} on {o.name}: {e}")
    if o.data.shape_keys:
        for kb in o.data.shape_keys.key_blocks:
            kb.value = 0.0
    if len(o.vertex_groups) > 0:
        needs_limit = any(len(v.groups) > 4 for v in o.data.vertices)
        if needs_limit:
            bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    o.select_set(False)

# 4. Downscale textures > 2048
for img in bpy.data.images:
    w, h = img.size[0], img.size[1]
    if w > 2048 or h > 2048:
        scale = 2048.0 / max(w, h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        print(f"Scaling image {img.name}: {w}x{h} -> {nw}x{nh}")
        img.scale(nw, nh)

# 5. Resolve base images BEFORE enabling mtoon (KEY FIX)
used_mats = set()
for o in keep_objs:
    if o.type == "MESH":
        for m in o.data.materials:
            if m:
                used_mats.add(m)

def find_base_image(m):
    nt = m.node_tree
    if not nt:
        return None
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image and n.label == "_BaseMap":
            return n.image
    p = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if p:
        bc = p.inputs["Base Color"]
        if bc.is_linked:
            fn = bc.links[0].from_node
            if fn.type == "TEX_IMAGE" and fn.image:
                return fn.image
    return None

base_imgs = {m.name: find_base_image(m) for m in used_mats}

# constant colors / principled rgb fallback
const_colors = {}
for m in used_mats:
    nt = m.node_tree
    if not nt:
        continue
    p = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if p:
        bc = p.inputs["Base Color"]
        if not bc.is_linked:
            const_colors[m.name] = tuple(bc.default_value)
        elif bc.links[0].from_node.type == "RGB":
            const_colors[m.name] = tuple(bc.links[0].from_node.outputs[0].default_value)

# also bump images
bump_imgs = {}
for m in used_mats:
    nt = m.node_tree
    if nt:
        for n in nt.nodes:
            if n.type == "TEX_IMAGE" and n.image and n.label == "_BumpMap" and not n.image.name.startswith("RuriNeutral"):
                bump_imgs[m.name] = n.image
                break

ALPHA_BLEND_MATS = {"R4 · Brow", "R4 · Lower", "R4 · Lash", "R4 · Iris"}
DOUBLE_SIDED_KEYWORDS = ("Hair", "飘带", "Skirt", "Apron", "Lash", "Lower", "Brow", "Ribbon", "Ear")

for m in used_mats:
    img = base_imgs.get(m.name)
    ext = m.vrm_addon_extension
    mtoon = ext.mtoon1
    mtoon.enabled = True

    if img is not None:
        mtoon.pbr_metallic_roughness.base_color_texture.index.source = img
        mtoon.pbr_metallic_roughness.base_color_factor = (1.0, 1.0, 1.0, 1.0)
        mtoon.extensions.vrmc_materials_mtoon.shade_multiply_texture.source = img
        if "Body" in m.name or "Face" in m.name:
            mtoon.extensions.vrmc_materials_mtoon.shade_color_factor = (0.86, 0.77, 0.76)
        else:
            mtoon.extensions.vrmc_materials_mtoon.shade_color_factor = (0.76, 0.74, 0.80)
    elif m.name in const_colors:
        c = const_colors[m.name]
        mtoon.pbr_metallic_roughness.base_color_factor = (c[0], c[1], c[2], c[3])
        mtoon.extensions.vrmc_materials_mtoon.shade_color_factor = (
            max(0.0, c[0] * 0.72), max(0.0, c[1] * 0.72), max(0.0, c[2] * 0.76))
    else:
        mtoon.pbr_metallic_roughness.base_color_factor = (1.0, 1.0, 1.0, 1.0)
        mtoon.extensions.vrmc_materials_mtoon.shade_color_factor = (0.72, 0.72, 0.76)

    if m.name in bump_imgs:
        mtoon.normal_texture.index.source = bump_imgs[m.name]

    # clear inherited emissive (Principled Emission 1.26 made iris/sclera glow white in MateEngine)
    mtoon.emissive_factor = (0.0, 0.0, 0.0)
    mtoon.emissive_texture.index.source = None

    mtoon.extensions.vrmc_materials_mtoon.shading_toony_factor = 0.85
    mtoon.extensions.vrmc_materials_mtoon.shading_shift_factor = -0.05
    mtoon.alpha_mode = "BLEND" if m.name in ALPHA_BLEND_MATS else "OPAQUE"
    if any(kw in m.name for kw in DOUBLE_SIDED_KEYWORDS):
        mtoon.double_sided = True

print("material base textures bound:", sum(1 for m in used_mats if base_imgs.get(m.name)))

# 6. VRM 1.0 Metadata & Humanoid Bones
vrm_ext = arm.data.vrm_addon_extension
vrm_ext.spec_version = "1.0"
vrm1 = vrm_ext.vrm1
meta = vrm1.meta
meta.vrm_name = "Liangzai_Maid_R5.1"
meta.version = "5.1"
if len(meta.authors) == 0:
    a = meta.authors.add()
    a.value = "User"
meta.avatar_permission = "everyone"
meta.commercial_usage = "personalNonProfit"
meta.modification = "allowModification"

hb = vrm1.humanoid.human_bones
BONE_MAP = {
    "hips": "cf_j_hips", "spine": "cf_j_spine01", "chest": "cf_j_spine02",
    "upper_chest": "cf_j_spine03", "neck": "cf_j_neck", "head": "cf_j_head",
    "left_shoulder": "cf_j_shoulder_L", "left_upper_arm": "cf_j_arm00_L",
    "left_lower_arm": "cf_j_forearm01_L", "left_hand": "cf_j_hand_L",
    "right_shoulder": "cf_j_shoulder_R", "right_upper_arm": "cf_j_arm00_R",
    "right_lower_arm": "cf_j_forearm01_R", "right_hand": "cf_j_hand_R",
    "left_upper_leg": "cf_j_thigh00_L", "left_lower_leg": "cf_j_leg01_L",
    "left_foot": "cf_j_foot_L", "left_toes": "cf_j_toes_L",
    "right_upper_leg": "cf_j_thigh00_R", "right_lower_leg": "cf_j_leg01_R",
    "right_foot": "cf_j_foot_R", "right_toes": "cf_j_toes_R",
}
for side in ("L", "R"):
    BONE_MAP.update({
        f"left_thumb_metacarpal" if side == "L" else "right_thumb_metacarpal": f"cf_j_thumb01_{side}",
        f"left_thumb_proximal" if side == "L" else "right_thumb_proximal": f"cf_j_thumb02_{side}",
        f"left_thumb_distal" if side == "L" else "right_thumb_distal": f"cf_j_thumb03_{side}",
        f"left_index_proximal" if side == "L" else "right_index_proximal": f"cf_j_index01_{side}",
        f"left_index_intermediate" if side == "L" else "right_index_intermediate": f"cf_j_index02_{side}",
        f"left_index_distal" if side == "L" else "right_index_distal": f"cf_j_index03_{side}",
        f"left_middle_proximal" if side == "L" else "right_middle_proximal": f"cf_j_middle01_{side}",
        f"left_middle_intermediate" if side == "L" else "right_middle_intermediate": f"cf_j_middle02_{side}",
        f"left_middle_distal" if side == "L" else "right_middle_distal": f"cf_j_middle03_{side}",
        f"left_ring_proximal" if side == "L" else "right_ring_proximal": f"cf_j_ring01_{side}",
        f"left_ring_intermediate" if side == "L" else "right_ring_intermediate": f"cf_j_ring02_{side}",
        f"left_ring_distal" if side == "L" else "right_ring_distal": f"cf_j_ring03_{side}",
        f"left_little_proximal" if side == "L" else "right_little_proximal": f"cf_j_little01_{side}",
        f"left_little_intermediate" if side == "L" else "right_little_intermediate": f"cf_j_little02_{side}",
        f"left_little_distal" if side == "L" else "right_little_distal": f"cf_j_little03_{side}",
    })
for vrm_bone, rig_bone in BONE_MAP.items():
    if rig_bone in arm.data.bones:
        try:
            getattr(hb, vrm_bone).node.bone_name = rig_bone
        except Exception as e:
            print("bone assign fail", vrm_bone, e)

# 7. Expressions (same as original)
def add_morph(expr_obj, mesh_name, sk_name, weight=1.0):
    obj = bpy.data.objects.get(mesh_name)
    if not obj or not obj.data.shape_keys or sk_name not in obj.data.shape_keys.key_blocks:
        return
    b = expr_obj.morph_target_binds.add()
    b.node.mesh_object_name = mesh_name
    b.index = sk_name
    b.weight = weight

preset = vrm1.expressions.preset
EXPRESSION_BINDS = {
    "blink": [("o_head", "eye_face.f00_def_cl", 1.0), ("o_eyeline_up", "eye_line_u.elu00_def_cl", 1.0),
              ("o_eyeline_low", "eye_line_l.ell00_def_cl", 1.0), ("o_sclera_L", "eye_siroL.sL00_def_cl", 1.0),
              ("o_sclera_R", "eye_siroR.sR00_def_cl", 1.0)],
    "blink_left": [("o_head", "eye_face.f00_winkl_op", 1.0), ("o_eyeline_up", "eye_line_u.elu00_winkl_op", 1.0),
                   ("o_eyeline_low", "eye_line_l.ell00_winkl_op", 1.0), ("o_sclera_L", "eye_siroL.sL00_winkl_op", 1.0),
                   ("o_eyebrow", "mayuge.mayu00_winkl_op", 1.0)],
    "blink_right": [("o_head", "eye_face.f00_winkr_op", 1.0), ("o_eyeline_up", "eye_line_u.elu00_winkr_op", 1.0),
                    ("o_eyeline_low", "eye_line_l.ell00_winkr_op", 1.0), ("o_sclera_R", "eye_siroR.sR00_winkr_op", 1.0),
                    ("o_eyebrow", "mayuge.mayu00_winkr_op", 1.0)],
    "happy": [("o_head", "eye_face.f00_egao_cl", 1.0), ("o_head", "kuti_face.f00_egao_op", 1.0),
              ("o_eyeline_up", "eye_line_u.elu00_egao_cl", 1.0), ("o_eyeline_low", "eye_line_l.ell00_egao_cl", 1.0),
              ("o_sclera_L", "eye_siroL.sL00_egao_cl", 1.0), ("o_sclera_R", "eye_siroR.sR00_egao_cl", 1.0)],
    "angry": [("o_head", "eye_face.f00_ikari_op", 1.0), ("o_head", "kuti_face.f00_ikari_op", 1.0),
              ("o_eyeline_up", "eye_line_u.elu00_ikari_op", 1.0), ("o_eyeline_low", "eye_line_l.ell00_ikari_op", 1.0),
              ("o_sclera_L", "eye_siroL.sL00_ikari_op", 1.0), ("o_sclera_R", "eye_siroR.sR00_ikari_op", 1.0),
              ("o_eyebrow", "mayuge.mayu00_oko_op", 1.0)],
    "sad": [("o_head", "eye_face.f00_kanasi_op", 1.0), ("o_head", "kuti_face.f00_sabisi_op", 1.0),
            ("o_eyeline_up", "eye_line_u.elu00_kanasi_op", 1.0), ("o_eyeline_low", "eye_line_l.ell00_kanasi_op", 1.0),
            ("o_sclera_L", "eye_siroL.sL00_kanasi_op", 1.0), ("o_sclera_R", "eye_siroR.sR00_kanasi_op", 1.0),
            ("o_eyebrow", "mayuge.mayu00_koma_op", 1.0)],
    "relaxed": [("o_head", "eye_face.f00_bisyou_op", 1.0), ("o_head", "kuti_face.f00_bisyou_op", 1.0),
                ("o_eyeline_up", "eye_line_u.elu00_bisyou_op", 1.0), ("o_eyeline_low", "eye_line_l.ell00_bisyou_op", 1.0),
                ("o_sclera_L", "eye_siroL.sL00_bisyou_op", 1.0), ("o_sclera_R", "eye_siroR.sR00_bisyou_op", 1.0)],
    "surprised": [("o_head", "kuti_face.f00_odoro_op", 1.0), ("o_eyebrow", "mayuge.mayu00_odoro_op", 1.0)],
    "aa": [("o_head", "kuti_face.f00_a_l_op", 1.0)], "ih": [("o_head", "kuti_face.f00_i_l_op", 1.0)],
    "ou": [("o_head", "kuti_face.f00_u_l_op", 1.0)], "ee": [("o_head", "kuti_face.f00_e_l_op", 1.0)],
    "oh": [("o_head", "kuti_face.f00_o_l_op", 1.0)],
}
for expr_name, binds in EXPRESSION_BINDS.items():
    ep = getattr(preset, expr_name)
    for m_name, sk_name, w in binds:
        add_morph(ep, m_name, sk_name, w)

# 8. Spring bones (same as original)
sb = vrm_ext.spring_bone1
def add_sphere_collider(bone_name, offset, radius):
    if bone_name not in arm.data.bones:
        return None
    col = sb.add_collider(bpy.context, arm)
    col.node.bone_name = bone_name
    col.shape_type = "Sphere"
    col.shape.sphere.offset = offset
    col.shape.sphere.radius = radius
    return col

c_head = add_sphere_collider("cf_j_head", (0.0, 0.08, 0.0), 0.105)
c_chest = add_sphere_collider("cf_j_spine03", (0.0, 0.05, 0.0), 0.13)
c_hips = add_sphere_collider("cf_j_hips", (0.0, 0.0, 0.0), 0.13)
c_thigh_l = add_sphere_collider("cf_j_thigh00_L", (0.0, -0.15, 0.0), 0.085)
c_thigh_r = add_sphere_collider("cf_j_thigh00_R", (0.0, -0.15, 0.0), 0.085)
cg_body = sb.add_collider_group()
cg_body.vrm_name = "BodyColliders"
for c in (c_head, c_chest, c_hips, c_thigh_l, c_thigh_r):
    if c:
        ref = cg_body.colliders.add()
        ref.collider_uuid = c.uuid

def add_spring_chain(name, bone_names, stiffness=0.8, drag=0.4, radius=0.02, gravity=0.2, use_colliders=True):
    valid = [bn for bn in bone_names if bn in arm.data.bones]
    if len(valid) < 2:
        return
    sp = sb.add_spring()
    sp.vrm_name = name
    for bn in valid:
        j = sp.joints.add()
        j.node.bone_name = bn
        j.stiffness = stiffness
        j.drag_force = drag
        j.hit_radius = radius
        j.gravity_power = gravity
        j.gravity_dir = (0.0, -1.0, 0.0)
    if use_colliders:
        cg_ref = sp.collider_groups.add()
        cg_ref.collider_group_uuid = cg_body.uuid

for side in ("L", "R"):
    add_spring_chain(f"Hair_Fringe_{side}", [f"R3.Fringe.{side}.01", f"R3.Fringe.{side}.02"], stiffness=1.2, drag=0.5, radius=0.015, gravity=0.1)
    add_spring_chain(f"Hair_Temple_{side}", [f"R3.Temple.{side}.01", f"R3.Temple.{side}.02"], stiffness=1.1, drag=0.5, radius=0.02, gravity=0.15)
    add_spring_chain(f"Hair_Chest_{side}", [f"R3.Chest.{side}.0{i}" for i in range(1, 6)], stiffness=0.9, drag=0.45, radius=0.02, gravity=0.2)
    add_spring_chain(f"Hair_Inner_{side}", [f"R3.Inner.{side}.0{i}" for i in range(1, 7)], stiffness=0.85, drag=0.45, radius=0.025, gravity=0.2)
    add_spring_chain(f"Hair_Wave_{side}", [f"R3.Wave.{side}.0{i}" for i in range(1, 8)], stiffness=0.8, drag=0.45, radius=0.025, gravity=0.25)
    add_spring_chain(f"Hair_Outer_{side}", [f"R3.Outer.{side}.0{i}" for i in range(1, 8)], stiffness=0.8, drag=0.45, radius=0.025, gravity=0.25)
    add_spring_chain(f"Hair_Pony_{side}", [f"R3.Pony.{side}.0{i}" for i in range(1, 7)], stiffness=0.75, drag=0.4, radius=0.025, gravity=0.3)
for side in ("L", "R"):
    add_spring_chain(f"Ear_{side}", [f"Acc_Ear{side}_01", f"Acc_Ear{side}_02", f"Acc_Ear{side}_03"], stiffness=1.4, drag=0.5, radius=0.02, gravity=0.05, use_colliders=False)
    add_spring_chain(f"Ribbon_{side}", [f"Acc_Ribbon{side}_0{i}" for i in range(1, 5)], stiffness=0.7, drag=0.45, radius=0.02, gravity=0.3)
add_spring_chain("Tail", [f"Tail_0{i}" for i in range(1, 7)], stiffness=0.7, drag=0.4, radius=0.03, gravity=0.15)
for sec in ("F", "FL", "L", "BL", "B", "BR", "R", "FR"):
    add_spring_chain(f"Skirt_{sec}", [f"Skirt_{sec}_01", f"Skirt_{sec}_02", f"Skirt_{sec}_03"], stiffness=1.3, drag=0.55, radius=0.035, gravity=0.2)

# 9. Export
bpy.ops.object.select_all(action="DESELECT")
for o in keep_objs:
    o.select_set(True)
bpy.context.view_layer.objects.active = arm
res = bpy.ops.export_scene.vrm(filepath=OUT, export_invisibles=False, export_only_selections=True, armature_object_name=arm.name)
print("EXPORT_VRM_RESULT:", res, "SIZE_BYTES:", os.path.getsize(OUT))


