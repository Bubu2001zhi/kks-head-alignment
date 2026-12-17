# -*- coding: utf-8 -*-
"""
Export KKS Run_01 (f_hasiru_00_00_01) and Run_02 (f_hasiru_00_01_01) from kks_rig_and_motions.json
as clean canonical Unity Humanoid T-Pose + animated FBX files so Unity's ModelImporterAnimationType.Human
compiles ALL 130 curves (RootT/Q + 28 Foot/Hand IK Goal curves + 95 muscles + leftFootStartX/rightFootStartX)!
"""
import json
import math
import os
import bpy
import numpy as np
from mathutils import Vector, Matrix, Quaternion

MOTION_JSON = os.path.expandvars(r"${KKS_MOTIONS_JSON}")
OUT_FBX_DIR = os.path.expandvars(r"${MATE_UNITY_RUNFBX_DIR}")
os.makedirs(OUT_FBX_DIR, exist_ok=True)

# Exact position mapping Unity LH (ux, uy, uz) -> Blender RH (-ux, -uz, uy)
P_U2B = np.array([
    [-1.0,  0.0,  0.0],
    [ 0.0,  0.0, -1.0],
    [ 0.0,  1.0,  0.0],
], dtype=np.float64)


def u_pos_to_bl(p):
    return Vector((-float(p[0]), -float(p[2]), float(p[1])))


def quat_u_to_mat3(q):
    """Unity quaternion [x, y, z, w] -> 3x3 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x*x + y*y + z*z + w*w)
    if n < 1e-8:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def delta_u_to_bl_mat3(q_frame_u, q_rest_u):
    """Proper SO(3) rotation delta in Blender corresponding to Unity world rotation delta q_frame * q_rest^-1."""
    r_f = quat_u_to_mat3(q_frame_u)
    r_r = quat_u_to_mat3(q_rest_u)
    r_du = r_f @ r_r.T
    r_db = P_U2B @ r_du @ P_U2B.T
    return Matrix(r_db.tolist())


def clear_scene():
    for col in (bpy.data.objects, bpy.data.meshes, bpy.data.armatures, bpy.data.actions):
        for x in list(col):
            col.remove(x, do_unlink=True)


def make_arm_frame(y_dir, hint_z):
    """Build right-handed Blender bone 3x3 matrix whose local +Y = y_dir and +Z is closest to hint_z."""
    y = y_dir.normalized()
    z = hint_z - y * hint_z.dot(y)
    if z.length < 1e-5:
        z = Vector((0.0, 0.0, 1.0)) - y * y.z
        if z.length < 1e-5:
            z = Vector((0.0, 1.0, 0.0))
    z.normalize()
    x = y.cross(z).normalized()
    z = x.cross(y).normalized()
    return Matrix((
        (x.x, y.x, z.x),
        (x.y, y.y, z.y),
        (x.z, y.z, z.z),
    ))


def build_and_export(data, motion_name, out_name):
    clear_scene()
    scene = bpy.context.scene

    bones_list = data["bones"]
    b_idx = {b["name"]: i for i, b in enumerate(bones_list)}
    b_rest = {b["name"]: b for b in bones_list}
    mot = next(m for m in data["motions"] if m["name"] == motion_name)
    frames = mot["frames"]
    n_src = len(frames)  # 48 frames
    src_len = float(mot["length"])  # ~0.7333s

    # Use 30fps and repeat 20 cycles seamlessly (~14.67s, 440 frames)
    fps = 30
    cycle_frames = max(12, int(round(src_len * fps)))  # 22 frames/cycle
    repeat_cnt = max(1, int(round(15.0 / src_len)))    # 20 cycles -> 14.67s
    total_frames = cycle_frames * repeat_cnt

    # KKS motion data already has floor at Y = 0.0 (cf_j_foot_L rest = 0.034m, planted sole ~= 0.0m)
    foot_rest_z = 0.0
    # Rest positions in Blender (ground-adjusted)
    def rp(kks_name):
        p = u_pos_to_bl(b_rest[kks_name]["pos"])
        return Vector((p.x, p.y, p.z - foot_rest_z))

    # Canonical T-Pose skeleton definition (standard Unity Humanoid names!)
    # Torso & Legs directly from KKS standing pose; Arms in pure horizontal T-pose (+X left, -X right)!
    sh_L = rp("cf_j_arm00_L")
    sh_R = rp("cf_j_arm00_R")
    upper_arm_len = (rp("cf_j_forearm01_L") - sh_L).length
    lower_arm_len = (rp("cf_j_hand_L") - rp("cf_j_forearm01_L")).length
    hand_len = 0.065

    pos_t = {
        "Hips":          rp("cf_j_hips"),
        "Spine":         rp("cf_j_spine01"),
        "Chest":         rp("cf_j_spine02"),
        "UpperChest":    rp("cf_j_spine03"),
        "Neck":          rp("cf_j_neck"),
        "Head":          rp("cf_j_head"),
        "LeftUpperLeg":  rp("cf_j_thigh00_L"),
        "LeftLowerLeg":  rp("cf_j_leg01_L"),
        "LeftFoot":      rp("cf_j_leg03_L"),
        "LeftToes":      rp("cf_j_toes_L"),
        "RightUpperLeg": rp("cf_j_thigh00_R"),
        "RightLowerLeg": rp("cf_j_leg01_R"),
        "RightFoot":     rp("cf_j_leg03_R"),
        "RightToes":     rp("cf_j_toes_R"),
        "LeftShoulder":  rp("cf_j_shoulder_L"),
        "LeftUpperArm":  sh_L,
        "LeftLowerArm":  sh_L + Vector((upper_arm_len, 0.0, 0.0)),
        "LeftHand":      sh_L + Vector((upper_arm_len + lower_arm_len, 0.0, 0.0)),
        "RightShoulder": rp("cf_j_shoulder_R"),
        "RightUpperArm": sh_R,
        "RightLowerArm": sh_R + Vector((-upper_arm_len, 0.0, 0.0)),
        "RightHand":     sh_R + Vector((-(upper_arm_len + lower_arm_len), 0.0, 0.0)),
    }

    # Add clean T-pose 5 fingers per hand (so Unity compiles clean relaxed finger curves, ZERO claws!)
    finger_specs = [
        ("Thumb",  0.015, -0.025, -0.012, 0.024, 0.020, 0.016),
        ("Index",  0.058, -0.022,  0.000, 0.026, 0.020, 0.015),
        ("Middle", 0.062, -0.004,  0.002, 0.028, 0.022, 0.016),
        ("Ring",   0.058,  0.014,  0.000, 0.026, 0.020, 0.015),
        ("Little", 0.052,  0.030, -0.002, 0.022, 0.016, 0.013),
    ]
    parents = {
        "Hips": None, "Spine": "Hips", "Chest": "Spine", "UpperChest": "Chest",
        "Neck": "UpperChest", "Head": "Neck",
        "LeftUpperLeg": "Hips", "LeftLowerLeg": "LeftUpperLeg", "LeftFoot": "LeftLowerLeg", "LeftToes": "LeftFoot",
        "RightUpperLeg": "Hips", "RightLowerLeg": "RightUpperLeg", "RightFoot": "RightLowerLeg", "RightToes": "RightFoot",
        "LeftShoulder": "UpperChest", "LeftUpperArm": "LeftShoulder", "LeftLowerArm": "LeftUpperArm", "LeftHand": "LeftLowerArm",
        "RightShoulder": "UpperChest", "RightUpperArm": "RightShoulder", "RightLowerArm": "RightUpperArm", "RightHand": "RightLowerArm",
    }
    tails = {
        "Hips": pos_t["Spine"], "Spine": pos_t["Chest"], "Chest": pos_t["UpperChest"],
        "UpperChest": pos_t["Neck"], "Neck": pos_t["Head"], "Head": pos_t["Head"] + Vector((0, 0, 0.14)),
        "LeftUpperLeg": pos_t["LeftLowerLeg"], "LeftLowerLeg": pos_t["LeftFoot"],
        "LeftFoot": pos_t["LeftToes"], "LeftToes": pos_t["LeftToes"] + Vector((0, -0.05, 0)),
        "RightUpperLeg": pos_t["RightLowerLeg"], "RightLowerLeg": pos_t["RightFoot"],
        "RightFoot": pos_t["RightToes"], "RightToes": pos_t["RightToes"] + Vector((0, -0.05, 0)),
        "LeftShoulder": pos_t["LeftUpperArm"], "LeftUpperArm": pos_t["LeftLowerArm"],
        "LeftLowerArm": pos_t["LeftHand"], "LeftHand": pos_t["LeftHand"] + Vector((hand_len, 0, 0)),
        "RightShoulder": pos_t["RightUpperArm"], "RightUpperArm": pos_t["RightLowerArm"],
        "RightLowerArm": pos_t["RightHand"], "RightHand": pos_t["RightHand"] + Vector((-hand_len, 0, 0)),
    }

    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        hpos = pos_t[f"{side}Hand"]
        for fname, dx, dy, dz, l1, l2, l3 in finger_specs:
            p0 = hpos + Vector((sgn * dx, dy, dz))
            dvec = Vector((sgn * 0.85, -0.52, 0.0)).normalized() if fname == "Thumb" else Vector((sgn, 0.0, 0.0))
            p1 = p0 + dvec * l1
            p2 = p1 + dvec * l2
            p3 = p2 + dvec * l3
            n1, n2, n3 = f"{side}{fname}1", f"{side}{fname}2", f"{side}{fname}3"
            pos_t[n1], pos_t[n2], pos_t[n3] = p0, p1, p2
            tails[n1], tails[n2], tails[n3] = p1, p2, p3
            parents[n1] = f"{side}Hand"
            parents[n2] = n1
            parents[n3] = n2

    # Build Armature
    arm_data = bpy.data.armatures.new("KKS_Humanoid_Rig")
    arm_obj = bpy.data.objects.new("Armature", arm_data)
    scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm_data.edit_bones

    ordered_names = list(parents.keys())
    for bn in ordered_names:
        b = eb.new(bn)
        b.head = pos_t[bn]
        b.tail = tails[bn]
        # Canonical clean rolls!
        if bn in ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head"):
            b.align_roll(Vector((0, -1, 0)))
        elif "UpperLeg" in bn or "LowerLeg" in bn:
            b.align_roll(Vector((0, 1, 0)))
        elif "Foot" in bn:
            b.align_roll(Vector((0, 0, -1)))
        else:
            b.align_roll(Vector((0, 0, 1)))

    for bn in ordered_names:
        pn = parents[bn]
        if pn:
            eb[bn].parent = eb[pn]
            eb[bn].use_connect = False

    bpy.ops.object.mode_set(mode='OBJECT')

    # Save exact Blender rest bone 3x3 world matrices
    rest_mat3 = {b.name: b.matrix_local.to_3x3().copy() for b in arm_data.bones}

    # Add a tiny dummy skinned mesh so Unity FBX importer always recognizes full skeleton cleanly
    mesh = bpy.data.meshes.new("DummyMesh")
    mesh.from_pydata([(-0.01, -0.01, 0.9), (0.01, -0.01, 0.9), (0.0, 0.01, 0.92)], [], [(0, 1, 2)])
    mesh_obj = bpy.data.objects.new("DummyMesh", mesh)
    scene.collection.objects.link(mesh_obj)
    mesh_obj.parent = arm_obj
    mod = mesh_obj.modifiers.new("Armature", 'ARMATURE')
    mod.object = arm_obj
    vg = mesh_obj.vertex_groups.new(name="Hips")
    vg.add([0, 1, 2], 1.0, 'REPLACE')

    # Direct KKS SO(3) rotation delta mapping for ALL body bones:
    # Use cf_d_hand_L/R for LeftHand/RightHand! It preserves exact 0-deg forearm alignment + authentic pronation/supination roll
    # while eliminating KKS cf_j_hand's 50-83 deg backward wrist hyperextension!
    DELTA_MAP = {
        "Hips":          "cf_j_hips",
        "Spine":         "cf_j_spine01",
        "Chest":         "cf_j_spine02",
        "UpperChest":    "cf_j_spine03",
        "Neck":          "cf_j_neck",
        "Head":          "cf_j_head",
        "LeftUpperLeg":  "cf_j_thigh00_L",
        "LeftLowerLeg":  "cf_j_leg01_L",
        "LeftFoot":      "cf_j_leg03_L",
        "LeftToes":      "cf_j_toes_L",
        "RightUpperLeg": "cf_j_thigh00_R",
        "RightLowerLeg": "cf_j_leg01_R",
        "RightFoot":     "cf_j_leg03_R",
        "RightToes":     "cf_j_toes_R",
        "LeftShoulder":  "cf_j_shoulder_L",
        "LeftUpperArm":  "cf_j_arm00_L",
        "LeftLowerArm":  "cf_j_forearm01_L",
        "LeftHand":      "cf_d_hand_L",
        "RightShoulder": "cf_j_shoulder_R",
        "RightUpperArm": "cf_j_arm00_R",
        "RightLowerArm": "cf_j_forearm01_R",
        "RightHand":     "cf_d_hand_R",
    }

    def frame_bone_pos_q(fr, kks_name):
        idx = b_idx[kks_name] * 10
        p = u_pos_to_bl(fr[idx:idx+3])
        q = fr[idx+3:idx+7]
        return Vector((p.x, p.y, p.z - foot_rest_z)), q

    # Pre-compute 1 clean cycle of pose bone local quaternions + hips world pos
    scene.render.fps = fps
    scene.frame_start = 0
    scene.frame_end = total_frames
    bpy.ops.object.mode_set(mode='POSE')
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = 'QUATERNION'

    # Natural anime running hand poses:
    # EXACT matrix algebra in Blender bone-local coords (+Y = along finger, +Z = back of hand UP, -Z = palm DOWN):
    #   R_x(-theta) * (0, 1, 0) = (0, cos(theta), -sin(theta)) -> curls BOTH Left & Right fingers DOWN INTO PALM (-Z)!
    #   (Previously +theta bent fingers BACKWARD over the knuckles toward +Z!)
    #   R_z(+sgn * phi) swings Thumb INWARD toward the Index finger!
    is_fist_run = ("02" in motion_name)

    def set_relaxed_hand_fingers():
        if is_fist_run:
            # Cute soft closed running fist (keeps all Unity finger muscles cleanly inside [-0.95, 0.0]!)
            specs = [
                ("Index",  0.76, 1.15, 0.80),
                ("Middle", 0.80, 1.22, 0.85),
                ("Ring",   0.84, 1.26, 0.88),
                ("Little", 0.88, 1.28, 0.90),
            ]
            th_z, th_x1, th_x2, th_x3 = 0.44, 0.42, 0.48, 0.35
        else:
            # Graceful softly curved light-running hand (muscles around -0.45 .. -0.65)
            specs = [
                ("Index",  0.42, 0.56, 0.38),
                ("Middle", 0.48, 0.64, 0.44),
                ("Ring",   0.54, 0.72, 0.48),
                ("Little", 0.60, 0.78, 0.52),
            ]
            th_z, th_x1, th_x2, th_x3 = 0.32, 0.28, 0.28, 0.20

        for side, sgn in (("Left", 1.0), ("Right", -1.0)):
            # Gentle -6 deg natural inward palmar wrist ease (NEVER +angle backward!)
            pb_h = arm_obj.pose.bones.get(f"{side}Hand")
            if pb_h:
                pb_h.rotation_quaternion = pb_h.rotation_quaternion @ Quaternion((1, 0, 0), -0.10)

            pb_t1 = arm_obj.pose.bones.get(f"{side}Thumb1")
            pb_t2 = arm_obj.pose.bones.get(f"{side}Thumb2")
            pb_t3 = arm_obj.pose.bones.get(f"{side}Thumb3")
            if pb_t1:
                pb_t1.rotation_quaternion = Quaternion((0, 0, 1), sgn * th_z) @ Quaternion((1, 0, 0), -th_x1)
            if pb_t2:
                pb_t2.rotation_quaternion = Quaternion((1, 0, 0), -th_x2)
            if pb_t3:
                pb_t3.rotation_quaternion = Quaternion((1, 0, 0), -th_x3)

            for fname, c1, c2, c3 in specs:
                for idx, ang in ((1, c1), (2, c2), (3, c3)):
                    pb = arm_obj.pose.bones.get(f"{side}{fname}{idx}")
                    if pb:
                        pb.rotation_quaternion = Quaternion((1, 0, 0), -ang)

    cycle_poses = []  # list of (hips_loc, {bn: local_quat})
    for ci in range(cycle_frames):
        # Map ci / cycle_frames -> source frame index (0..n_src-1)
        src_fi = int(round((ci / float(cycle_frames)) * n_src)) % n_src
        fr = frames[src_fi]

        # Compute target world 3x3 rotation for every main bone directly from exact KKS SO(3) deltas!
        world_r = {}
        for bn, kks_n in DELTA_MAP.items():
            _, q_f = frame_bone_pos_q(fr, kks_n)
            q_r = b_rest[kks_n]["rot"]
            d_bl = delta_u_to_bl_mat3(q_f, q_r)
            world_r[bn] = d_bl @ rest_mat3[bn]

        # Apply world transforms top-down to pose bones to extract clean local quaternions!
        hips_p, _ = frame_bone_pos_q(fr, "cf_j_hips")
        for bn in ordered_names:
            pb = arm_obj.pose.bones[bn]
            if bn in world_r:
                if bn == "Hips":
                    pb.matrix = Matrix.Translation(hips_p) @ world_r[bn].to_4x4()
                else:
                    # Keep head glued to parent-transformed head, set exact world 3x3 orientation!
                    bpy.context.view_layer.update()
                    cur_head = pb.matrix.translation.copy()
                    pb.matrix = Matrix.Translation(cur_head) @ world_r[bn].to_4x4()
        bpy.context.view_layer.update()
        set_relaxed_hand_fingers()
        bpy.context.view_layer.update()

        hips_loc = arm_obj.pose.bones["Hips"].location.copy()
        quats = {bn: arm_obj.pose.bones[bn].rotation_quaternion.copy() for bn in ordered_names}
        cycle_poses.append((hips_loc, quats))

    # Write 20 seamless cycles (frame 0..total_frames) with continuous quaternion sign!
    prev_q = {}
    for step in range(total_frames + 1):
        ci = 0 if step == total_frames else (step % cycle_frames)
        hips_loc, quats = cycle_poses[ci]
        scene.frame_set(step)
        pb_hips = arm_obj.pose.bones["Hips"]
        pb_hips.location = hips_loc
        pb_hips.keyframe_insert(data_path="location", frame=step)
        for bn in ordered_names:
            q = quats[bn].copy()
            if bn in prev_q and prev_q[bn].dot(q) < 0.0:
                q.negate()
            prev_q[bn] = q.copy()
            pb = arm_obj.pose.bones[bn]
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=step)

    bpy.ops.object.mode_set(mode='OBJECT')

    # Rename action cleanly so Unity imports clip with exact out_name!
    if arm_obj.animation_data and arm_obj.animation_data.action:
        arm_obj.animation_data.action.name = out_name

    # Export FBX with baked animation & clean Unity Humanoid orientation!
    fbx_path = os.path.join(OUT_FBX_DIR, f"{out_name}.fbx")
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.export_scene.fbx(
        filepath=fbx_path,
        use_selection=True,
        object_types={'ARMATURE', 'MESH'},
        apply_scale_options='FBX_SCALE_ALL',
        axis_forward='-Z',
        axis_up='Y',
        add_leaf_bones=False,
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_force_startend_keying=True,
        bake_anim_step=1.0,
        bake_anim_simplify_factor=0.0,
    )
    print(f"Exported {out_name} -> {fbx_path} ({os.path.getsize(fbx_path)/1024:.1f} KB, frames=0..{total_frames}, len={total_frames/fps:.2f}s)")


def main():
    print("Loading KKS motion data...")
    data = json.load(open(MOTION_JSON, "r", encoding="utf-8"))
    build_and_export(data, "Run_01_Card", "KKS_Run01_Benpao1")
    build_and_export(data, "Run_02_Card", "KKS_Run02_Benpao2")
    print("=== KKS RUN FBX EXPORT COMPLETE ===")


if __name__ == "__main__":
    main()
