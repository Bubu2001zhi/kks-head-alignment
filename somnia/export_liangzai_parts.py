# -*- coding: utf-8 -*-
"""Export Liangzai R5.1 -> Somnia Studio KK-type mod payloads (fixed bone/space handling).

Coordinate convention (matched to Somnia's KK rig & Nagato port):
  Part local space = UNIT-SCALE KK rig local space (same as kk_rig_matrices restWorld), i.e.:
    unity_x = -(arm_local.x), unity_y = arm_local.y, unity_z = arm_local.z
  (arm_local = armature.matrix_world.inverted() @ world)
  Vertex/normal/UV/bone/bindpose all in that space.
  Note: rig pose bones in Somnia are scaled (style fit); Somnia's Bind() remaps prefab bones
  named cf_j_* to the live rig bones, and keeps private bones under cf_j_* anchors.
  For a rest-pose comparison we bake no pose (pose_position = 'REST').
"""
import os, json, struct
import bpy
import numpy as np

SRC = os.path.expandvars(r"${KKS_MODEL_DIR}\靓仔女仆_R5.1.blend")
OUT = os.path.expandvars(r"${LIANGZAI_SOMNIA_DIR}")
EXP = os.path.join(OUT, "export")
MESH_DIR = os.path.join(EXP, "meshes")
TEX_DIR = os.path.join(EXP, "textures")
os.makedirs(MESH_DIR, exist_ok=True)
os.makedirs(TEX_DIR, exist_ok=True)

RIG = json.load(open(os.path.expandvars(r"${SOMNIA_RIG_JSON}"), encoding="utf-8"))
REST = {k: np.array(v["restWorld"], dtype=np.float64).reshape(4, 4) for k, v in RIG["bones"].items()}

bpy.ops.wm.open_mainfile(filepath=SRC)
arm = bpy.data.objects["Armature"]
arm.data.pose_position = 'REST'

PARTS = {
    "liangzai_top": {"category": 105, "group": "tops",
        "meshes": ["Cloth_Coat", "Cloth_Maid_Apron", "Cloth_Maid_BackBow", "Cloth_Maid_Bodice",
                   "Cloth_Maid_Skirt", "R5 围裙 · 双线绗缝与束带", "R5 拉链 · 翻领与口袋",
                   "R5 斜裁长飘带.L", "R5 斜裁长飘带.R", "R5 袖口 · 双针罗纹", "R5 袖花 · 白瓷与金蕊",
                   "R5.1 拉片 · 哑光银"]},
    "liangzai_hair_front": {"category": 102, "group": "hairFront",
        "meshes": ["R3_Crown", "R3_Fringe.L", "R3_Fringe.R", "R3_Temple.L", "R3_Temple.R"]},
    "liangzai_hair_back": {"category": 101, "group": "hairBack",
        "meshes": ["R3_Chest.L", "R3_Chest.R", "R3_Inner.L", "R3_Inner.R", "R3_Outer.L", "R3_Outer.R",
                   "R3_Wave.L", "R3_Wave.R", "R3_Pony.L", "R3_Pony.R"]},
    "liangzai_socks": {"category": 111, "group": "socks", "meshes": ["Cloth_StirrupSocks"]},
    "liangzai_ears": {"category": 121, "group": "hairAccessories", "meshes": ["Acc_Ear_L", "Acc_Ear_R"]},
    "liangzai_headdress": {"category": 121, "group": "hairAccessories",
        "meshes": ["Acc_MaidHeaddress", "Acc_Porcelain · 白花发夹.R"]},
    "liangzai_ribbons": {"category": 121, "group": "hairAccessories", "meshes": ["Acc_Ribbon_L", "Acc_Ribbon_R"]},
    "liangzai_tail": {"category": 122, "group": "headAccessories", "meshes": ["Tail_Main", "Acc_KKS_Bell"]},
}

_tex_cache = {}
ALPHA_MATS = ("R4 · Brow", "R4 · Lower", "R4 · Lash", "R4 · Iris")
M = arm.matrix_world.inverted()

def save_img_as_png(img, name):
    path = os.path.join(TEX_DIR, name + ".png")
    if os.path.exists(path):
        return name + ".png"
    w, h = img.size[0], img.size[1]
    if w > 2048 or h > 2048:
        sc = 2048.0 / max(w, h)
        img.scale(max(1, int(w * sc)), max(1, int(h * sc)))
    img.filepath_raw = path
    img.file_format = 'PNG'
    img.save()
    return name + ".png"

def const_color_png(rgba, name):
    path = os.path.join(TEX_DIR, name + ".png")
    if os.path.exists(path):
        return name + ".png"
    img = bpy.data.images.new(name, 8, 8, alpha=True)
    img.generated_color = (rgba[0], rgba[1], rgba[2], rgba[3])
    img.filepath_raw = path
    img.file_format = 'PNG'
    img.save()
    return name + ".png"

def find_base(m):
    nt = m.node_tree if m else None
    if not nt:
        return None
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image and n.label == "_BaseMap":
            return ("i", n.image)
    p = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if p:
        bc = p.inputs["Base Color"]
        if bc.is_linked:
            fn = bc.links[0].from_node
            if fn.type == "TEX_IMAGE" and fn.image:
                return ("i", fn.image)
            if fn.type == "RGB":
                return ("c", tuple(fn.outputs[0].default_value))
        else:
            return ("c", tuple(bc.default_value))
    return None

def safe_name(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s)[:40]

def material_texture(m):
    if m is None:
        return ""
    if m.name in _tex_cache:
        return _tex_cache[m.name]
    res = find_base(m)
    tag = str(abs(hash(m.name)) % 100000)
    if res is None:
        fname = const_color_png((1, 1, 1, 1), ("lz_%s_%s_c" % (tag, safe_name(m.name)))[:60])
    elif res[0] == "i":
        fname = save_img_as_png(res[1], ("lz_%s_%s" % (tag, safe_name(m.name)))[:60])
    else:
        fname = const_color_png(res[1], ("lz_%s_%s_c" % (tag, safe_name(m.name)))[:60])
    _tex_cache[m.name] = fname
    return fname

# ---------- bone registry per part ----------
def build_part(pid, spec):
    raw_v = []; raw_n = []; raw_bw = []; raw_uv = []; raw_src = []
    sub_defs = []          # (matname, objname)
    tmp_uv = []            # per corner uv
    tri_store = []         # (a,b,c, sub_idx)

    objs = [bpy.data.objects[n] for n in spec["meshes"] if n in bpy.data.objects]
    for ob in objs:
        me = ob.data
        me.calc_loop_triangles()
        mw_inv = M @ ob.matrix_world
        rot3 = mw_inv.to_3x3()
        nrm_mat = rot3
        vg_names = [g.name for g in ob.vertex_groups]
        base_v = len(raw_v)
        for v in me.vertices:
            loc = mw_inv @ v.co
            raw_v.append((-loc.x, loc.y, loc.z))
        for v in me.vertices:
            n = nrm_mat @ v.normal
            ln = n.length
            if ln > 1e-9:
                n /= ln
            raw_n.append((n.x, n.y, n.z))
        for v in me.vertices:
            gs = {}
            for g in v.groups:
                if g.weight > 1e-4 and g.group < len(vg_names):
                    gs[vg_names[g.group]] = gs.get(vg_names[g.group], 0.0) + g.weight
            raw_bw.append(sorted(gs.items(), key=lambda x: -x[1])[:4])
        uv_layer = me.uv_layers.active or (me.uv_layers[0] if len(me.uv_layers) else None)
        uv_data = uv_layer.data if uv_layer else None
        for lt in me.loop_triangles:
            mi = lt.material_index
            mat = me.materials[mi] if mi < len(me.materials) else None
            mname = mat.name if mat else "none"
            sub_idx = None
            for si, sd in enumerate(sub_defs):
                if sd[0] == mname and sd[1] == ob.name:
                    sub_idx = si
                    break
            if sub_idx is None:
                sub_defs.append((mname, ob.name))
                sub_idx = len(sub_defs) - 1
            tri = []
            for k in range(3):
                vi = lt.vertices[k]
                li = lt.loops[k]
                uvc = (uv_data[li].uv[0], uv_data[li].uv[1]) if uv_data else (0.0, 0.0)
                local_idx = len(raw_uv)
                raw_uv.append(uvc)
                raw_src.append((base_v + int(vi), local_idx))
                tri.append(local_idx)
            tri_store.append((tri[0], tri[1], tri[2], sub_idx))

    # ---------- fold private bone weights into nearest KK ancestor ----------
    def kk_ancestor(bn):
        bl = arm.data.bones.get(bn)
        p = bl.parent if bl else None
        while p is not None:
            if p.name in REST:
                return p.name
            p = p.parent
        return None

    folded = {}
    new_bw = []
    for bw in raw_bw:
        merged = {}
        for n, w in bw:
            if n in REST:
                merged[n] = merged.get(n, 0.0) + w
            else:
                anc = kk_ancestor(n)
                if anc is not None:
                    merged[anc] = merged.get(anc, 0.0) + w
        new_bw.append(sorted(merged.items(), key=lambda x: -x[1])[:4])
    raw_bw = new_bw

    # ---------- bones: collect KK bones used by weights ----------
    used_names = {}
    for bw in raw_bw:
        for n, w in bw:
            used_names[n] = used_names.get(n, 0.0) + w
    kk_used = [n for n in used_names if n in REST]

    bones = []
    bindex = {}
    def add_kk(n):
        if n in bindex:
            return bindex[n]
        rw = REST[n]
        b = {"name": n, "isKK": True, "parent": "", "pos": [float(x) for x in rw[:3, 3]],
             "bindpose": [float(x) for x in np.linalg.inv(rw).reshape(16)], "isDynamicRoot": False}
        bindex[n] = len(bones); bones.append(b); return bindex[n]
    for n in sorted(set(kk_used)):
        add_kk(n)

    # ---------- private bones ----------
    # Add private bones that carry weights or that must serve as parents for chain continuity.
    priv_bones = {}
    for n in used_names:
        if n in REST:
            continue
        bl = arm.data.bones.get(n)
        if bl is None:
            continue
        priv_bones[n] = bl

    def ensure_priv(n):
        if n in bindex:
            return bindex[n]
        bl = arm.data.bones.get(n)
        if bl is None:
            return 0
        # find nearest parent KK bone in REST or private ancestor chain
        p = bl.parent
        parent_name = ""
        while p is not None:
            if p.name in REST:
                add_kk(p.name); parent_name = p.name; break
            if p.name in used_names or any(k.startswith(p.name) for k in used_names):
                # ensure intermediate parent chain exists (to keep private topology)
                parent_name = p.name
                break
            p = p.parent
        # need to register ancestors before child: recurse for parent_name if not in bindex
        pi = None
        if parent_name and parent_name not in bindex and parent_name in arm.data.bones:
            ensure_priv(parent_name)
        # local transform = rest local matrix in unit KK space (identity rotation assumed at bone level)
        # bone local space: head at head_local (unit); orientation identity (bindpose translation only)
        head = bl.head_local
        pos = [-head.x, head.y, head.z]
        # isDynamicRoot: mark first bone of chain as dyn root (children-weighted)
        has_child_weight = any(k != n and k.startswith(n.split(".")[0]) for k in [])
        Mb = np.eye(4); Mb[:3, 3] = pos
        b = {"name": n, "isKK": False, "parent": parent_name,
             "pos": [float(x) for x in pos],
             "bindpose": [float(x) for x in np.linalg.inv(Mb).reshape(16)],
             "isDynamicRoot": False}
        bindex[n] = len(bones); bones.append(b)
        return bindex[n]

    # order: register all used private bones with ancestor-first recursion
    for n in sorted(used_names.keys()):
        if n in REST:
            continue
        ensure_priv(n)

    # drop private bones that ended unweighted but were preregistered? keep (parent only)

    # ---------- vertex dedup ----------
    vmap = {}
    f_v = []; f_n = []; f_uv = []; f_bw = []
    v_bone_orig = []
    for (vi, li) in raw_src:
        key = (vi, round(raw_uv[li][0], 5), round(raw_uv[li][1], 5))
        if key not in vmap:
            vmap[key] = len(f_v)
            f_v.append(raw_v[vi]); f_n.append(raw_n[vi]); f_uv.append(raw_uv[li]); f_bw.append(raw_bw[vi])
            v_bone_orig.append(vi)
    tris_idx = []
    sub_off = [0] * len(sub_defs); sub_cnt = [0] * len(sub_defs)
    # assign submesh order by first occurrence among triangles
    for a, b, c, s in tri_store:
        ia, ib, ic = vmap[(raw_src[a][0], round(raw_uv[a][0], 5), round(raw_uv[a][1], 5))], \
                     vmap[(raw_src[b][0], round(raw_uv[b][0], 5), round(raw_uv[b][1], 5))], \
                     vmap[(raw_src[c][0], round(raw_uv[c][0], 5), round(raw_uv[c][1], 5))]
        if sub_cnt[s] == 0:
            sub_off[s] = len(tris_idx)
        sub_cnt[s] += 1
        tris_idx.append((ia, ib, ic, s))

    # group triangles by submesh (indices contiguous, offsets = cumulative counts)
    idx_all = []
    sub_out = []
    off = 0
    for s in range(len(sub_defs)):
        for ia, ib, ic, ss in tris_idx:
            if ss == s:
                idx_all.extend([ia, ib, ic])
        sub_out.append((sub_defs[s], off * 3, sub_cnt[s] * 3))
        off += sub_cnt[s]

    # ---------- write bin ----------
    vc = len(f_v); ic = len(idx_all)
    buf = bytearray()
    buf += struct.pack("<ii", vc, ic)
    for v in f_v: buf += struct.pack("<3f", *v)
    for v in f_n: buf += struct.pack("<3f", *v)
    for v in f_uv: buf += struct.pack("<2f", *v)
    all_bi = []
    all_ww = []
    for bw in f_bw:
        bi = [0, 0, 0, 0]; ww = [0.0, 0.0, 0.0, 0.0]
        tot = sum(w for _, w in bw) or 1.0
        for k, (n, w) in enumerate(bw[:4]):
            bi[k] = bindex.get(n, 0)
            ww[k] = w / tot
        all_bi.extend(bi)
        all_ww.extend(ww)
    for v in all_bi:
        buf += struct.pack("<i", v)
    for v in all_ww:
        buf += struct.pack("<f", v)
    for i in idx_all:
        buf += struct.pack("<i", i)
    binname = pid + ".bin"
    open(os.path.join(MESH_DIR, binname), "wb").write(buf)

    subs = []
    for (mname, _obj), ofs, cnt in sub_out:
        m = bpy.data.materials.get(mname)
        subs.append({"name": mname[:60], "texture": material_texture(m),
                     "transparent": any(a in mname for a in ALPHA_MATS),
                     "indexOffset": ofs, "indexCount": cnt})

    return {"id": pid, "bin": binname, "mode": "garment", "anchor": "",
            "vertexCount": vc, "triangleCount": ic // 3, "bones": bones, "submeshes": subs}

manifest = {"parts": {}, "textures": []}
for pid, spec in PARTS.items():
    try:
        p = build_part(pid, spec)
        manifest["parts"][pid] = p
        print("PART", pid, "verts", p["vertexCount"], "tris", p["triangleCount"], "bones", len(p["bones"]), "kk", sum(1 for b in p["bones"] if b["isKK"]), "subs", len(p["submeshes"]))
    except Exception as e:
        import traceback; traceback.print_exc()
        print("PART_FAIL", pid, e)

json.dump(manifest, open(os.path.join(EXP, "parts_manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("MANIFEST_OK parts", len(manifest["parts"]), "textures", len(os.listdir(TEX_DIR)))

