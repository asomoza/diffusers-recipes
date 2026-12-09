# Run with Blender 5.2 from the repository root: blender --background --python models/kimodo/scripts/rig_character.py
# (or open it in Blender's Text Editor and run it there).
import json
import os
import re
import urllib.request

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector


soma_url = "https://huggingface.co/nvidia/SOMA-X/resolve/main/SOMA_template_rig.usda"
kimodo_config_url = "https://huggingface.co/OzzyGT/Kimodo_SOMA_RP_v1_2/resolve/main/motion_codec/config.json"
coarse_mesh_path = "./outputs/kimodo/coarse.glb"  # an untextured character mesh in a T-pose, facing the front
output_dir = "./outputs/kimodo"
target_triangles = 5000

# Turns the coarse mesh into a low-poly character skinned to the SOMA77 skeleton with the skin weights of NVIDIA's
# SOMA reference body (SOMA-X, Apache-2.0), so Kimodo motions play on it directly. The SOMA reference and Kimodo's
# joint list are downloaded once into output_dir.
os.makedirs(output_dir, exist_ok=True)
soma_path = os.path.join(output_dir, "SOMA_template_rig.usda")
kimodo_config_path = os.path.join(output_dir, "kimodo_config.json")
for url, path in ((soma_url, soma_path), (kimodo_config_url, kimodo_config_path)):
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)  # noqa: S310 (fixed https URLs above)

bpy.ops.wm.read_homefile(use_empty=True)  # first: it replaces the window's screen and areas
win = bpy.context.window_manager.windows[0] if bpy.context.window_manager.windows else None
area = None if win is None else next((a for a in win.screen.areas if a.type == "VIEW_3D"), win.screen.areas[0])


def ctx(obj=None):
    """Operators need a window/area override after read_homefile in the UI; in background mode there is none."""
    extra = {}
    if obj is not None:
        extra = {"active_object": obj, "object": obj, "selected_objects": [obj], "selected_editable_objects": [obj]}
    if win is None:
        return bpy.context.temp_override(**extra)
    return bpy.context.temp_override(window=win, area=area, screen=win.screen, **extra)


# 1. SOMA reference: import, bake the T-pose as rest (the USD bind pose is an A-pose), drop eyes, merge twist bones.
with ctx():
    bpy.ops.wm.usd_import(filepath=soma_path, import_skeletons=True, import_blendshapes=False)
rig = bpy.data.objects["Root"]
skin = bpy.data.objects["c_skin_mid"]
SKIN_MATRIX = rig.matrix_world.copy()  # x0.01 and Y-up -> Z-up; keep it, unparenting drops it
for o in list(bpy.data.objects):
    if o.type == "MESH" and o is not skin:
        bpy.data.objects.remove(o, do_unlink=True)
with ctx(skin):
    bpy.ops.object.modifier_apply(modifier=next(m.name for m in skin.modifiers if m.type == "ARMATURE"))
bpy.context.view_layer.objects.active = rig
with ctx(rig):
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")
twist = re.compile(r"^(Left|Right)(Arm|ForeArm|Leg|Shin)Twist\d$")
for g in list(skin.vertex_groups):
    m = twist.match(g.name)
    if not m:
        continue
    target = skin.vertex_groups.get(m.group(1) + m.group(2)) or skin.vertex_groups.new(name=m.group(1) + m.group(2))
    for v in skin.data.vertices:
        for e in v.groups:
            if e.group == g.index and e.weight > 0:
                target.add([v.index], e.weight, "ADD")
    skin.vertex_groups.remove(g)

# 2. Clean SOMA77 armature from Kimodo's joint list, joint positions from the T-pose rig, bones pointing at children.
with open(kimodo_config_path) as f:
    cfg = json.load(f)["skeleton_data"]["output"]
names, parents = cfg["joint_names"], cfg["parents"]
heads = {n: Vector(rig.matrix_world @ rig.data.bones[n].head_local) for n in names}
children = {n: [names[c] for c, p in enumerate(parents) if p == i] for i, n in enumerate(names)}
data = bpy.data.armatures.new("SOMA77")
arm = bpy.data.objects.new("SOMA77", data)
bpy.context.scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
with ctx(arm):
    bpy.ops.object.mode_set(mode="EDIT")
    eb = data.edit_bones
    root = eb.new("root")
    root.head, root.tail = (0, 0, 0), (0, -0.15, 0)
    made = {}
    for i, n in enumerate(names):
        b = eb.new(n)
        b.head = heads[n]
        if n == "Hips":
            d = heads["Spine1"] - heads[n]
        elif children[n]:
            d = sum((heads[c] for c in children[n]), Vector()) / len(children[n]) - heads[n]
        else:
            d = heads[n] - heads[names[parents[i]]]
        if d.length < 1e-3:
            d = Vector((0, 0, 0.02))
        b.tail = heads[n] + d.normalized() * max(min(d.length, 0.5), 0.015)
        made[n] = b
    for i, n in enumerate(names):
        made[n].parent = made[names[parents[i]]] if parents[i] >= 0 else root
    bpy.ops.object.mode_set(mode="OBJECT")
for m in list(skin.modifiers):
    skin.modifiers.remove(m)
skin.parent = None
skin.matrix_world = SKIN_MATRIX
bpy.data.objects.remove(rig, do_unlink=True)
for o in [o for o in bpy.data.objects if o.type == "EMPTY"]:
    bpy.data.objects.remove(o, do_unlink=True)
bpy.context.view_layer.update()
skin_pts = np.array([skin.matrix_world @ v.co for v in skin.data.vertices])
if abs(skin_pts[:, 2].max() - 1.772) > 0.01:
    raise RuntimeError("The SOMA body should be 1.772 m tall with the feet at 0, its transform is wrong")


def transfer_weights(target):
    """SOMA weights onto `target`: nearest face interpolated, then normalize, max 4 influences, drop unused by name."""
    skin.hide_viewport = False  # a hidden source is not evaluated and the transfer comes out partial
    bpy.context.view_layer.update()
    target.vertex_groups.clear()
    for g in skin.vertex_groups:
        target.vertex_groups.new(name=g.name)
    dt = target.modifiers.new("WeightsFromSOMA", "DATA_TRANSFER")
    dt.object = skin
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"
    dt.layers_vgroup_select_src = "ALL"
    dt.layers_vgroup_select_dst = "NAME"
    with ctx(target):
        bpy.ops.object.modifier_apply(modifier=dt.name)
    skin.hide_viewport = True
    vg = target.vertex_groups
    name_of = {g.index: g.name for g in vg}
    for v in target.data.vertices:
        ws = sorted(((name_of[e.group], e.weight) for e in v.groups if e.weight > 1e-4), key=lambda x: -x[1])
        keep = ws[:4]
        total = sum(w for _, w in keep)
        for n, _ in ws[4:]:
            vg[n].remove([v.index])
        for n, w in keep:
            vg[n].add([v.index], w / total, "REPLACE")
    used = {name_of[e.group] for v in target.data.vertices for e in v.groups if e.weight > 1e-4}
    for n in [g.name for g in vg if g.name not in used]:  # by name: removing a group renumbers the others
        vg.remove(vg[n])


# 3. Coarse mesh: same height as SOMA, centered, feet on the floor.
before = set(bpy.data.objects)
with ctx():
    bpy.ops.import_scene.gltf(filepath=coarse_mesh_path)
coarse = next(o for o in bpy.data.objects if o not in before and o.type == "MESH")
coarse.name = "Character_coarse"
coarse.parent = None
bpy.context.view_layer.update()
pts = np.array([coarse.matrix_world @ v.co for v in coarse.data.vertices])
scale = (skin_pts[:, 2].max() - skin_pts[:, 2].min()) / (pts[:, 2].max() - pts[:, 2].min())
coarse.scale = [s * scale for s in coarse.scale]
bpy.context.view_layer.update()
pts = np.array([coarse.matrix_world @ v.co for v in coarse.data.vertices])
center = (skin_pts[:, :2].min(0) + skin_pts[:, :2].max(0)) / 2 - (pts[:, :2].min(0) + pts[:, :2].max(0)) / 2
coarse.location += Vector((*center.tolist(), skin_pts[:, 2].min() - pts[:, 2].min()))
with ctx(coarse):
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# 4. Low-poly: voxel clean-up, then symmetric collapse decimation to target_triangles. (QuadriFlow refused this mesh.)
low = coarse.copy()
low.data = coarse.data.copy()
low.name = low.data.name = "Character_low"
bpy.context.scene.collection.objects.link(low)
low.data.remesh_voxel_size = 0.008
low.data.use_remesh_preserve_volume = True
with ctx(low):
    bpy.ops.object.voxel_remesh()
bm = bmesh.new()
bm.from_mesh(low.data)
bmesh.ops.triangulate(bm, faces=bm.faces)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
# The voxel clean-up can leave tiny loose pieces next to the body. Keep only the body (the biggest connected piece):
# the decimation collapses loose pieces into flat two-sided slivers, and glTF exporters drop those faces as invalid,
# which leaves small holes.
faces_left = set(bm.faces)
pieces = []
while faces_left:
    piece = [faces_left.pop()]
    stack = list(piece)
    while stack:
        for edge in stack.pop().edges:
            for face in edge.link_faces:
                if face in faces_left:
                    faces_left.remove(face)
                    piece.append(face)
                    stack.append(face)
    pieces.append(piece)
pieces.sort(key=len)
for piece in pieces[:-1]:
    bmesh.ops.delete(bm, geom=piece, context="FACES")
print(f"loose pieces removed: {len(pieces) - 1}")
bm.to_mesh(low.data)
bm.free()
dec = low.modifiers.new("Decimate", "DECIMATE")
dec.decimate_type = "COLLAPSE"
dec.ratio = target_triangles / len(low.data.polygons)
dec.use_symmetry = True
dec.symmetry_axis = "X"
dec.use_collapse_triangulate = True
with ctx(low):
    bpy.ops.object.modifier_apply(modifier=dec.name)
low.data.shade_smooth()  # flat shading shows every triangle and splits all vertices in the GLB

# 5. Pose-fit: rotate each limb so its centerline lies on SOMA's bone, then bake the shape into both meshes. The
# centers are measured on the dense mesh, the low-poly one has too few vertices around the joints for that.
for o in (low, coarse):
    transfer_weights(o)
    o.modifiers.new("Armature", "ARMATURE").object = arm
M, Minv = arm.matrix_world.copy(), arm.matrix_world.inverted()
J = {b.name: Vector(M @ b.head_local) for b in arm.data.bones}


def deformed_points():
    ev = coarse.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return np.array([coarse.matrix_world @ v.co for v in ev.data.vertices])


def center_at(P, axis, value, side, band=0.015):
    sel = P[(np.abs(P[:, axis] - value) < band) & (np.sign(P[:, 0]) == side)]
    return Vector(sel.mean(0))


def rotate_bone(name, pivot, current_dir, target_dir):
    q = current_dir.normalized().rotation_difference(target_dir.normalized())
    W = Matrix.Translation(pivot) @ q.to_matrix().to_4x4() @ Matrix.Translation(-pivot)
    pb = arm.pose.bones[name]
    pb.matrix = Minv @ W @ M @ pb.matrix
    bpy.context.view_layer.update()


for side, S in ((1, "Left"), (-1, "Right")):
    hip, knee, ankle = J[f"{S}Leg"], J[f"{S}Shin"], J[f"{S}Foot"]
    k = center_at(deformed_points(), 2, knee.z, side)
    k.z = knee.z
    rotate_bone(f"{S}Leg", hip, k - hip, knee - hip)
    a = center_at(deformed_points(), 2, ankle.z + 0.03, side)
    a.z = ankle.z + 0.03
    rotate_bone(f"{S}Shin", knee, a - knee, ankle + Vector((0, 0, 0.03)) - knee)
    sh, el, wr = J[f"{S}Arm"], J[f"{S}ForeArm"], J[f"{S}Hand"]
    e = center_at(deformed_points(), 0, el.x, side)
    e.x = el.x
    rotate_bone(f"{S}Arm", sh, e - sh, el - sh)
    w = center_at(deformed_points(), 0, wr.x, side)
    w.x = wr.x
    rotate_bone(f"{S}ForeArm", el, w - el, wr - el)
for o in (low, coarse):
    with ctx(o):
        bpy.ops.object.modifier_apply(modifier="Armature")
    o.vertex_groups.clear()
for pb in arm.pose.bones:
    pb.matrix_basis = Matrix.Identity(4)
coarse.hide_viewport = True

# 6. Skin the low-poly mesh and save.
transfer_weights(low)
low.parent = arm
low.modifiers.new("Armature", "ARMATURE").object = arm

# 7. The coarse mesh again, unfitted and untouched, for projecting the concept images as a texture: the images
# line up with this shape (same vertex order as Character_coarse).
before = set(bpy.data.objects)
with ctx():
    bpy.ops.import_scene.gltf(filepath=coarse_mesh_path)
unfit = next(o for o in bpy.data.objects if o not in before and o.type == "MESH")
unfit.name = "Coarse_unfit"
unfit.parent = None
for o in [o for o in bpy.data.objects if o not in before and o is not unfit]:
    bpy.data.objects.remove(o, do_unlink=True)
unfit.hide_viewport = True
output_path = os.path.abspath(os.path.join(output_dir, "rig_character.blend"))
bpy.ops.wm.save_as_mainfile(filepath=output_path)
print("triangles:", sum(len(p.vertices) - 2 for p in low.data.polygons), "saved:", output_path)
