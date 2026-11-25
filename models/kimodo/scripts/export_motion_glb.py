import json
import os
import struct

import numpy as np
from huggingface_hub import hf_hub_download


repo_id = "OzzyGT/Kimodo_SOMA_RP_v1_2"
motion_path = "./outputs/kimodo/base_example_42.npz"
character_path = None  # a GLB rigged to the SOMA77 skeleton (joint names as in Kimodo), or None for a stick figure
output_dir = "./outputs/kimodo"
fps = 30
start_frame = 0
end_frame = None  # exclusive, None for the whole motion
in_place = False  # remove the horizontal root travel

# Kimodo motions are in meters, +Y up, facing +Z, which is also glTF's convention, so no axis conversion is needed.
motion = np.load(motion_path)
frames = slice(start_frame, end_frame)
global_rot = motion["global_rot_mats"][frames].astype(np.float64)
local_rot = motion["local_rot_mats"][frames].astype(np.float64)
hips = motion["root_positions"][frames].astype(np.float64)
num_frames = len(global_rot)
if in_place:
    hips[:, [0, 2]] = hips[:1, [0, 2]]

with open(hf_hub_download(repo_id, "motion_codec/config.json")) as f:
    skeleton = json.load(f)["skeleton_data"]["output"]
names = skeleton["joint_names"]
parents = skeleton["parents"]
index = {name: i for i, name in enumerate(names)}
rest = np.array(skeleton["neutral_joints"], dtype=np.float64)
rest -= rest[index["Hips"]]
rest[:, 1] -= rest[:, 1].min()  # feet on the ground


def quat_from_matrix(m):
    """(..., 3, 3) rotation matrices to (..., 4) quaternions in glTF order (x, y, z, w)."""
    m = np.asarray(m, dtype=np.float64)
    w = np.sqrt(np.maximum(0, 1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2])) / 2
    x = np.sqrt(np.maximum(0, 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2])) / 2
    y = np.sqrt(np.maximum(0, 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2])) / 2
    z = np.sqrt(np.maximum(0, 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2])) / 2
    x = np.copysign(x, m[..., 2, 1] - m[..., 1, 2])
    y = np.copysign(y, m[..., 0, 2] - m[..., 2, 0])
    z = np.copysign(z, m[..., 1, 0] - m[..., 0, 1])
    q = np.stack([x, y, z, w], -1)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    # keep consecutive frames on the same hemisphere so interpolation takes the short way
    for t in range(1, q.shape[0]):
        flip = np.sum(q[t] * q[t - 1], axis=-1) < 0
        q[t][flip] *= -1
    return q


def quat_to_matrix(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    m[:3, :3] = quat_to_matrix(node.get("rotation", [0, 0, 0, 1])) * np.array(node.get("scale", [1, 1, 1]))
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


class Buffer:
    """Accumulates binary data and the glTF bufferViews/accessors that describe it."""

    def __init__(self, gltf, data=b""):
        self.gltf, self.data = gltf, bytearray(data)

    def add(self, array, component, kind, target=None, minmax=False):
        array = np.ascontiguousarray(array)
        while len(self.data) % 4:
            self.data += b"\0"
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": array.nbytes}
        if target:
            view["target"] = target
        self.data += array.tobytes()
        self.gltf.setdefault("bufferViews", []).append(view)
        count = array.shape[0]
        accessor = {
            "bufferView": len(self.gltf["bufferViews"]) - 1,
            "componentType": component,
            "count": count,
            "type": kind,
        }
        if minmax:
            flat = array.reshape(count, -1)
            accessor["min"], accessor["max"] = flat.min(0).tolist(), flat.max(0).tolist()
        self.gltf.setdefault("accessors", []).append(accessor)
        return len(self.gltf["accessors"]) - 1


FLOAT, USHORT, UINT = 5126, 5123, 5125

if character_path is None:
    # Stick figure: identity rest rotations, so Kimodo's local rotations are the node rotations directly.
    gltf = {"asset": {"version": "2.0", "generator": "diffusers-recipes export_motion_glb"}, "scene": 0}
    buf = Buffer(gltf)
    nodes = [{"name": "root", "children": [1]}]
    node_of = {}
    for i, name in enumerate(names):
        node_of[name] = len(nodes)
        offset = rest[i] - (rest[parents[i]] if parents[i] >= 0 else np.zeros(3))
        nodes.append({"name": name, "translation": offset.tolist()})
    for i, name in enumerate(names):
        children = [node_of[names[c]] for c, p in enumerate(parents) if p == i]
        if children:
            nodes[node_of[name]]["children"] = children
    joints = [0] + [node_of[n] for n in names]
    # a thin box from each joint to its child, rigidly skinned to that joint
    positions, joint_ids, indices = [], [], []
    for i, name in enumerate(names):
        for c in [c for c, p in enumerate(parents) if p == i] or []:
            a, b = rest[i], rest[c]
            axis = b - a
            length = np.linalg.norm(axis)
            if length < 1e-4:
                continue
            axis /= length
            side = np.cross(axis, [0, 0, 1] if abs(axis[2]) < 0.9 else [1, 0, 0])
            side /= np.linalg.norm(side)
            up = np.cross(axis, side)
            finger = any(k in name for k in ("Thumb", "Index", "Middle", "Ring", "Pinky"))
            width = 0.006 if finger else min(0.045, max(0.015, length * 0.15))
            base = len(positions)
            for end in (a, b):
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    positions.append(end + side * sx * width + up * sy * width)
                    joint_ids.append(i + 1)
            for q in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
                indices += [base + q[0], base + q[1], base + q[2], base + q[0], base + q[2], base + q[3]]
    positions = np.array(positions, dtype=np.float32)
    joint_attr = np.zeros((len(positions), 4), dtype=np.uint16)
    joint_attr[:, 0] = joint_ids
    weights = np.zeros((len(positions), 4), dtype=np.float32)
    weights[:, 0] = 1
    inverse_bind = np.tile(np.eye(4, dtype=np.float32), (len(joints), 1, 1))
    inverse_bind[1:, :3, 3] = -rest
    gltf["meshes"] = [
        {
            "name": "stick_body",
            "primitives": [
                {
                    "attributes": {
                        "POSITION": buf.add(positions, FLOAT, "VEC3", 34962, minmax=True),
                        "JOINTS_0": buf.add(joint_attr, USHORT, "VEC4", 34962),
                        "WEIGHTS_0": buf.add(weights, FLOAT, "VEC4", 34962),
                    },
                    "indices": buf.add(np.array(indices, dtype=np.uint32), UINT, "SCALAR", 34963),
                }
            ],
        }
    ]
    gltf["skins"] = [
        {
            "joints": joints,
            "skeleton": 0,
            "inverseBindMatrices": buf.add(inverse_bind.transpose(0, 2, 1).copy(), FLOAT, "MAT4"),
        }
    ]
    nodes.append({"name": "stick_body", "mesh": 0, "skin": 0})
    gltf["nodes"] = nodes
    gltf["scenes"] = [{"nodes": [0, len(nodes) - 1]}]
    rotations = {node_of[n]: quat_from_matrix(local_rot[:, i]) for i, n in enumerate(names)}
    root_translation = np.zeros((num_frames, 3))
    root_translation[:, [0, 2]] = hips[:, [0, 2]]
    translations = {0: root_translation, node_of["Hips"]: hips - root_translation}
else:
    # A character rigged to SOMA77: keep its bone lengths and rest orientations, drive rotations from Kimodo's global
    # rotations (pose = kimodo_global @ rest_global), and root motion on `root` (ground) and `Hips` (height).
    with open(character_path, "rb") as f:
        raw = f.read()
    json_len = struct.unpack("<I", raw[12:16])[0]
    gltf = json.loads(raw[20 : 20 + json_len])
    bin_start = 20 + json_len
    bin_len = struct.unpack("<I", raw[bin_start : bin_start + 4])[0]
    buf = Buffer(gltf, raw[bin_start + 8 : bin_start + 8 + bin_len])
    nodes = gltf["nodes"]
    parent_of = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    local_rest = [node_matrix(n) for n in nodes]
    global_rest = [None] * len(nodes)

    def global_of(i):
        if global_rest[i] is None:
            global_rest[i] = (global_of(parent_of[i]) if i in parent_of else np.eye(4)) @ local_rest[i]
        return global_rest[i]

    by_name = {n.get("name"): i for i, n in enumerate(nodes)}
    missing = [n for n in [*names, "root"] if n not in by_name]
    if missing:
        raise ValueError(f"The character is not rigged to SOMA77, missing joints: {missing[:5]}")
    # parents before children: walk the joint tree from `root`
    order, stack = [], [by_name["root"]]
    while stack:
        i = stack.pop()
        order.append(i)
        stack += [c for c in nodes[i].get("children", []) if nodes[c].get("name") in index]
    local_rotations = {i: np.zeros((num_frames, 3, 3)) for i in order}
    translations = {by_name["root"]: np.zeros((num_frames, 3)), by_name["Hips"]: np.zeros((num_frames, 3))}
    for t in range(num_frames):
        pose = {}
        for i in order:
            name = nodes[i]["name"]
            g = global_of(i).copy()
            if name == "root":
                g[:3, 3] = [hips[t, 0], global_of(i)[1, 3], hips[t, 2]]
            else:
                g[:3, :3] = global_rot[t, index[name]] @ global_of(i)[:3, :3]
                if name == "Hips":
                    g[:3, 3] = hips[t]
                else:
                    p = parent_of[i]
                    g[:3, 3] = (pose[p] @ np.linalg.inv(global_of(p)) @ global_of(i))[:3, 3]
            pose[i] = g
            parent_pose = pose.get(parent_of[i], global_of(parent_of[i])) if i in parent_of else np.eye(4)
            local = np.linalg.inv(parent_pose) @ g
            local_rotations[i][t] = local[:3, :3]
            if i in translations:
                translations[i][t] = local[:3, 3]
    rotations = {i: quat_from_matrix(m) for i, m in local_rotations.items()}

times = np.arange(num_frames, dtype=np.float32) / fps
time_accessor = buf.add(times, FLOAT, "SCALAR", minmax=True)
channels, samplers = [], []
for node, values in rotations.items():
    samplers.append(
        {
            "input": time_accessor,
            "output": buf.add(values.astype(np.float32), FLOAT, "VEC4"),
            "interpolation": "LINEAR",
        }
    )
    channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": "rotation"}})
for node, values in translations.items():
    samplers.append(
        {
            "input": time_accessor,
            "output": buf.add(values.astype(np.float32), FLOAT, "VEC3"),
            "interpolation": "LINEAR",
        }
    )
    channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": "translation"}})
name = os.path.splitext(os.path.basename(motion_path))[0]
gltf.setdefault("animations", []).append({"name": name, "channels": channels, "samplers": samplers})

while len(buf.data) % 4:
    buf.data += b"\0"
gltf["buffers"] = [{"byteLength": len(buf.data)}]
json_bytes = json.dumps(gltf, separators=(",", ":")).encode()
json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
glb = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(json_bytes) + 8 + len(buf.data))
glb += struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
glb += struct.pack("<II", len(buf.data), 0x004E4942) + bytes(buf.data)

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

suffix = "character" if character_path else "stick"
with open(os.path.join(output_dir, f"{name}_{suffix}.glb"), "wb") as f:
    f.write(glb)
