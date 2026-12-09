import os
import sys

import numpy as np
import torch
from diffusers import ModularPipelineBlocks


blocks_id = "OzzyGT/Kimodo_SOMA_Modular"
repo_id = "OzzyGT/Kimodo_SOMA_RP_v1_2"
output_dir = "./outputs/kimodo"
prompt = "A person stands still, relaxed, breathing calmly."
seed = 10
loop_start, loop_end = 24, 107  # two moments of the take with the same pose and motion, 83 frames apart
crossfade = 6
head_down = 28.0  # degrees: this take looks up, turn the neck and head down to look straight ahead

blocks = ModularPipelineBlocks.from_pretrained(
    blocks_id, trust_remote_code=True, components_repo=repo_id, trust_components_code=True
)
pipe = blocks.init_pipeline()
pipe.load_components(dtype={"text_encoder": torch.bfloat16, "default": torch.float32})
pipe.to("cuda")
forward_kinematics = sys.modules[type(pipe.motion_codec).__module__].forward_kinematics
skeleton = pipe.motion_codec.config.skeleton_data["output"]


take = pipe(prompt=prompt, num_frames=120, seed=seed, num_inference_steps=100, output="motion")
source = {key: value[0].cpu().numpy() for key, value in take.items()}

# 1. The loop is cut straight from the take, nothing is generated: frames `loop_start` to `loop_end - 1`, with the last
# frames cross-faded into the frames before `loop_start`, so the last frame flows into the first.
length = loop_end - loop_start
idle = {key: value[loop_start:loop_end].copy() for key, value in source.items()}
for i in range(length - crossfade, length):
    weight = (i - (length - crossfade) + 1) / (crossfade + 1)
    weight = weight * weight * (3 - 2 * weight)
    before = loop_start + i - length
    blended = (1 - weight) * idle["local_rot_mats"][i] + weight * source["local_rot_mats"][before]
    u, _, vh = np.linalg.svd(blended)
    fix = np.ones(u.shape[:-1], dtype=u.dtype)
    fix[..., -1] = np.linalg.det(u @ vh)
    idle["local_rot_mats"][i] = (u * fix[..., None, :]) @ vh
    for key in ("root_positions", "smooth_root_pos"):
        idle[key][i] = (1 - weight) * idle[key][i] + weight * source[key][before]
rotations, joints = forward_kinematics(
    torch.from_numpy(idle["local_rot_mats"]), torch.from_numpy(idle["root_positions"]), skeleton
)
idle["global_rot_mats"], idle["posed_joints"] = rotations.numpy(), joints.numpy()

# 2. Turn the neck and head down by the same angle on every frame, so the loop stays seamless. The angle is spread over
# Neck1, Neck2 and Head around his sideways axis, so the neck bends instead of only the head.
names, parents = skeleton["joint_names"], skeleton["parents"]
index = {name: i for i, name in enumerate(names)}
chain = ("Neck1", "Neck2", "Head")
step = np.radians(head_down) / len(chain)
global_rots = idle["global_rot_mats"].astype(np.float64)
local_rots = idle["local_rot_mats"].astype(np.float64)


def axis_angle(axis, angle):
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


for f in range(length):
    facing = global_rots[f, index["Hips"]][:, 2].copy()
    facing[1] = 0.0
    side = np.cross(np.array([0.0, 1.0, 0.0]), facing)
    turned = {}
    for n, joint in enumerate(chain, start=1):
        new_global = axis_angle(side, step * n) @ global_rots[f, index[joint]]
        parent = parents[index[joint]]
        parent_global = turned.get(names[parent], global_rots[f, parent])
        local_rots[f, index[joint]] = parent_global.T @ new_global
        turned[joint] = new_global
idle["local_rot_mats"] = local_rots.astype(np.float32)
rotations, joints = forward_kinematics(
    torch.from_numpy(idle["local_rot_mats"]), torch.from_numpy(idle["root_positions"]), skeleton
)
idle["global_rot_mats"], idle["posed_joints"] = rotations.numpy(), joints.numpy()

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

np.savez(os.path.join(output_dir, "idle.npz"), **idle)
