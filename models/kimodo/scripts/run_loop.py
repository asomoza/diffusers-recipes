import os
import sys

import numpy as np
import torch
from diffusers import ModularPipelineBlocks


blocks_id = "OzzyGT/Kimodo_SOMA_Modular"
repo_id = "OzzyGT/Kimodo_SOMA_RP_v1_2"
output_dir = "./outputs/kimodo"
prompt = "a person running fast"
take_seed = 5  # the take the stride comes from
loop_seed = 12  # the loop generated between the two copies of the clip
clip_start = 63  # mid-stride, where the speed is steady
clip_frames = 9
loop_length = 17  # one stride: a left step and a right step
blend = 3

blocks = ModularPipelineBlocks.from_pretrained(
    blocks_id, trust_remote_code=True, components_repo=repo_id, trust_components_code=True
)
pipe = blocks.init_pipeline()
pipe.load_components(dtype={"text_encoder": torch.bfloat16, "default": torch.float32})
pipe.to("cuda")
forward_kinematics = sys.modules[type(pipe.motion_codec).__module__].forward_kinematics
skeleton = pipe.motion_codec.config.skeleton_data["output"]


def fix_up(motion, placed, eased=True):
    """The clips are a guide and the result lands a few cm off them. Move the body by that difference only in frames
    where both feet are in the air, so planted feet don't slide, then paste the clips back. The clip's hips position
    on the ground is pasted in full; height and rotations blend into the generated motion over `blend` frames, with
    an eased curve when `eased` (small motions like an idle show the corners of a straight blend)."""
    frames = len(motion["root_positions"])
    airborne = ~motion["foot_contacts"].any(axis=1)
    offset = np.zeros((frames, 3), dtype=np.float32)
    covered = np.zeros(frames, dtype=bool)
    for start, end, arrays, _ in placed:
        covered[start:end] = True
        offset[start:end] = arrays["root_positions"] - motion["root_positions"][start:end]
    offset[:, 1] = 0.0
    gaps = np.flatnonzero(np.diff(np.concatenate([[1], covered.astype(int), [1]])))
    for gap_start, gap_end in zip(gaps[::2], gaps[1::2], strict=True):
        before = offset[gap_start - 1] if gap_start > 0 else offset[gap_end]
        after = offset[gap_end] if gap_end < frames else before
        weight = np.cumsum(airborne[gap_start:gap_end]).astype(np.float32)
        weight = weight / weight[-1] if weight[-1] else np.linspace(0, 1, gap_end - gap_start, dtype=np.float32)
        offset[gap_start:gap_end] = before + (after - before) * weight[:, None]
    for start, end, _, _ in placed:
        offset[start:end] = offset[start - 1] if start > 0 else offset[end]
    for key in ("root_positions", "smooth_root_pos"):
        motion[key] += offset
    motion["posed_joints"] += offset[:, None]
    for start, end, arrays, entry in placed:
        n = end - start
        weight = np.ones(n, dtype=np.float32)
        if entry["blend"] and start:
            weight[: entry["blend"]] = np.linspace(0, 1, entry["blend"] + 1)[:-1]
        if entry["blend"] and end < frames:
            weight[-entry["blend"] :] = np.linspace(1, 0, entry["blend"] + 1)[1:]
        if eased:
            weight = weight * weight * (3 - 2 * weight)
        for key, value in motion.items():
            if key not in arrays or value.shape[1:] != arrays[key].shape[1:]:
                continue
            alpha = weight.reshape(n, *([1] * (value.ndim - 1)))
            if key in ("root_positions", "smooth_root_pos"):
                # blending the position on the ground squeezes the steps at the clip edges, so paste it in full
                alpha = np.repeat(alpha, 3, axis=1)
                alpha[:, [0, 2]] = 1.0
            if value.dtype == bool:
                value[start:end] = np.where(alpha >= 0.5, arrays[key], value[start:end])
            else:
                pasted = value[start:end] + (arrays[key] - value[start:end]) * alpha
                value[start:end] = np.where(alpha == 1, arrays[key], pasted)
        mixed = np.nonzero((weight > 0) & (weight < 1))[0] + start
        if len(mixed):
            # blended rotations are no longer rotations: project them back, then recompute the joints from them
            u, _, vh = np.linalg.svd(motion["local_rot_mats"][mixed])
            fix = np.ones(u.shape[:-1], dtype=u.dtype)
            fix[..., -1] = np.linalg.det(u @ vh)
            motion["local_rot_mats"][mixed] = (u * fix[..., None, :]) @ vh
            rotations, joints = forward_kinematics(
                torch.from_numpy(motion["local_rot_mats"][mixed]),
                torch.from_numpy(motion["root_positions"][mixed]),
                skeleton,
            )
            motion["global_rot_mats"][mixed], motion["posed_joints"][mixed] = rotations.numpy(), joints.numpy()
    return motion


# 1. A short take of the run. Even good takes speed up and slow down, so only one stride of it is used.
take = pipe(prompt=prompt, num_frames=120, seed=take_seed, num_inference_steps=100, output="motion")
source = {key: value[0].cpu().numpy() for key, value in take.items()}

# 2. The loop: a few frames of the stride at the start and again at the end, one stride later and moved forward by
# the distance the stride runs. Kimodo generates the rest of the stride in between.
root = source["root_positions"]
travel = root[clip_start + loop_length] - root[clip_start]
speed = np.linalg.norm(travel[[0, 2]]) / (loop_length / 30)
z = round(round(float(speed), 2) * loop_length / 30, 2)  # 4.78 m/s for 17 frames: 2.71 m
# At frame 63 he faces a little away from where he runs: `alignment="origin"` turns the clip so he faces forward, so
# the yaw turns it back and the loop runs straight.
heading = source["global_root_heading"][clip_start]
yaw = round(float(np.degrees(np.arctan2(heading[1], heading[0]) - np.arctan2(travel[0], travel[2]))), 2)
print(f"stride speed {speed:.2f} m/s, end clip {z} m ahead, yaw {yaw}")
clip = {
    "motion": source,
    "source_start": clip_start,
    "source_end": clip_start + clip_frames,
    "blend": blend,
    "alignment": "origin",
    "yaw": yaw,
}
clips = [{**clip, "anchor": "start"}, {**clip, "anchor": "end", "z": z}]
output = pipe(
    prompt=prompt,
    num_frames=loop_length + clip_frames,
    seed=loop_seed,
    num_inference_steps=100,
    source_motions=clips,
    output=["motion", "motion_conditions"],
)
motion = {key: value[0].cpu().numpy() for key, value in output["motion"].items()}
# A run moves enough to hide the corners of a straight blend.
fix_up(motion, output["motion_conditions"]["placed"], eased=False)

# Frames `blend` to `blend + loop_length` are the loop: both ends are the same stride frame, so it repeats seamlessly.
joints = motion["posed_joints"]
first, wrap = joints[blend], joints[blend + loop_length]
seam = np.abs((first - first[0] * [1, 0, 1]) - (wrap - wrap[0] * [1, 0, 1])).max()
print(f"loop: frames {blend} to {blend + loop_length - 1}, seam error {seam:.6f} m")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

np.savez(os.path.join(output_dir, "run_loop.npz"), **motion)
