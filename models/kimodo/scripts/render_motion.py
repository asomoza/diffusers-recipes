import json
import os

import numpy as np
from diffusers.utils.export_utils import encode_video
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw


repo_id = "OzzyGT/Kimodo_SOMA_RP_v1_2"
motion_path = "./outputs/kimodo/base_example_42.npz"
output_dir = "./outputs/kimodo"
fps = 30
width = 768
height = 768
camera_distance = 4.0  # meters from the character
camera_height = 1.6  # meters above the ground
camera_yaw = 60.0  # degrees around the character, 0 looks at its starting front

motion = np.load(motion_path)
joints = motion["posed_joints"]
root = motion["smooth_root_pos"] if "smooth_root_pos" in motion else motion["root_positions"]

with open(hf_hub_download(repo_id, "motion_codec/config.json")) as f:
    skeleton = json.load(f)["skeleton_data"]["output"]
parents = skeleton["parents"]
names = skeleton["joint_names"]

# The camera follows the root on the ground plane, smoothed so the stride doesn't shake the view.
kernel = np.ones(15) / 15
# Odd reflection continues the root's direction past both ends, so the camera keeps its speed there.
padded = np.pad(root[:, [0, 2]], ((7, 7), (0, 0)), mode="reflect", reflect_type="odd")
follow = np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(2)], axis=-1)
yaw = np.radians(camera_yaw)
offset = np.array([np.sin(yaw), 0.0, np.cos(yaw)]) * camera_distance + [0.0, camera_height, 0.0]
focal = 1.2 * width


def project(points, eye, target):
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    local = (points - eye) @ np.stack([right, up, forward], axis=-1)
    depth = np.maximum(local[:, 2], 1e-3)
    pixels = np.stack([width / 2 + focal * local[:, 0] / depth, height / 2 - focal * local[:, 1] / depth], axis=-1)
    return pixels, local[:, 2]


# Ground grid lines every meter, cut into short segments so the ones behind the camera can be skipped.
steps = np.linspace(-8.0, 8.0, 65)
grid = []
for i in range(-8, 9):
    grid.append(np.stack([np.full_like(steps, i), np.zeros_like(steps), steps], axis=-1))
    grid.append(np.stack([steps, np.zeros_like(steps), np.full_like(steps, i)], axis=-1))


frames = []
for frame in range(len(joints)):
    target = np.array([follow[frame, 0], 0.9, follow[frame, 1]])
    eye = target + offset
    image = Image.new("RGB", (width, height), "black")
    draw = ImageDraw.Draw(image)

    # The grid stays fixed in the world, so it shows the root motion while the camera follows the character.
    center = np.array([np.round(follow[frame, 0]), 0.0, np.round(follow[frame, 1])])
    for line in grid:
        pixels, depth = project(line + center, eye, target)
        for k in range(len(line) - 1):
            if depth[k] > 0.2 and depth[k + 1] > 0.2:
                draw.line([tuple(pixels[k]), tuple(pixels[k + 1])], fill=(50, 50, 50), width=1)

    points, _ = project(joints[frame], eye, target)
    for joint, parent in enumerate(parents):
        if parent < 0:
            continue
        color = (90, 170, 255) if names[joint].startswith("Left") else (255, 150, 70)
        if not names[joint].startswith(("Left", "Right")):
            color = (235, 235, 235)
        draw.line([tuple(points[parent]), tuple(points[joint])], fill=color, width=4)
    draw.text((12, 12), f"frame {frame}", fill=(160, 160, 160))
    frames.append(image)

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

name = os.path.splitext(os.path.basename(motion_path))[0]
encode_video(frames, fps=fps, output_path=os.path.join(output_dir, f"{name}.mp4"))
