import os

import numpy as np
import torch
from diffusers import ModularPipeline
from diffusers.utils import load_image
from plyfile import PlyData, PlyElement


device = "cuda"
dtype = torch.bfloat16
repo_id = "OzzyGT/idol_custom_blocks"
output_dir = "./outputs/idol"
seed = 42
# a prepared image: 1024x1024, the object cropped with a margin and composited on black
image_url = "https://huggingface.co/datasets/OzzyGT/diffusers-examples/resolve/main/idol/nb-dragon-anime_input.png"

if not seed:
    seed = torch.randint(0, 2**32, (1,)).item()
generator = torch.Generator(device="cuda").manual_seed(seed)

pipe = ModularPipeline.from_pretrained(repo_id, trust_remote_code=True)
pipe.load_components(dtype=dtype)
pipe.to(device)

image = load_image(image_url)

gaussians = pipe(
    image=image,
    generator=generator,
    output="gaussians",
)

# the pipeline returns activated Gaussians; a standard 3DGS PLY stores log scales, logit opacities and y-up
xyz = gaussians["xyz"][0].float().cpu().numpy()
features_dc = gaussians["features_dc"][0].float().reshape(-1, 3).cpu().numpy()
opacity = torch.logit(gaussians["opacity"][0].float().clamp(1e-6, 1 - 1e-6)).cpu().numpy()
scale = torch.log(gaussians["scaling"][0].float().clamp_min(1e-6)).cpu().numpy()
w, x, y, z = gaussians["rotation"][0].float().cpu().numpy().T

# z-up to y-up: rotate +90 degrees about x, positions become (x, -z, y) and rotations are left-multiplied by it
xyz = np.stack([xyz[:, 0], -xyz[:, 2], xyz[:, 1]], axis=1)
rotation = np.stack([w - x, x + w, y - z, z + y], axis=1) * np.sqrt(0.5)

attributes = np.concatenate([xyz, np.zeros_like(xyz), features_dc, opacity, scale, rotation], axis=1)
names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
names += ["scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
vertices = np.empty(attributes.shape[0], dtype=[(name, "f4") for name in names])
for column, name in enumerate(names):
    vertices[name] = attributes[:, column]

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

PlyData([PlyElement.describe(vertices, "vertex")]).write(os.path.join(output_dir, f"base_example_{seed}.ply"))
