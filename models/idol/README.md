# Idol

| Script | Description |
| --- | --- |
| [base_example.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/idol/scripts/base_example.py) | Image-to-3D Gaussian splat in bfloat16, with no offloading, saved as a standard 3DGS `.ply` with `plyfile` |

> [!NOTE]
> Idol runs with the [Idol Modular Diffusers](https://huggingface.co/OzzyGT/idol_custom_blocks) custom blocks, loaded with `trust_remote_code=True`. The input is a prepared image: 1024x1024, the object cropped with a margin and composited on black. The pipeline returns the Gaussians as tensors; the script writes them as a `.ply` that any Gaussian splat viewer opens.
