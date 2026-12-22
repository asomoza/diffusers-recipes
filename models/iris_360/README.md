# iris-360

| Script | Description |
| --- | --- |
| [base_example.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/iris_360/scripts/base_example.py) | Text to a 3200x1600 360° panorama in bfloat16, with no offloading (needs about 54 GB of VRAM) |
| [group_offload.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/iris_360/scripts/group_offload.py) | bfloat16 with leaf-level group offloading for the transformer and text encoder, and tiled VAE decoding, the lowest-VRAM option |

> [!NOTE]
> iris-360 runs as a Modular Diffusers pipeline built from the [iris-360 custom blocks](https://huggingface.co/OzzyGT/iris_360_custom_blocks). `trust_remote_code=True` runs the code of the blocks repository, so only use it with repositories you trust. The scripts use the `dev` model (50 steps); change `repo_id` to use `fast` (8 steps). The weights are noncommercial.
