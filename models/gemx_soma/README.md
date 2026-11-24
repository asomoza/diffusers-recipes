# GEM-X SOMA

| Script | Description |
| --- | --- |
| [base_example.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/gemx_soma/scripts/base_example.py) | Video-to-motion in float32, with no offloading: the video is resampled to 30 FPS and the SOMA77 motion and SOMA body parameters are saved as a `.npz` |

> [!NOTE]
> GEM-X SOMA runs with the [GEM-X SOMA Modular Diffusers](https://huggingface.co/OzzyGT/gemx_soma_custom_blocks) custom blocks, loaded with `trust_remote_code=True` and `trust_components_code=True`. The feet are locked while they touch the floor; pass `foot_lock=False` for the raw prediction.
