# P-H3-Image

| Script | Description |
| --- | --- |
| [base_example.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/p_h3_image/scripts/base_example.py) | Text-to-image in bfloat16, with no offloading |
| [edit_example.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/p_h3_image/scripts/edit_example.py) | Image editing with two input images (the image to edit and a reference) in bfloat16, with no offloading |
| [group_offload.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/p_h3_image/scripts/group_offload.py) | Text-to-image in bfloat16 with block-level group offloading for the transformer; the text encoder and VAE stay on the GPU |
| [sdnq_example.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/p_h3_image/scripts/sdnq_example.py) | SDNQ dynamic quantization (4-bit or 8-bit, toggle via `SDNQ_BITS`), text-to-image with no offloading |
| [sdnq_edit_example.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/p_h3_image/scripts/sdnq_edit_example.py) | SDNQ dynamic quantization (4-bit or 8-bit, toggle via `SDNQ_BITS`), image editing with no offloading |
| [sdnq_group_offload.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/p_h3_image/scripts/sdnq_group_offload.py) | SDNQ dynamic quantization (4-bit or 8-bit, toggle via `SDNQ_BITS`), text-to-image with block-level group offloading for the transformer |
| [sdnq_edit_group_offload.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/p_h3_image/scripts/sdnq_edit_group_offload.py) | SDNQ dynamic quantization (4-bit or 8-bit, toggle via `SDNQ_BITS`), image editing with block-level group offloading for the transformer |

> [!NOTE]
> P-H3-Image renders full, specific prompts much better than short requests. All scripts skip the pipeline's prompt upsampler step and pass a prompt written by the upsampler, so write yours following the [prompting guide](https://huggingface.co/PrunaAI/P-H3-Image#prompting) or keep the upsampler step to expand a short request. The model samples 8 steps over its own sigma grid without CFG, so there is no `num_inference_steps` or `guidance_scale`.
