import os

import torch
from diffusers import ModularPipeline
from diffusers.utils import load_image
from sdnq import SDNQConfig  # noqa: F401
from sdnq.common import use_torch_compile as triton_is_available
from sdnq.loader import apply_sdnq_options_to_model


device = "cuda"
dtype = torch.bfloat16
SDNQ_BITS = 8  # 4 or 8
repo_id = f"OzzyGT/P_H3_Image_sdnq_dynamic_{SDNQ_BITS}bit"
output_dir = "./outputs/p_h3_image"
seed = 7
# the first image is the one to edit, the others are references named Picture 2, Picture 3 and so on
image_urls = [
    "https://huggingface.co/datasets/OzzyGT/diffusers-examples/resolve/main/p_h3_image/edit_picture_1.png",
    "https://huggingface.co/datasets/OzzyGT/diffusers-examples/resolve/main/p_h3_image/edit_picture_2.png",
]
prompt = """subject_definitions:
<Picture 1> is the source image and composition anchor: a rhino walking on sand.
<Picture 2> is a reference image: a man wearing a hat, sunglasses, and jacket.
<Subject 1> is the rhino in <Picture 1>.
<Subject 2> is the man in <Picture 2>.

summary:
[keyframe completion] The target is a single still frame, an edited version of <Picture 1>, in which <Subject 2> rides atop <Subject 1>.

retention_analysis:
<Picture 1> (composition anchor): partially_preserved - enclosure and lighting kept
<Picture 2> (reference): attribute_transfer - man's appearance and clothing
<Subject 1>: partially_preserved - pose adjusted to carry rider
<Subject 2>: attribute_transfer - seated on rhino's back

detailed_description:
Photographic style matching <Picture 1>. [Shot 1] <Subject 1> walks forward across the sandy enclosure. <Subject 2> sits mounted on the rhino's back, wearing his brown hat, sunglasses, and jacket from <Picture 2>, sized naturally to the animal. The wooden fence and warm lighting from <Picture 1> remain unchanged. The camera is static and nothing moves; the frame holds this single still image.

overall_soundscape:
N/A

non_diegetic_music:
N/A"""

if not seed:
    seed = torch.randint(0, 2**32, (1,)).item()
generator = torch.Generator(device="cpu").manual_seed(seed)

onload_device = torch.device(device)
offload_device = torch.device("cpu")

# the prompt is already written in full, so build the pipeline without the prompt upsampler step
blocks = ModularPipeline.from_pretrained(repo_id).blocks
blocks.sub_blocks.pop("prompt_upsampler")
pipe = blocks.init_pipeline(repo_id)
pipe.load_components(dtype=dtype)

if triton_is_available and (torch.cuda.is_available() or torch.xpu.is_available()):
    pipe.transformer = apply_sdnq_options_to_model(pipe.transformer, use_quantized_matmul=True)
    pipe.text_encoder = apply_sdnq_options_to_model(pipe.text_encoder, use_quantized_matmul=True)

pipe.transformer.enable_group_offload(
    onload_device=onload_device,
    offload_device=offload_device,
    offload_type="block_level",
    num_blocks_per_group=1,
    use_stream=True,
)
pipe.text_encoder.to(device)
pipe.text_connector.to(device)
pipe.vae.to(device)

images = [load_image(url) for url in image_urls]

image = pipe(
    prompt=prompt,
    image=images,
    height=1536,
    width=2720,
    generator=generator,
    output="images",
)[0]

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

image.save(os.path.join(output_dir, f"sdnq_{SDNQ_BITS}bit_edit_group_offload_{seed}.png"))
