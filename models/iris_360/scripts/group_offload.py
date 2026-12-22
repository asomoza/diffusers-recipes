import os

import torch
from diffusers import ModularPipelineBlocks
from diffusers.hooks import apply_group_offloading


device = "cuda"
dtype = torch.bfloat16
repo_id = "OzzyGT/iris_360_dev_diffusers"  # or "OzzyGT/iris_360_fast_diffusers", distilled to 8 steps
blocks_repo_id = "OzzyGT/iris_360_custom_blocks"
output_dir = "./outputs/iris_360"
seed = None
prompt = (
    "A wooden deck over the turquoise lagoon of Bora Bora on a bright sunny morning. Ahead, the steep green peak "
    "of Mount Otemanu rising across the lagoon, with a few small clouds around its summit. To the right, a row of "
    "overwater bungalows with thatched roofs along a wooden walkway. Behind, the walkway leading back to a white "
    "sand beach with leaning coconut palms. To the left, the open lagoon fading from pale turquoise to deep blue, "
    "with a white line of waves on the distant reef and a small outrigger canoe. Overhead, a clear blue sky with "
    "a few soft white clouds. Underfoot, weathered wooden planks, with clear shallow water, coral and small fish "
    "visible around the deck."
)

if not seed:
    seed = torch.randint(0, 2**32, (1,)).item()
generator = torch.Generator(device="cpu").manual_seed(seed)

onload_device = torch.device(device)
offload_device = torch.device("cpu")

# trust_remote_code runs the code of the blocks repository, only use it with repositories you trust
blocks = ModularPipelineBlocks.from_pretrained(blocks_repo_id, trust_remote_code=True)
pipe = blocks.init_pipeline(repo_id)
# the VAE runs in float32, like the original
pipe.load_components(dtype={"default": dtype, "vae": torch.float32})

pipe.transformer.enable_group_offload(
    onload_device=onload_device,
    offload_device=offload_device,
    offload_type="leaf_level",
    use_stream=True,
)
apply_group_offloading(
    pipe.text_encoder,
    onload_device=onload_device,
    offload_device=offload_device,
    offload_type="leaf_level",
    use_stream=True,
)
pipe.vae.to(device)
# without tiling the decode needs about 22 GB of VRAM; it changes the image slightly
pipe.vae.enable_tiling()

# always 3200x1600, the number of steps comes from the model repository
image = pipe(prompt=prompt, generator=generator, output="images")[0]

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

image.save(os.path.join(output_dir, f"group_offload_{seed}.png"))
