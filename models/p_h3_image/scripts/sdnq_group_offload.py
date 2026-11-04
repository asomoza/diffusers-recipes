import os

import torch
from diffusers import ModularPipeline
from sdnq import SDNQConfig  # noqa: F401
from sdnq.common import use_torch_compile as triton_is_available
from sdnq.loader import apply_sdnq_options_to_model


device = "cuda"
dtype = torch.bfloat16
SDNQ_BITS = 8  # 4 or 8
repo_id = f"OzzyGT/P_H3_Image_sdnq_dynamic_{SDNQ_BITS}bit"
output_dir = "./outputs/p_h3_image"
seed = 7
prompt = """A photograph by an experienced documentary photographer, shot on a 35mm lens at f/4 and 1/250 second, ISO 200, of a small hardware store counter in mid-morning. Soft daylight enters from the front window on the left and falls across the worn wooden counter, with gentle shadows and detail kept in the darker areas. A middle-aged shopkeeper in a grey canvas apron stands behind the counter, weighing a handful of brass screws on a small white scale, his hands slightly blurred by the motion of tipping the screws. On the counter sit a cardboard box of nails, a tape measure and a paper bag, all with real wear and creases. Behind him on the wall hangs a hand-painted wooden sign reading "DIFFUSERS HARDWARE", its paint chipped at the edges. Below it, a small paper tag on a shelf reads "8 STEPS". The shopkeeper's face is calm and focused, with real skin texture and fine lines. Natural, restrained palette, true white balance, fine film grain. There is no other text."""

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

image = pipe(
    prompt=prompt,
    height=1536,
    width=2720,
    generator=generator,
    output="images",
)[0]

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

image.save(os.path.join(output_dir, f"sdnq_{SDNQ_BITS}bit_group_offload_{seed}.png"))
