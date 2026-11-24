import os

import numpy as np
import torch
from diffusers import ModularPipelineBlocks
from huggingface_hub import hf_hub_download
from torchcodec.decoders import VideoDecoder


device = "cuda"
dtype = torch.float32
repo_id = "OzzyGT/gemx_soma_custom_blocks"
components_repo = "OzzyGT/gemx_soma_diffusers"
output_dir = "./outputs/gemx_soma"
fps = 30  # GEM-X works at 30 FPS, the video is resampled to it
# an AI-generated clip: the first frame with MiniMax-H3-Image and the video with MiniMax-H3
video_path = hf_hub_download("OzzyGT/diffusers-examples", "gem-x/karate_input.mp4", repo_type="dataset")

blocks = ModularPipelineBlocks.from_pretrained(
    repo_id,
    trust_remote_code=True,
    components_repo=components_repo,
    trust_components_code=True,
)
pipe = blocks.init_pipeline()
pipe.load_components(dtype=dtype)
pipe.to(device)

# the frame shown at every 1/30 s of the clip, as (frames, height, width, 3) uint8
decoder = VideoDecoder(video_path)
duration = decoder.metadata.duration_seconds
times = [i / fps for i in range(round(duration * fps)) if i / fps < duration]
video = decoder.get_frames_played_at(seconds=times).data.permute(0, 2, 3, 1).numpy()

result = pipe(video=video, output=["motion", "soma_params"])

# motion: SOMA77 at 30 FPS, in meters and +Y up, with Kimodo's joint order and rotation convention
arrays = {key: value.cpu().numpy() for key, value in result["motion"].items()}
arrays.update({f"soma_params_{key}": value.cpu().numpy() for key, value in result["soma_params"].items()})

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

np.savez_compressed(os.path.join(output_dir, "base_example.npz"), **arrays)
