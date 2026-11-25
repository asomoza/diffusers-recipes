# Kimodo

| Script | Description |
| --- | --- |
| [run_loop.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/kimodo/scripts/run_loop.py) | A seamless run loop: one stride of a generated run placed at the start and the end of a new motion as source clips, then a fix-up that moves the body onto the clips only while both feet are in the air and pastes the clips back. Saves `run_loop.npz` |
| [run_start.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/kimodo/scripts/run_start.py) | A start from standing that ends on the loop's first stride, so the loop continues from it without a jump. Saves `start.npz` |
| [run_stop.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/kimodo/scripts/run_stop.py) | A quick stop that begins on the loop's first stride and ends on the start's standing pose, so every piece connects. Saves `stop.npz` |
| [run_turn.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/kimodo/scripts/run_turn.py) | A 180° running turn in two passes: the loop's stride at both ends (one turned around), then the middle generated again with a better prompt while keeping the first and last strides in place. Saves `turn_first_pass.npz` and `turn.npz` |
| [render_motion.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/kimodo/scripts/render_motion.py) | Renders a SOMA77 motion `.npz` to an MP4: a stick figure on black with a 1 m ground grid and a camera that follows the character |
| [export_motion_glb.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/kimodo/scripts/export_motion_glb.py) | Exports a SOMA77 motion `.npz` to a `.glb` with the animation and root motion, either on a simple stick figure or on your own character rigged to the SOMA77 skeleton, ready for Blender or a game engine |
| [rig_character.py](https://github.com/asomoza/diffusers-recipes/blob/main/models/kimodo/scripts/rig_character.py) | Turns an untextured character mesh in a T-pose into a low-poly character skinned to the SOMA77 skeleton, using the skin weights of NVIDIA's [SOMA-X](https://huggingface.co/nvidia/SOMA-X) reference body, so Kimodo motions play on it directly. Runs in Blender 5.2 |

> [!NOTE]
> Run `run_loop.py` first, then `run_start.py`, `run_stop.py` and `run_turn.py`: each one loads the motions saved by the ones before it from `./outputs/kimodo/`. They use the [source motion clips](https://huggingface.co/OzzyGT/Kimodo_SOMA_Modular#source-motion-clips) of the Kimodo blocks and need a CUDA GPU.

> [!NOTE]
> `rig_character.py` runs inside Blender, not with `uv run`: `blender --background --python models/kimodo/scripts/rig_character.py`. It downloads the SOMA-X reference (Apache-2.0) and Kimodo's joint list into the output folder and saves a `.blend` with the skinned low-poly character.

> [!NOTE]
> `render_motion.py` and `export_motion_glb.py` read the SOMA77 skeleton from the [Kimodo model repository](https://huggingface.co/OzzyGT/Kimodo_SOMA_RP_v1_2) and need no GPU. `render_motion.py` uses the `video` extra (`uv sync --extra video`). The motion is in meters, +Y up and facing +Z, the same convention as glTF, so the export needs no axis conversion. With a character, the animation keeps the character's own bone lengths and drives its joints by name.
