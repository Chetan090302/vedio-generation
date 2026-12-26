
import os
import shutil
from pathlib import Path

from gradio_client import Client, handle_file

SPACE_ID = "zerogpu-aoti/wan2-2-fp8da-aoti-faster"

INPUT_IMAGE = "input.png"
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

if not Path(INPUT_IMAGE).exists():
    raise FileNotFoundError(f"Starting image not found: {INPUT_IMAGE}")

# Connect to Hugging Face Space
client_kwargs = {}
hf_token = os.getenv("HF_TOKEN")
if hf_token:
    client_kwargs["token"] = hf_token
client = Client(SPACE_ID, **client_kwargs)

# Prompt describing the animation
prompt = """
Use the exact Tenali Ramakrishna character from the input image.
Preserve his original face, facial features, hairstyle, body shape,
yellow and red traditional clothing, jewellery and 3D cartoon appearance.
Do not redesign or change the character.

Tenali Ramakrishna stands in front of King Krishnadevaraya
inside the beautiful Vijayanagara royal palace.

Tenali holds a small golden antique object in his right hand.
He slowly raises the object towards the king, clearly displaying it.

Tenali uses his left hand to make expressive explanatory gestures,
as if silently demonstrating the importance of the object.

IMPORTANT: Both characters remain completely silent.
Keep Tenali's mouth closed throughout the entire video.
No speaking, no talking, no lip movement and no lip synchronization.
Maintain a gentle, confident smile with subtle facial expressions.

The king silently observes the golden object with curiosity.
He slightly leans forward and nods while looking at the object.
Keep the king's mouth closed too.

Natural hand gestures, subtle blinking, expressive stylized character
animation and smooth cinematic camera movement.

Polished stylized 3D animated feature-film look throughout. Render both
characters and the Vijayanagara palace as detailed 3D animated models
with appealing shapes, expressive faces, coherent materials, soft
dimensional shading, warm designed lighting and vibrant colours.
Preserve the characters' recognizable identities while keeping the
entire result clearly animated, not live-action or photorealistic.

Maintain exact character identity, clothing and facial appearance.
"""

negative_prompt = """
talking, speaking, lip sync, lip movement, mouth opening,
moving lips, open mouth, exaggerated facial expressions,
singing, dialogue, distorted face, deformed hands,
extra fingers, flickering, changing clothes,
inconsistent characters, low quality, watermark,
text, subtitles, camera shake,
photorealistic, live-action, photographic skin texture
"""

# Inspect the Space's available API
print("Available API endpoints:")
client.view_api()

# Generate video
result = client.predict(
    input_image=handle_file(INPUT_IMAGE),
    prompt=prompt,
    steps=6,
    negative_prompt=negative_prompt,
    duration_seconds=5,
    guidance_scale=1,
    guidance_scale_2=1,
    seed=42,
    randomize_seed=False,
    api_name="/generate_video",
)

generated_video, seed_used = result

print("Video generated successfully!")
print("Seed:", seed_used)
print("Video path:", generated_video)

print("Generation result:", result)
