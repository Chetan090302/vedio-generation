import json
from pathlib import Path

file_path=Path(__file__).parent.joinpath("story.json")
with open(file_path,"r",encoding="utf-8") as f:
    data11=json.loads(f.read())
scenes=data11["scenes"]
for scene in scenes:
    print(scene["telugu_text"])
    print("*"*10)

    