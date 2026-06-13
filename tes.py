import json
import os
from pathlib import Path

with open("VLADBench/all_task.json", "r") as f:
    data = json.load(f)

root_dir = Path("/mnt/d/av_bench/VLADBench/")

for key, value in data.items():
    if os.path.exists(root_dir / key):
        for key2, value2 in value.items():
            if os.path.exists(root_dir / key / key2):
                for item in value2:
                    if os.path.exists(root_dir / key / key2 / item):
                        pass
                    else:
                        print(f"{key}/{key2}/{item} does not exist.")
            else:
                print(f"{key}/{key2} does not exist.")
    else:
        print(f"{key} does not exist.")