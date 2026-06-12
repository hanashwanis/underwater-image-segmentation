import os
import json
import cv2
import numpy as np
from tqdm import tqdm

CLASS_MAP = {
    "animal fish": 1,
    "animal crab": 1,
    "animal eel": 1,
    "animal shells": 1,
    "animal starfish": 1,
    "animal etc": 1,

    "plant": 2,

    "trash plastic": 3,
    "trash metal": 3,
    "trash can": 3,
    "trash rope": 3,
    "trash net": 3,
    "trash fabric": 3,
    "trash paper": 3,
    "trash rubber": 3,
    "trash wood": 3,
    "trash wreckage": 3,
    "trash branch": 3,
    "trash etc": 3,
    "trash unknown instance": 3,
    "trash fishing gear": 3,
    "trash tarp": 3
}

ANN_DIR = "val_annotations"
MASK_DIR = "val_masks"
os.makedirs(MASK_DIR, exist_ok=True)

for file in tqdm(os.listdir(ANN_DIR)):

    if not file.endswith(".json"):
        continue

    with open(os.path.join(ANN_DIR, file), "r") as f:
        data = json.load(f)

    h = data["size"]["height"]
    w = data["size"]["width"]

    mask = np.zeros((h, w), dtype=np.uint8)

    for obj in data["objects"]:

        cls = obj["classTitle"]

        if cls not in CLASS_MAP:
            continue

        if obj["geometryType"] != "polygon":
            continue

        label = CLASS_MAP[cls]

        pts = np.array(
            obj["points"]["exterior"],
            dtype=np.int32
        )

        cv2.fillPoly(mask, [pts], label)

    output_name = file.replace(".jpg.json", ".png")

    cv2.imwrite(
        os.path.join(MASK_DIR, output_name),
        mask
    )

print("Masks Generated Successfully!")
