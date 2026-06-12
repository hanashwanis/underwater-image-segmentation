from PIL import Image
import numpy as np
import os

mask_dir = "UNDER WATER IMAGE SEGMENTATION/masks"

all_classes = set()

for i, f in enumerate(os.listdir(mask_dir)):
    mask = np.array(Image.open(os.path.join(mask_dir, f)))
    all_classes.update(np.unique(mask).tolist())

    if i % 500 == 0:
        print("Processed", i)

print("All classes:", sorted(all_classes))