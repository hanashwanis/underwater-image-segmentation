from PIL import Image
import numpy as np
import os

mask_dir = "UNDER WATER IMAGE SEGMENTATION/masks"

first_mask = os.listdir(mask_dir)[0]

mask = np.array(Image.open(os.path.join(mask_dir, first_mask)))

print("Mask:", first_mask)
print("Classes:", np.unique(mask))