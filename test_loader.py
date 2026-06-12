from dataset import UnderwaterDataset

dataset = UnderwaterDataset(
    image_dir="UNDER WATER IMAGE SEGMENTATION/images",
    mask_dir="UNDER WATER IMAGE SEGMENTATION/masks",
    image_size=256
)

print("Dataset size:", len(dataset))

image, mask = dataset[0]

print("Image shape:", image.shape)
print("Mask shape:", mask.shape)
print("Mask classes:", mask.unique())