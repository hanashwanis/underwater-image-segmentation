import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import UnderwaterDataset
from metrics import *

from models.unet import UNet
from models.ghost_unet import GhostUNet
from models.half_unet import HalfUNet
from models.attention_ghost_unetpp import AttentionGhostUNetPP


# ==========================
# CONFIG
# ==========================

IMAGE_SIZE = 256
BATCH_SIZE = 16
LR = 1e-4
EPOCHS =50

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)

# ==========================
# DATASET
# ==========================

train_dataset = UnderwaterDataset(
    image_dir="UNDER WATER IMAGE SEGMENTATION/images",
    mask_dir="UNDER WATER IMAGE SEGMENTATION/masks",
    image_size=IMAGE_SIZE
)

val_dataset = UnderwaterDataset(
    image_dir="UNDER WATER IMAGE SEGMENTATION/val_images",
    mask_dir="UNDER WATER IMAGE SEGMENTATION/val_masks",
    image_size=IMAGE_SIZE
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================
# CHOOSE MODEL
# ==========================

MODEL_NAME ="attention"
print(f"Running model: {MODEL_NAME}")

if MODEL_NAME == "unet":
    model = UNet(num_classes=4)

elif MODEL_NAME == "ghost":
    model = GhostUNet(num_classes=4)

elif MODEL_NAME == "half":
    model = HalfUNet(num_classes=4)

elif MODEL_NAME == "attention":
    model = AttentionGhostUNetPP(num_classes=4)

model = model.to(DEVICE)


# ==========================
# LOSS + OPTIMIZER
# ==========================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR
)


# ==========================
# TRAINING LOOP
# ==========================

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0

    for batch_idx, (images, masks) in enumerate(train_loader):

        if batch_idx % 50 == 0:
            print(f"Batch {batch_idx}/{len(train_loader)}")

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, masks)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {train_loss:.4f}"
    )
    # ==========================
# VALIDATION
# ==========================

model.eval()

acc_list = []
iou_list = []
dice_list = []
precision_list = []
recall_list = []
f1_list = []

with torch.no_grad():

    for images, masks in val_loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)

        acc_list.append(
            pixel_accuracy(outputs, masks).item()
        )

        iou_list.append(
            iou_score(outputs, masks).item()
        )

        dice_list.append(
            dice_score(outputs, masks).item()
        )

        precision_list.append(
            precision_score(outputs, masks).item()
        )

        recall_list.append(
            recall_score(outputs, masks).item()
        )

        f1_list.append(
            f1_score(outputs, masks).item()
        )

print(f"Val Accuracy : {sum(acc_list)/len(acc_list):.4f}")
print(f"Val IoU      : {sum(iou_list)/len(iou_list):.4f}")
print(f"Val Dice     : {sum(dice_list)/len(dice_list):.4f}")
print(f"Val Precision: {sum(precision_list)/len(precision_list):.4f}")
print(f"Val Recall   : {sum(recall_list)/len(recall_list):.4f}")
print(f"Val F1       : {sum(f1_list)/len(f1_list):.4f}")
torch.save(
    model.state_dict(),
    f"{MODEL_NAME}.pth"
)
print("Training Finished")