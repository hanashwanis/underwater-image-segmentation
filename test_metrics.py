import torch
from metrics import *

pred = torch.randn(2, 4, 256, 256)

target = torch.randint(
    0,
    4,
    (2, 256, 256)
)

print("Accuracy :", pixel_accuracy(pred, target))
print("IoU      :", iou_score(pred, target))
print("Dice     :", dice_score(pred, target))
print("Precision:", precision_score(pred, target))
print("Recall   :", recall_score(pred, target))
print("F1       :", f1_score(pred, target))