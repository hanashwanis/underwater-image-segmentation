import torch
from attention_ghost_unetpp import AttentionGhostUNetPP

model = AttentionGhostUNetPP(num_classes=4)

x = torch.randn(2, 3, 256, 256)

y = model(x)
