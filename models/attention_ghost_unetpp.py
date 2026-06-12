import torch
import torch.nn as nn


class GhostBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.primary = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 2, 1),
            nn.BatchNorm2d(out_ch // 2),
            nn.ReLU(inplace=True)
        )

        self.cheap = nn.Sequential(
            nn.Conv2d(
                out_ch // 2,
                out_ch // 2,
                3,
                padding=1,
                groups=out_ch // 2
            ),
            nn.BatchNorm2d(out_ch // 2),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        y1 = self.primary(x)
        y2 = self.cheap(y1)
        return torch.cat([y1, y2], dim=1)


class AttentionGate(nn.Module):
    def __init__(self, Fg, Fl, Fint):
        super().__init__()

        self.Wg = nn.Conv2d(Fg, Fint, 1)
        self.Wx = nn.Conv2d(Fl, Fint, 1)

        self.psi = nn.Sequential(
            nn.Conv2d(Fint, 1, 1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        psi = self.relu(
            self.Wg(g) + self.Wx(x)
        )

        psi = self.psi(psi)

        return x * psi


class AttentionGhostUNetPP(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        self.pool = nn.MaxPool2d(2)

        self.enc1 = GhostBlock(3, 32)
        self.enc2 = GhostBlock(32, 64)
        self.enc3 = GhostBlock(64, 128)
        self.enc4 = GhostBlock(128, 256)

        self.bottleneck = GhostBlock(256, 512)

        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.att4 = AttentionGate(256, 256, 128)
        self.dec4 = GhostBlock(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.att3 = AttentionGate(128, 128, 64)
        self.dec3 = GhostBlock(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.att2 = AttentionGate(64, 64, 32)
        self.dec2 = GhostBlock(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.att1 = AttentionGate(32, 32, 16)
        self.dec1 = GhostBlock(64, 32)

        self.final = nn.Conv2d(
            32,
            num_classes,
            kernel_size=1
        )

    def forward(self, x):

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        e4_att = self.att4(d4, e4)
        d4 = self.dec4(torch.cat([d4, e4_att], dim=1))

        d3 = self.up3(d4)
        e3_att = self.att3(d3, e3)
        d3 = self.dec3(torch.cat([d3, e3_att], dim=1))

        d2 = self.up2(d3)
        e2_att = self.att2(d2, e2)
        d2 = self.dec2(torch.cat([d2, e2_att], dim=1))

        d1 = self.up1(d2)
        e1_att = self.att1(d1, e1)
        d1 = self.dec1(torch.cat([d1, e1_att], dim=1))

        return self.final(d1)