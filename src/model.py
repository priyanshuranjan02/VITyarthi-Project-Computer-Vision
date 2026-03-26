import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- Basic Conv Block ----------
class REBNCONV(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

# ---------- Simple U-Net Style Block ----------
class RSU(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch):
        super().__init__()
        self.conv_in = REBNCONV(in_ch, out_ch)

        self.down1 = REBNCONV(out_ch, mid_ch)
        self.pool = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        self.down2 = REBNCONV(mid_ch, mid_ch)

        self.up = REBNCONV(mid_ch*2, out_ch)

    def forward(self, x):
        x_in = self.conv_in(x)

        x1 = self.down1(x_in)
        x2 = self.pool(x1)
        x2 = self.down2(x2)

        x2 = F.interpolate(x2, size=x1.shape[2:], mode='bilinear', align_corners=False)

        x = torch.cat((x1, x2), dim=1)
        x = self.up(x)

        return x + x_in

# ---------- U2NETP (Lightweight) ----------
class U2NETP(nn.Module):
    def __init__(self, in_ch=3, out_ch=1):
        super().__init__()

        self.stage1 = RSU(in_ch, 16, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.stage2 = RSU(64, 16, 64)
        self.pool2 = nn.MaxPool2d(2)

        self.stage3 = RSU(64, 16, 64)

        self.up2 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(64, 64, 2, stride=2)

        self.out_conv = nn.Conv2d(64, out_ch, 1)

    def forward(self, x):
        x1 = self.stage1(x)
        x2 = self.pool1(x1)

        x2 = self.stage2(x2)
        x3 = self.pool2(x2)

        x3 = self.stage3(x3)

        x = self.up2(x3)
        x = x + x2

        x = self.up1(x)
        x = x + x1

        out = self.out_conv(x)

        return [out]  # keep list format for compatibility