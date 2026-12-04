import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from models.gpdl import generation_init_weights, load_state_dict

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False)
        )

    def forward(self, x):
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_out = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * torch.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn

class ResCBAMBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.ca = ChannelAttention(out_ch)
        self.sa = SpatialAttention()
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        out = self.conv(x)
        out = self.sa(self.ca(out))
        return self.act(out + self.shortcut(x))

class ASPPBottleneck(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid = in_ch // 2
        self.b1 = nn.Sequential(nn.Conv2d(in_ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.LeakyReLU(0.2, inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(in_ch, mid, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(mid), nn.LeakyReLU(0.2, inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(in_ch, mid, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(mid), nn.LeakyReLU(0.2, inplace=True))
        self.b4 = nn.Sequential(nn.Conv2d(in_ch, mid, 3, padding=8, dilation=8, bias=False), nn.BatchNorm2d(mid), nn.LeakyReLU(0.2, inplace=True))
        self.proj = ResCBAMBlock(mid * 4, out_ch)

    def forward(self, x):
        return self.proj(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1))

class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block = ResCBAMBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        return self.block(torch.cat([x, skip], dim=1))

class ResCBAM_GPDL(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, **kwargs):
        super().__init__()
        # Encoder: 256 -> 128 -> 64 -> 32
        self.enc1 = ResCBAMBlock(in_channels, 32)   # 256x256
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = ResCBAMBlock(32, 64)            # 128x128
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = ResCBAMBlock(64, 128)           # 64x64
        self.pool3 = nn.MaxPool2d(2, 2)

        # Multi-scale Dilated Bottleneck at 32x32
        self.bottleneck = ASPPBottleneck(128, 128)  # 32x32

        # Decoder with full skip connections (64 -> 128 -> 256)
        self.up3 = UpBlock(128, 128, 64)            # 64x64
        self.up2 = UpBlock(64, 64, 32)              # 128x128
        self.up1 = UpBlock(32, 32, 32)              # 256x256

        # Full-resolution refinement head (32 channels + raw 3-channel input shortcut!)
        self.head = nn.Sequential(
             nn.Conv2d(32 + in_channels, 16, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, out_channels, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        s1 = self.enc1(x)              # 256x256, 32ch
        s2 = self.enc2(self.pool1(s1)) # 128x128, 64ch
        s3 = self.enc3(self.pool2(s2)) # 64x64,   128ch
        b  = self.bottleneck(self.pool3(s3)) # 32x32, 128ch

        d3 = self.up3(b, s3)           # 64x64,   64ch
        d2 = self.up2(d3, s2)          # 128x128, 32ch
        d1 = self.up1(d2, s1)          # 256x256, 32ch
        return self.head(torch.cat([d1, x], dim=1))

    def init_weights(self, pretrained=None, strict=False, **kwargs):
        if isinstance(pretrained, str):
            weight = torch.load(pretrained, map_location="cpu")["state_dict"]
            load_state_dict(self, weight, strict=strict, logger=None)
        elif pretrained is None:
            generation_init_weights(self)
