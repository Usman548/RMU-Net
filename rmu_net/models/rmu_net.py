from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock2D(nn.Module):
    """Residual block added to MobileNetV2 encoder (RMU-Net)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class RMUNet(nn.Module):
    """
    RMU-Net: MobileNetV2 encoder with residual blocks + U-Net decoder.

    Based on: Saeed et al., "RMU-Net: A Novel Residual Mobile U-Net Model for Brain
    Tumor Segmentation from MR Images", Electronics 2021, 10, 1962.
    https://doi.org/10.3390/electronics10161962
    """

    def __init__(self, in_channels: int = 4, num_classes: int = 4) -> None:
        super().__init__()
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

        try:
            backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        except Exception:
            backbone = mobilenet_v2(weights=None)

        self.input_conv = nn.Sequential(
            nn.Conv2d(in_channels, 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True),
        )

        features = backbone.features
        self.enc0 = features[0:2]   # 16 @ 112
        self.enc1 = features[2:4]   # 24 @ 56
        self.enc2 = features[4:7]   # 32 @ 28
        self.enc3 = features[7:11]  # 64 @ 14
        self.enc4 = features[11:14] # 96 @ 14
        self.enc5 = features[14:18] # 320 @ 7
        self.enc6 = features[18]    # 1280 @ 7

        self.res0 = ResidualBlock2D(16)
        self.res1 = ResidualBlock2D(24)
        self.res2 = ResidualBlock2D(32)
        self.res3 = ResidualBlock2D(64)
        self.res4 = ResidualBlock2D(96)
        self.res5 = ResidualBlock2D(320)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(1280, 512, kernel_size=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.dec5 = DecoderBlock(512, 320, 256)
        self.dec4 = DecoderBlock(256, 96, 128)
        self.dec3 = DecoderBlock(128, 64, 64)
        self.dec2 = DecoderBlock(64, 32, 32)
        self.dec1 = DecoderBlock(32, 24, 24)
        self.dec0 = DecoderBlock(24, 16, 16)

        self.seg_head = nn.Conv2d(16, num_classes, kernel_size=1)
        self.deep_sup = nn.Conv2d(64, num_classes, kernel_size=1)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = self.input_conv(x)
        s0 = self.res0(self.enc0(x))
        s1 = self.res1(self.enc1(s0))
        s2 = self.res2(self.enc2(s1))
        s3 = self.res3(self.enc3(s2))
        s4 = self.res4(self.enc4(s3))
        s5 = self.res5(self.enc5(s4))
        bottleneck = self.enc6(s5)
        return s0, s1, s2, s3, s4, s5, bottleneck

    def decode(self, skips: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        s0, s1, s2, s3, s4, s5, bottleneck = skips
        x = self.bottleneck(bottleneck)
        x = self.dec5(x, s5)
        x = self.dec4(x, s4)
        x = self.dec3(x, s3)
        deep = self.deep_sup(x)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        x = self.dec0(x, s0)
        logits = self.seg_head(x)
        logits = nn.functional.interpolate(logits, size=(224, 224), mode="bilinear", align_corners=False)
        deep = nn.functional.interpolate(deep, size=(224, 224), mode="bilinear", align_corners=False)
        return logits, deep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.decode(self.encode(x))
        return logits

    def forward_with_deep_supervision(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.decode(self.encode(x))
