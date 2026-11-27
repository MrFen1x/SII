"""U-Net with skip connections. Output: unnormalized per-pixel class logits."""
import torch
from torch import nn
import torch.nn.functional as F


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                         nn.GroupNorm(4, outputs), nn.ReLU(inplace=True),
                         nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
                         nn.GroupNorm(4, outputs), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, classes=7, base=16):
        super().__init__()
        if base % 4:
            raise ValueError('base должна быть кратна 4')
        self.encoder1 = block(3, base)
        self.encoder2 = block(base, base * 2)
        self.encoder3 = block(base * 2, base * 4)
        self.bottleneck = block(base * 4, base * 8)
        self.decoder3 = block(base * 12, base * 4)
        self.decoder2 = block(base * 6, base * 2)
        self.decoder1 = block(base * 3, base)
        self.head = nn.Conv2d(base, classes, 1)

    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(F.max_pool2d(e1, 2))
        e3 = self.encoder3(F.max_pool2d(e2, 2))
        x = self.bottleneck(F.max_pool2d(e3, 2))
        for skip, decoder in [(e3, self.decoder3), (e2, self.decoder2), (e1, self.decoder1)]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))
        return self.head(x)
