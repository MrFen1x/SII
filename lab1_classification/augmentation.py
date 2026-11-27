"""Random, per-image affine transformations of normalized image batches."""
import math

import torch
import torch.nn.functional as F


class FashionAugment:
    """Mild geometry changes preserving the class of a clothing item.

    A separate random generator leaves model initialization and dropout RNG
    unchanged. The source images are never modified in place.
    """

    def __init__(self, seed=42, strength=0.4):
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.strength = strength

    @torch.no_grad()
    def __call__(self, images):
        n = len(images)
        random = torch.rand(n, 5, generator=self.generator)
        angle = (random[:, 0] * 2 - 1) * math.radians(8) * self.strength
        scale = 1 + (random[:, 1] * 2 - 1) * 0.05 * self.strength
        flip = torch.where(random[:, 2] < 0.5, -1.0, 1.0)
        # affine_grid maps output coordinates to input coordinates.
        cosine, sine = angle.cos() / scale, angle.sin() / scale
        theta = torch.zeros(n, 2, 3)
        theta[:, 0, 0] = cosine * flip
        theta[:, 0, 1] = -sine
        theta[:, 1, 0] = sine * flip
        theta[:, 1, 1] = cosine
        # Normalized coordinates span [-1, 1]: 0.12 is 6% of image width.
        theta[:, :, 2] = (random[:, 3:5] * 2 - 1) * 0.12 * self.strength
        theta = theta.to(device=images.device, dtype=images.dtype)
        grid = F.affine_grid(theta, images.shape, align_corners=False)
        return F.grid_sample(images, grid, mode='bilinear',
                             padding_mode='zeros', align_corners=False)
