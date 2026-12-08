from __future__ import annotations

import torch


def rgb_to_ycbcr(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    red, green, blue = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * red + 0.587 * green + 0.114 * blue
    cb = (blue - y) * 0.564 + 0.5
    cr = (red - y) * 0.713 + 0.5
    return y, cb, cr


def ycbcr_to_rgb(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
    red = y + 1.403 * (cr - 0.5)
    green = y - 0.344 * (cb - 0.5) - 0.714 * (cr - 0.5)
    blue = y + 1.773 * (cb - 0.5)
    return torch.cat((red, green, blue), dim=1).clamp(0.0, 1.0)
