from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FusionLoss(nn.Module):
    """Self-calibrated infrared-visible fusion risk combining intensity, edge, and SSIM terms."""

    def __init__(
        self,
        edge_weight: float = 10.0,
        ssim_weight: float = 0.5,
        window_size: int = 11,
    ) -> None:
        super().__init__()
        if window_size % 2 == 0:
            raise ValueError("window_size must be odd")
        self.edge_weight = float(edge_weight)
        self.ssim_weight = float(ssim_weight)
        self.window_size = int(window_size)

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
        self.register_buffer("ssim_window", self._gaussian_window(window_size))

    @staticmethod
    def _gaussian_window(window_size: int, sigma: float = 1.5) -> torch.Tensor:
        center = window_size // 2
        values = [
            math.exp(-((index - center) ** 2) / (2.0 * sigma**2)) for index in range(window_size)
        ]
        kernel = torch.tensor(values, dtype=torch.float32)
        kernel = kernel / kernel.sum()
        return (kernel[:, None] @ kernel[None, :])[None, None]

    @staticmethod
    def _resize(source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if source.shape[-2:] == reference.shape[-2:]:
            return source
        return F.interpolate(
            source, size=reference.shape[-2:], mode="bilinear", align_corners=False
        )

    def _gradient(self, image: torch.Tensor) -> torch.Tensor:
        kernel_x = self.sobel_x.to(dtype=image.dtype)
        kernel_y = self.sobel_y.to(dtype=image.dtype)
        grad_x = F.conv2d(image, kernel_x, padding=1)
        grad_y = F.conv2d(image, kernel_y, padding=1)
        return (grad_x.square() + grad_y.square() + 1e-12).sqrt()

    def _ssim_per_sample(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        window = self.ssim_window.to(dtype=first.dtype)
        padding = self.window_size // 2
        mean_first = F.conv2d(first, window, padding=padding)
        mean_second = F.conv2d(second, window, padding=padding)
        mean_first_sq = mean_first.square()
        mean_second_sq = mean_second.square()
        mean_cross = mean_first * mean_second

        var_first = F.conv2d(first.square(), window, padding=padding) - mean_first_sq
        var_second = F.conv2d(second.square(), window, padding=padding) - mean_second_sq
        covariance = F.conv2d(first * second, window, padding=padding) - mean_cross
        c1 = 0.01**2
        c2 = 0.03**2
        score = ((2.0 * mean_cross + c1) * (2.0 * covariance + c2)) / (
            (mean_first_sq + mean_second_sq + c1) * (var_first + var_second + c2) + 1e-12
        )
        return score.mean(dim=(1, 2, 3))

    def per_sample(
        self,
        fused: torch.Tensor,
        infrared: torch.Tensor,
        visible_y: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        infrared = self._resize(infrared, fused)
        visible_y = self._resize(visible_y, fused)

        intensity_target = 0.5 * (infrared + visible_y)
        intensity = (fused - intensity_target).square().mean(dim=(1, 2, 3))
        edge_target = torch.maximum(self._gradient(infrared), self._gradient(visible_y))
        edge = (self._gradient(fused) - edge_target).abs().mean(dim=(1, 2, 3))
        ssim = (1.0 - self._ssim_per_sample(fused, infrared)) + (
            1.0 - self._ssim_per_sample(fused, visible_y)
        )
        total = intensity + self.edge_weight * edge + self.ssim_weight * ssim
        return {
            "intensity": intensity,
            "edge": edge,
            "ssim": ssim,
            "total": total,
        }

    def forward(
        self,
        fused: torch.Tensor,
        infrared: torch.Tensor,
        visible_y: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        values = self.per_sample(fused, infrared, visible_y)
        loss = values["total"].mean()
        logs = {name: float(value.detach().mean().item()) for name, value in values.items()}
        return loss, logs
