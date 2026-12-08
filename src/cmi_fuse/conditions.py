from __future__ import annotations

import torch


CONDITION_NAMES = ("clean", "vis_gamma", "vis_noise", "ir_gain", "ir_noise")


def apply_training_condition(
    visible_y: torch.Tensor,
    infrared: torch.Tensor,
    probability: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize asymmetric sensor-degradation views for counterfactual policy learning."""
    if probability <= 0.0:
        condition = torch.zeros(visible_y.shape[0], dtype=torch.long, device=visible_y.device)
        return visible_y, infrared, condition

    batch = visible_y.shape[0]
    apply = torch.rand(batch, device=visible_y.device) < float(probability)
    sampled = torch.randint(1, len(CONDITION_NAMES), (batch,), device=visible_y.device)
    condition = torch.where(apply, sampled, torch.zeros_like(sampled))

    visible_out = visible_y.clone()
    infrared_out = infrared.clone()

    for index in range(batch):
        code = int(condition[index].item())
        if code == 1:
            gamma = visible_y.new_empty(()).uniform_(0.55, 1.8)
            contrast = visible_y.new_empty(()).uniform_(0.75, 1.25)
            transformed = visible_out[index : index + 1].clamp_min(1e-4).pow(gamma)
            mean = transformed.mean(dim=(-2, -1), keepdim=True)
            visible_out[index : index + 1] = ((transformed - mean) * contrast + mean).clamp(
                0.0, 1.0
            )
        elif code == 2:
            sigma = visible_y.new_empty(()).uniform_(0.01, 0.06)
            visible_out[index : index + 1] = (
                visible_out[index : index + 1]
                + sigma * torch.randn_like(visible_out[index : index + 1])
            ).clamp(0.0, 1.0)
        elif code == 3:
            gain = infrared.new_empty(()).uniform_(0.7, 1.3)
            offset = infrared.new_empty(()).uniform_(-0.08, 0.08)
            infrared_out[index : index + 1] = (
                gain * infrared_out[index : index + 1] + offset
            ).clamp(0.0, 1.0)
        elif code == 4:
            sigma = infrared.new_empty(()).uniform_(0.01, 0.06)
            infrared_out[index : index + 1] = (
                infrared_out[index : index + 1]
                + sigma * torch.randn_like(infrared_out[index : index + 1])
            ).clamp(0.0, 1.0)
    return visible_out, infrared_out, condition
