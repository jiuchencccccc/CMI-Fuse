from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .color import rgb_to_ycbcr, ycbcr_to_rgb
from .data import FusionPairDataset
from .model import CMIFuse


def save_rgb(tensor: torch.Tensor, path: Path) -> None:
    array = tensor.detach().cpu().clamp(0.0, 1.0)[0].permute(1, 2, 0).numpy()
    Image.fromarray(np.round(array * 255.0).astype(np.uint8), mode="RGB").save(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fuse paired IR/VIS images with CMI-Fuse")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ir-dir", type=Path, required=True)
    parser.add_argument("--vis-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--intervention-strength", type=float, default=0.05)
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = CMIFuse(**state["model_config"]).to(device)
    model.load_state_dict(state["model"], strict=True)
    if args.intervention_strength is not None:
        model.set_intervention_strength(args.intervention_strength)
    model.eval()

    dataset = FusionPairDataset(
        args.ir_dir, args.vis_dir, training=False, crop_size=-1, horizontal_flip=False
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for visible_rgb, infrared, names in loader:
            visible_rgb = visible_rgb.to(device)
            infrared = infrared.to(device)
            visible_y, cb, cr = rgb_to_ycbcr(visible_rgb)
            fused_y = model(visible_y, infrared)
            fused_rgb = ycbcr_to_rgb(fused_y, cb, cr)
            save_rgb(fused_rgb, args.output_dir / names[0])


if __name__ == "__main__":
    main()
