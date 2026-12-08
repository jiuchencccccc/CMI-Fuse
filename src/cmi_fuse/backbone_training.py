from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.utils.data import DataLoader

from .color import rgb_to_ycbcr
from .conditions import apply_training_condition
from .data import FusionPairDataset, deterministic_train_val_split
from .losses import FusionLoss
from .model import CMIFuse, parse_int_tuple


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def run_epoch(
    model: CMIFuse,
    loader: DataLoader,
    criterion: FusionLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    grad_clip: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: defaultdict[str, float] = defaultdict(float)
    sample_count = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for visible_rgb, infrared, _ in loader:
            visible_rgb = visible_rgb.to(device, non_blocking=True)
            infrared = infrared.to(device, non_blocking=True)
            visible_y, _, _ = rgb_to_ycbcr(visible_rgb)

            if training:
                conditioned_y, conditioned_ir, _ = apply_training_condition(
                    visible_y, infrared, probability=1.0
                )
                model_visible_y = torch.cat((visible_y, conditioned_y), dim=0)
                model_infrared = torch.cat((infrared, conditioned_ir), dim=0)
                target_visible_y = torch.cat((visible_y, visible_y), dim=0)
                target_infrared = torch.cat((infrared, infrared), dim=0)
            else:
                model_visible_y = visible_y
                model_infrared = infrared
                target_visible_y = visible_y
                target_infrared = infrared

            fused = model(model_visible_y, model_infrared)
            values = criterion.per_sample(fused, target_infrared, target_visible_y)
            loss = values["total"].mean()

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            batch_size = fused.shape[0]
            sample_count += batch_size
            totals["loss"] += float(loss.detach()) * batch_size
            for name, value in values.items():
                totals[name] += float(value.detach().mean()) * batch_size

    return {name: value / max(1, sample_count) for name, value in totals.items()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 1: Train the CMI-Fuse multi-scale backbone")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--edge-weight", type=float, default=10.0)
    parser.add_argument("--ssim-weight", type=float, default=0.5)
    parser.add_argument("--channels", default="128,256,384,512")
    parser.add_argument("--reduce-scale", type=int, default=32)
    parser.add_argument("--dilations", default="4,8,16")
    parser.add_argument("--route-dim", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    seed_everything(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    full_dataset = FusionPairDataset(
        args.dataset_root / "train" / "ir",
        args.dataset_root / "train" / "vi",
        training=True,
        crop_size=args.crop_size,
    )
    train_dataset, val_dataset = deterministic_train_val_split(
        full_dataset, val_fraction=args.val_fraction, seed=args.seed
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(0, args.num_workers // 2),
        pin_memory=device.type == "cuda",
    )

    model = CMIFuse(
        channels=parse_int_tuple(args.channels),
        reduce_scale=args.reduce_scale,
        dilations=parse_int_tuple(args.dilations),
        router_mode="attention",
        route_dim=args.route_dim,
    ).to(device)
    criterion = FusionLoss(
        edge_weight=args.edge_weight,
        ssim_weight=args.ssim_weight,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05
    )

    run_config = {
        "edge_weight": args.edge_weight,
        "ssim_weight": args.ssim_weight,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
    }
    best_val = float("inf")
    history_path = args.save_dir / "history.jsonl"

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer, args.grad_clip
        )
        val_metrics = run_epoch(model, val_loader, criterion, device, None, args.grad_clip)
        scheduler.step()

        record = {
            "epoch": epoch,
            "seconds": round(time.time() - start, 3),
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

        state = {
            "epoch": epoch,
            "best_val": min(best_val, val_metrics["loss"]),
            "model": model.state_dict(),
            "model_config": model.model_config(),
            "run_config": run_config,
        }
        torch.save(state, args.save_dir / "last.pt")
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(state, args.save_dir / "best.pt")


if __name__ == "__main__":
    main()
