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
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .color import rgb_to_ycbcr
from .conditions import apply_training_condition
from .data import FusionPairDataset, deterministic_train_val_split
from .losses import FusionLoss
from .model import CMIFuse


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def policy_parameters(model: CMIFuse) -> list[torch.nn.Parameter]:
    """Freeze the fusion backbone and return only the 17,023 counterfactual policy parameters."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    selected: list[torch.nn.Parameter] = []
    for stage in model.decoder.stages:
        router = stage.router
        for module in (
            router.effect_source,
            router.effect_target,
            router.effect_context,
            router.harm_context,
            router.condition_head,
        ):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
                selected.append(parameter)
        router.effect_bias.requires_grad_(True)
        selected.append(router.effect_bias)
        router.harm_threshold.requires_grad_(True)
        selected.append(router.harm_threshold)
        router.intervention_logit.requires_grad_(False)
    return selected


def rank_correlation(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    first_rank = first.argsort(dim=-1).argsort(dim=-1).to(torch.float32)
    second_rank = second.argsort(dim=-1).argsort(dim=-1).to(torch.float32)
    first_rank -= first_rank.mean(dim=-1, keepdim=True)
    second_rank -= second_rank.mean(dim=-1, keepdim=True)
    denominator = first_rank.square().sum(dim=-1).sqrt() * second_rank.square().sum(dim=-1).sqrt()
    return (first_rank * second_rank).sum(dim=-1) / denominator.clamp_min(1e-8)


def counterfactual_policy_loss(
    prediction: torch.Tensor,
    harm_logit: torch.Tensor,
    effects: torch.Tensor,
    condition_logits: torch.Tensor,
    condition_target: torch.Tensor,
    harm_weight: float = 0.5,
    condition_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Supervise route utility regression, conservative harm classification, and condition regime."""
    scale = effects.detach().abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
    target = (effects.detach() / scale).clamp(-5.0, 5.0)
    regression = F.smooth_l1_loss(prediction, target)

    # Conservative clean-reference supervision: flag harm only on degraded views (c > 0).
    harmful = ((effects.detach() < -1e-4) & (condition_target[:, None] > 0)).to(prediction.dtype)
    positive = harmful.sum().clamp_min(1.0)
    negative = (1.0 - harmful).sum().clamp_min(1.0)
    pos_weight = (negative / positive).clamp(1.0, 20.0)
    harm_bce = F.binary_cross_entropy_with_logits(harm_logit, harmful, pos_weight=pos_weight)

    condition_ce = F.cross_entropy(condition_logits, condition_target)
    total = regression + harm_weight * harm_bce + condition_weight * condition_ce
    return total, {
        "effect_regression": regression.detach(),
        "harm_bce": harm_bce.detach(),
        "condition_ce": condition_ce.detach(),
        "spearman": rank_correlation(target, prediction.detach()).mean(),
    }


def paired_condition_inputs(
    visible_rgb: torch.Tensor,
    infrared: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    visible_rgb = visible_rgb.to(device, non_blocking=True)
    infrared = infrared.to(device, non_blocking=True)
    visible_y, _, _ = rgb_to_ycbcr(visible_rgb)
    perturbed_y, perturbed_ir, condition = apply_training_condition(
        visible_y, infrared, probability=1.0
    )
    return (
        torch.cat((visible_y, perturbed_y), dim=0),
        torch.cat((infrared, perturbed_ir), dim=0),
        torch.cat((visible_y, visible_y), dim=0),
        torch.cat((infrared, infrared), dim=0),
        torch.cat((torch.zeros_like(condition), condition), dim=0),
    )


def train_epoch(
    model: CMIFuse,
    loader: DataLoader,
    criterion: FusionLoss,
    optimizer: torch.optim.Optimizer,
    trainable_params: list[torch.nn.Parameter],
    device: torch.device,
    intervention_strength: float,
    intervention_weight: float,
    grad_clip: float,
    global_step: int,
) -> tuple[dict[str, float], int]:
    model.eval()
    totals: defaultdict[str, float] = defaultdict(float)
    count = 0
    total_nodes = 2 * model.node_count_per_modality
    cases = len(model.decoder.stages) * total_nodes

    for visible_rgb, infrared, _ in loader:
        model.set_intervention_enabled(False)
        model_y, model_ir, target_y, target_ir, condition_target = paired_condition_inputs(
            visible_rgb, infrared, device
        )
        stage_index, target_index = divmod(global_step % cases, total_nodes)
        full, deleted, diagnostics, sources = model.forward_edge_counterfactual(
            model_y,
            model_ir,
            stage_index=stage_index,
            target_index=target_index,
        )
        with torch.no_grad():
            full_loss = criterion.per_sample(full, target_ir, target_y)["total"]
            deleted_loss = torch.stack(
                [criterion.per_sample(output, target_ir, target_y)["total"] for output in deleted],
                dim=-1,
            )
            effects = deleted_loss - full_loss[:, None]

        trace = diagnostics["traces"][stage_index]
        source_list = list(sources)
        prediction = trace["predicted_effect"][: full.shape[0], target_index, source_list]
        harm_logit = trace["harm_logit"][: full.shape[0], target_index, source_list]
        condition_logits = trace["condition_logits"][: full.shape[0]]

        sup_loss, logs = counterfactual_policy_loss(
            prediction,
            harm_logit,
            effects,
            condition_logits=condition_logits,
            condition_target=condition_target,
        )

        # Intervention-consistent risk under deployed null-route redirection.
        model.set_intervention_enabled(True)
        model.set_intervention_strength(intervention_strength)
        intervened = model(model_y, model_ir)
        interv_risk = criterion.per_sample(intervened, target_ir, target_y)["total"].mean()

        loss = sup_loss + intervention_weight * interv_risk
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
        optimizer.step()

        batch_size = full.shape[0]
        count += batch_size
        totals["loss"] += float(loss.detach()) * batch_size
        totals["interv_risk"] += float(interv_risk.detach()) * batch_size
        for name, value in logs.items():
            totals[name] += float(value.detach()) * batch_size
        global_step += 1

    return {name: value / max(1, count) for name, value in totals.items()}, global_step


@torch.no_grad()
def validate_policy(
    model: CMIFuse,
    loader: DataLoader,
    criterion: FusionLoss,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    model.eval()
    model.set_intervention_enabled(False)
    totals: defaultdict[str, float] = defaultdict(float)
    count = 0
    total_nodes = 2 * model.node_count_per_modality
    seed_everything(seed + 991)

    for visible_rgb, infrared, _ in loader:
        model_y, model_ir, target_y, target_ir, condition_target = paired_condition_inputs(
            visible_rgb, infrared, device
        )
        for stage_index in range(len(model.decoder.stages)):
            for target_index in range(total_nodes):
                full, deleted, diagnostics, sources = model.forward_edge_counterfactual(
                    model_y,
                    model_ir,
                    stage_index=stage_index,
                    target_index=target_index,
                )
                full_loss = criterion.per_sample(full, target_ir, target_y)["total"]
                deleted_loss = torch.stack(
                    [
                        criterion.per_sample(output, target_ir, target_y)["total"]
                        for output in deleted
                    ],
                    dim=-1,
                )
                effects = deleted_loss - full_loss[:, None]
                trace = diagnostics["traces"][stage_index]
                source_list = list(sources)
                prediction = trace["predicted_effect"][: full.shape[0], target_index, source_list]
                harm_logit = trace["harm_logit"][: full.shape[0], target_index, source_list]
                condition_logits = trace["condition_logits"][: full.shape[0]]

                loss, logs = counterfactual_policy_loss(
                    prediction,
                    harm_logit,
                    effects,
                    condition_logits=condition_logits,
                    condition_target=condition_target,
                )
                batch_size = full.shape[0]
                count += batch_size
                totals["loss"] += float(loss) * batch_size
                for name, value in logs.items():
                    totals[name] += float(value) * batch_size

    return {name: value / max(1, count) for name, value in totals.items()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 2: Train the CMI-Fuse counterfactual policy")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--max-train-samples", type=int, default=512)
    parser.add_argument("--max-val-samples", type=int, default=16)
    parser.add_argument("--intervention-strength", type=float, default=0.05)
    parser.add_argument("--intervention-weight", type=float, default=0.5)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--device", default="cuda:0")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    source = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = dict(source["model_config"])
    config["router_mode"] = "cmi"
    model = CMIFuse(**config).to(device)
    incompatible = model.load_state_dict(source["model"], strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected source parameters: {incompatible.unexpected_keys}")
    allowed = (
        "effect_source",
        "effect_target",
        "effect_context",
        "harm_context",
        "condition_head",
        "effect_bias",
        "harm_threshold",
        "intervention_logit",
    )
    if any(not any(token in key for token in allowed) for key in incompatible.missing_keys):
        raise RuntimeError(f"Unexpected missing parameters: {incompatible.missing_keys}")

    trainable_params = policy_parameters(model)
    source_config = source.get("run_config", {})
    dataset = FusionPairDataset(
        args.dataset_root / "train" / "ir",
        args.dataset_root / "train" / "vi",
        training=True,
        crop_size=args.crop_size,
    )
    train_dataset, val_dataset = deterministic_train_val_split(
        dataset,
        val_fraction=float(source_config.get("val_fraction", 0.1)),
        seed=int(source_config.get("seed", args.seed)),
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=max(0, args.num_workers // 2),
        pin_memory=device.type == "cuda",
    )
    criterion = FusionLoss(
        edge_weight=float(source_config.get("edge_weight", 10.0)),
        ssim_weight=float(source_config.get("ssim_weight", 0.5)),
    ).to(device)
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05
    )

    args.save_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.save_dir / "history.jsonl"
    best_val = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_metrics, global_step = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            trainable_params,
            device,
            intervention_strength=args.intervention_strength,
            intervention_weight=args.intervention_weight,
            grad_clip=args.grad_clip,
            global_step=global_step,
        )
        val_metrics = validate_policy(model, val_loader, criterion, device, args.seed)
        scheduler.step()

        model.set_intervention_enabled(True)
        model.set_intervention_strength(args.intervention_strength)

        record = {
            "epoch": epoch,
            "seconds": round(time.time() - start, 3),
            "lr": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "val": val_metrics,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "model_config": model.model_config(),
            "intervention_strength": args.intervention_strength,
        }
        torch.save(state, args.save_dir / "last.pt")
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(state, args.save_dir / "best.pt")


if __name__ == "__main__":
    main()
