from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, Subset


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def pair_images(ir_dir: Path, vis_dir: Path) -> list[tuple[Path, Path, str]]:
    ir_paths = list_images(ir_dir)
    vis_paths = list_images(vis_dir)
    visible_by_stem = {path.stem: path for path in vis_paths}
    pairs = [
        (ir, visible_by_stem[ir.stem], ir.name) for ir in ir_paths if ir.stem in visible_by_stem
    ]
    if not pairs and len(ir_paths) == len(vis_paths):
        pairs = [(ir, vis, ir.name) for ir, vis in zip(ir_paths, vis_paths)]
    if not pairs:
        raise RuntimeError(f"No paired images found in {ir_dir} and {vis_dir}")
    return pairs


def _to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    if array.ndim == 2:
        array = array[:, :, None]
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


class FusionPairDataset(Dataset):
    def __init__(
        self,
        ir_dir: str | Path,
        vis_dir: str | Path,
        training: bool,
        crop_size: int = 256,
        horizontal_flip: bool = True,
    ) -> None:
        self.ir_dir = Path(ir_dir)
        self.vis_dir = Path(vis_dir)
        self.training = bool(training)
        self.crop_size = int(crop_size)
        self.horizontal_flip = bool(horizontal_flip)
        self.pairs = pair_images(self.ir_dir, self.vis_dir)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        ir_path, vis_path, name = self.pairs[index]
        infrared = _to_tensor(Image.open(ir_path).convert("L"))
        visible = _to_tensor(Image.open(vis_path).convert("RGB"))
        if infrared.shape[-2:] != visible.shape[-2:]:
            infrared = F.interpolate(
                infrared[None], size=visible.shape[-2:], mode="bilinear", align_corners=False
            )[0]

        if self.crop_size > 0:
            height, width = visible.shape[-2:]
            pad_h = max(0, self.crop_size - height)
            pad_w = max(0, self.crop_size - width)
            if pad_h or pad_w:
                visible = F.pad(visible, (0, pad_w, 0, pad_h), mode="reflect")
                infrared = F.pad(infrared, (0, pad_w, 0, pad_h), mode="reflect")
                height, width = visible.shape[-2:]
            if self.training:
                top = random.randint(0, height - self.crop_size)
                left = random.randint(0, width - self.crop_size)
            else:
                top = (height - self.crop_size) // 2
                left = (width - self.crop_size) // 2
            visible = visible[:, top : top + self.crop_size, left : left + self.crop_size]
            infrared = infrared[:, top : top + self.crop_size, left : left + self.crop_size]
            if self.training and self.horizontal_flip and random.random() < 0.5:
                visible = visible.flip(-1)
                infrared = infrared.flip(-1)
        return visible, infrared, name


def deterministic_train_val_split(
    dataset: Dataset,
    val_fraction: float = 0.1,
    seed: int = 3407,
    max_train_samples: int = 0,
    max_val_samples: int = 0,
) -> tuple[Subset, Subset]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(len(dataset), generator=generator).tolist()
    val_count = max(1, int(round(len(order) * val_fraction)))
    val_indices = order[:val_count]
    train_indices = order[val_count:]
    if max_train_samples > 0:
        train_indices = train_indices[:max_train_samples]
    if max_val_samples > 0:
        val_indices = val_indices[:max_val_samples]

    val_dataset = dataset
    if isinstance(dataset, FusionPairDataset):
        val_dataset = FusionPairDataset(
            dataset.ir_dir,
            dataset.vis_dir,
            training=False,
            crop_size=dataset.crop_size,
            horizontal_flip=False,
        )
    return Subset(dataset, train_indices), Subset(val_dataset, val_indices)
