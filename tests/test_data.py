from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from cmi_fuse.data import FusionPairDataset, deterministic_train_val_split


class FusionDataTest(unittest.TestCase):
    def test_evaluation_view_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ir_dir = root / "ir"
            vis_dir = root / "vi"
            ir_dir.mkdir()
            vis_dir.mkdir()
            gray = np.arange(24 * 28, dtype=np.uint16).reshape(24, 28).astype(np.uint8)
            rgb = np.stack((gray, np.flipud(gray), np.fliplr(gray)), axis=-1)
            Image.fromarray(gray, mode="L").save(ir_dir / "000.png")
            Image.fromarray(rgb, mode="RGB").save(vis_dir / "000.png")

            dataset = FusionPairDataset(
                ir_dir,
                vis_dir,
                training=False,
                crop_size=16,
                horizontal_flip=True,
            )
            random.seed(1)
            first = dataset[0]
            random.seed(2)
            second = dataset[0]
            self.assertTrue(first[0].equal(second[0]))
            self.assertTrue(first[1].equal(second[1]))

    def test_validation_split_uses_center_crop(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ir_dir = root / "ir"
            vis_dir = root / "vi"
            ir_dir.mkdir()
            vis_dir.mkdir()
            for index in range(10):
                gray = ((np.arange(24 * 28, dtype=np.uint16).reshape(24, 28) + index) % 256).astype(
                    np.uint8
                )
                rgb = np.stack((gray, np.flipud(gray), np.fliplr(gray)), axis=-1)
                Image.fromarray(gray, mode="L").save(ir_dir / f"{index:03d}.png")
                Image.fromarray(rgb, mode="RGB").save(vis_dir / f"{index:03d}.png")

            dataset = FusionPairDataset(ir_dir, vis_dir, training=True, crop_size=16)
            train, validation = deterministic_train_val_split(dataset, 0.2, seed=11)
            self.assertTrue(train.dataset.training)
            self.assertFalse(validation.dataset.training)
            first = validation[0]
            second = validation[0]
            self.assertEqual(tuple(first[0].shape), (3, 16, 16))
            self.assertTrue(first[0].equal(second[0]))
            self.assertTrue(first[1].equal(second[1]))


if __name__ == "__main__":
    unittest.main()
