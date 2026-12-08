"""Mandatory safety and compliance tests for data pairing, geometry, masks, and aggregation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ad.data import (
    SampleRecord,
    load_gt_mask,
    load_rgb_image,
    scan_test_split,
    scan_train_good,
)
from ad.evaluate import aggregate_results
from ad.geometry import bilinear_resize_align_corners_false_np, restore_anomaly_map

try:
    import torch
    import timm

    HAS_TORCH_TIMM = True
except ImportError:
    HAS_TORCH_TIMM = False


def _save_png(path: Path, arr: np.ndarray, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode=mode).save(path)


class TestPipelineCompliance(unittest.TestCase):
    def test_1_pairing_same_stem_across_defects_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat = "bottle"
            _save_png(root / cat / "train" / "good" / "000.png", np.zeros((32, 32, 3), dtype=np.uint8), "RGB")
            _save_png(root / cat / "test" / "good" / "000.png", np.zeros((32, 32, 3), dtype=np.uint8), "RGB")

            # Two distinct defect folders sharing identical filenames 000.png and 001.png.
            for defect, val in [("broken_large", 10), ("broken_small", 20)]:
                for stem in ("001", "000"):
                    img = np.full((32, 32, 3), val, dtype=np.uint8)
                    _save_png(root / cat / "test" / defect / f"{stem}.png", img, "RGB")
                    mask = np.zeros((32, 32), dtype=np.uint8)
                    mask[0, 0] = 255
                    _save_png(root / cat / "ground_truth" / defect / f"{stem}_mask.png", mask, "L")

            records = scan_test_split(root, cat)
            self.assertEqual(len(records), 5)
            self.assertEqual(
                [r.sample_id for r in records],
                [
                    ("bottle", "broken_large", "000.png"),
                    ("bottle", "broken_large", "001.png"),
                    ("bottle", "broken_small", "000.png"),
                    ("bottle", "broken_small", "001.png"),
                    ("bottle", "good", "000.png"),
                ],
            )
            for r in records:
                if r.is_defect:
                    self.assertIsNotNone(r.mask_path)
                    self.assertIn(r.defect_type, r.mask_path.parts)
                    self.assertEqual(r.mask_path.name, f"{Path(r.filename).stem}_mask.png")
                else:
                    self.assertIsNone(r.mask_path)

            # Train scanner stays isolated from test/
            train_files = scan_train_good(root, cat)
            self.assertEqual([p.name for p in train_files], ["000.png"])

            # Orphan mask must fail
            orphan = root / cat / "ground_truth" / "broken_small" / "999_mask.png"
            _save_png(orphan, np.full((32, 32), 255, dtype=np.uint8), "L")
            with self.assertRaises(ValueError):
                scan_test_split(root, cat)
            orphan.unlink()

            # Missing mask must fail
            (root / cat / "ground_truth" / "broken_large" / "001_mask.png").unlink()
            with self.assertRaises(ValueError):
                scan_test_split(root, cat)

    def test_2_geometry_no_crop_and_align_corners_false_numeric(self) -> None:
        small = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
        up_np = bilinear_resize_align_corners_false_np(small, (4, 4))
        self.assertEqual(up_np.shape, (4, 4))
        self.assertAlmostEqual(float(up_np[1, 1]), 0.75, places=6)

        up_api = restore_anomaly_map(small, orig_hw=(4, 4), gaussian_sigma_at_input=0.0)
        self.assertEqual(up_api.shape, (4, 4))
        self.assertAlmostEqual(float(up_api[1, 1]), 0.75, places=6)

        # Non-square image (H=120, W=200) with off-center anomaly hotspot catches H/W swaps and crop shifts.
        coarse = np.zeros((15, 25), dtype=np.float32)
        coarse[3, 20] = 10.0  # y_frac ~ 3.5/15 = 0.233, x_frac ~ 20.5/25 = 0.82
        restored = restore_anomaly_map(
            coarse, orig_hw=(120, 200), input_hw=(120, 200), gaussian_sigma_at_input=0.0
        )
        self.assertEqual(restored.shape, (120, 200))
        peak_y, peak_x = np.unravel_index(np.argmax(restored), restored.shape)
        self.assertTrue(22 <= peak_y <= 34, f"Unexpected peak_y={peak_y}")
        self.assertTrue(156 <= peak_x <= 170, f"Unexpected peak_x={peak_x}")

    def test_3_grayscale_rgb_and_mask_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gray_arr = np.full((80, 100), 123, dtype=np.uint8)
            gray_path = root / "gray.png"
            _save_png(gray_path, gray_arr, "L")
            rgb, orig_hw = load_rgb_image(gray_path)
            self.assertEqual(orig_hw, (80, 100))
            self.assertEqual(rgb.mode, "RGB")
            rgb_np = np.asarray(rgb)
            self.assertEqual(rgb_np.shape, (80, 100, 3))
            self.assertTrue(np.array_equal(rgb_np[:, :, 0], gray_arr))

            # Normal sample creates all-zero uint8 mask of orig_hw
            normal_rec = SampleRecord(
                category="grid",
                defect_type="good",
                filename="000.png",
                sample_id=("grid", "good", "000.png"),
                image_path=gray_path,
                mask_path=None,
                is_defect=False,
            )
            zero_mask = load_gt_mask(normal_rec, orig_hw)
            self.assertEqual(zero_mask.shape, (80, 100))
            self.assertEqual(int(zero_mask.sum()), 0)

            # Valid {0, 255} defect mask passes
            valid_mask = np.zeros((80, 100), dtype=np.uint8)
            valid_mask[10:20, 10:20] = 255
            m_path = root / "mask_valid.png"
            _save_png(m_path, valid_mask, "L")
            defect_rec = SampleRecord(
                category="grid",
                defect_type="bent",
                filename="000.png",
                sample_id=("grid", "bent", "000.png"),
                image_path=gray_path,
                mask_path=m_path,
                is_defect=True,
            )
            loaded = load_gt_mask(defect_rec, orig_hw)
            self.assertEqual(loaded.shape, (80, 100))
            self.assertTrue(np.isin(loaded, (0, 255)).all())

            # Grey value 128 must be rejected
            bad_val = valid_mask.copy()
            bad_val[5, 5] = 128
            _save_png(m_path, bad_val, "L")
            with self.assertRaises(ValueError):
                load_gt_mask(defect_rec, orig_hw)

            # All-zero defect mask must be rejected
            _save_png(m_path, np.zeros((80, 100), dtype=np.uint8), "L")
            with self.assertRaises(ValueError):
                load_gt_mask(defect_rec, orig_hw)

            # Wrong shape mask must be rejected
            _save_png(m_path, np.full((80, 99), 255, dtype=np.uint8), "L")
            with self.assertRaises(ValueError):
                load_gt_mask(defect_rec, orig_hw)

    def test_4_aggregator_incomplete_and_unrounded_macro(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_demo"
            eval_dir = run_dir / "eval_per_category"
            eval_dir.mkdir(parents=True)
            expected = ["bottle", "cable", "carpet"]

            for cat, img_auc, pix_auc in [("bottle", 0.90004, 0.95004), ("cable", 0.90004, 0.95004)]:
                (eval_dir / f"eval_{cat}.json").write_text(
                    json.dumps(
                        {
                            "category": cat,
                            "n_images": 10,
                            "n_good": 5,
                            "n_defect": 5,
                            "n_pixels": 1000,
                            "image_auroc": img_auc,
                            "pixel_auroc": pix_auc,
                            "image_auroc_4dp": f"{img_auc:.4f}",
                            "pixel_auroc_4dp": f"{pix_auc:.4f}",
                        }
                    ),
                    encoding="utf-8",
                )

            incomplete = aggregate_results(run_dir, expected, "DemoMethod", "abc")
            self.assertEqual(incomplete["status"], "incomplete")
            self.assertIsNone(incomplete["macro"])
            self.assertEqual(incomplete["missing_categories"], ["carpet"])

            # Add third category so macro checks unrounded precision: (0.90004 + 0.90004 + 0.90004)/3 = 0.90004
            # Wait: test (0.90004 + 0.90004 + 0.90010) / 3 = 0.90006 -> 0.9001, vs rounded avg (0.9000+0.9000+0.9001)/3=0.9000333
            (eval_dir / "eval_carpet.json").write_text(
                json.dumps(
                    {
                        "category": "carpet",
                        "n_images": 10,
                        "n_good": 5,
                        "n_defect": 5,
                        "n_pixels": 1000,
                        "image_auroc": 0.90010,
                        "pixel_auroc": 0.95010,
                        "image_auroc_4dp": "0.9001",
                        "pixel_auroc_4dp": "0.9501",
                    }
                ),
                encoding="utf-8",
            )
            complete = aggregate_results(run_dir, expected, "DemoMethod", "abc")
            self.assertEqual(complete["status"], "complete")
            self.assertEqual(complete["missing_categories"], [])
            self.assertAlmostEqual(complete["macro"]["image_auroc"], 0.90006, places=10)
            self.assertEqual(complete["macro"]["image_auroc_4dp"], "0.9001")
            self.assertAlmostEqual(complete["macro"]["pixel_auroc"], 0.95006, places=10)
            self.assertEqual(complete["macro"]["pixel_auroc_4dp"], "0.9501")

    @unittest.skipUnless(HAS_TORCH_TIMM, "torch and timm required for model smoke unit test")
    def test_5_models_frozen_backbone_and_forward_backward(self) -> None:
        from ad.models import build_model, count_parameters

        cfgs = [
            {
                "data": {"img_size": 112},
                "model": {
                    "arch": "dinomaly",
                    "encoder_name": "vit_small_patch14_reg4_dinov2.lvd142m",
                    "pretrained": False,
                    "bottleneck_dropout": 0.2,
                    "attention_type": "linear",
                    "loss_type": "hard_cosine",
                },
            },
            {
                "data": {"img_size": 128},
                "model": {"arch": "rd4ad", "encoder_name": "wide_resnet50_2", "pretrained": False},
            },
            {
                "data": {"img_size": 128},
                "model": {"arch": "simplenet", "encoder_name": "wide_resnet50_2", "pretrained": False},
            },
        ]
        for cfg in cfgs:
            model = build_model(cfg)
            counts = count_parameters(model)
            self.assertGreater(counts["trainable_params"], 0)
            self.assertGreater(counts["frozen_params"], 0)
            model.train()
            if hasattr(model, "encoder"):
                self.assertFalse(model.encoder.training)
            elif hasattr(model, "teacher"):
                self.assertFalse(model.teacher.training)
            elif hasattr(model, "backbone"):
                self.assertFalse(model.backbone.training)

            sz = cfg["data"]["img_size"]
            x = torch.randn(2, 3, sz, sz)
            if cfg["model"]["arch"] == "dinomaly":
                from ad.train import make_stable_adamw

                opt = make_stable_adamw([p for p in model.parameters() if p.requires_grad])
                loss = model.compute_loss(x, step=10)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                opt.step()
                for p in model.parameters():
                    if p.requires_grad:
                        self.assertTrue(torch.isfinite(p).all())
                opt.zero_grad(set_to_none=True)
            else:
                loss = model.compute_loss(x, step=10)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
            model.eval()
            amap = model.predict_anomaly_map(x)
            self.assertEqual(amap.ndim, 3)
            self.assertEqual(amap.shape[0], 2)
            self.assertTrue(torch.isfinite(amap).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
