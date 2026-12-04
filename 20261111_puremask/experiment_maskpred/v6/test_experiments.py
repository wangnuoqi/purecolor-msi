import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "v5" / "common"))

from uv_residual import UVResidualMLP, sample_instance_references, uv_instance_relation_loss


class V6ExperimentsTest(unittest.TestCase):
    def test_pattern_pixels_share_instance_id_in_addv6(self):
        manifest = ROOT.parents[1] / "data/v1_addv6/generated_full/manifest.csv"
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            row = next(row for row in csv.DictReader(stream) if row["scene_type"] == "pattern")
        with Image.open(manifest.parent / row["instance_ids"]) as image:
            ids = torch.from_numpy(np.asarray(image).copy())
        with Image.open(manifest.parent / row["pattern_mask"]) as image:
            mask = torch.from_numpy(np.asarray(image).copy()) > 0
        self.assertEqual(torch.unique(ids[mask]).numel(), 1)
        self.assertGreater(torch.unique(ids[~mask]).numel(), 1)

    def test_b_uses_same_id_reference_loss_and_multiscale_context(self):
        from exp_b.model import ContextUVRelation
        model = ContextUVRelation(embedding_dim=4, hidden=8)
        self.assertIsInstance(model, UVResidualMLP)
        ids = torch.tensor([[[1, 1, 1, 2], [1, 1, 1, 2], [3, 3, 3, 2]]])
        refs, valid = sample_instance_references(ids)
        uv = torch.randn(1, 2, 3, 4, requires_grad=True)
        result = model(uv, refs, valid)
        loss = uv_instance_relation_loss(result["relation_logits"], refs, ids,
                                         torch.ones_like(ids[:, None], dtype=torch.bool), valid)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(uv.grad.abs().sum()), 0)
        self.assertEqual(model.embedding.center[0].kernel_size, (1, 1))
        self.assertEqual(model.embedding.local[0].kernel_size, (3, 3))
        self.assertFalse(hasattr(model.embedding, "context"))
        self.assertEqual(model.embedding.fuse[0].in_channels, 8)
        for branch in (model.embedding.center, model.embedding.local):
            self.assertGreater(float(branch[0].weight.grad.abs().sum()), 0)

    def test_b_receptive_field_is_exactly_three_by_three(self):
        from exp_b.model import ContextUVRelation
        model = ContextUVRelation(embedding_dim=1, hidden=4)
        for layer in model.embedding.modules():
            if isinstance(layer, torch.nn.Conv2d):
                torch.nn.init.ones_(layer.weight)
                torch.nn.init.zeros_(layer.bias)
        uv = torch.zeros(1, 2, 7, 7)
        uv[0, 0, 3, 2] = 1
        self.assertGreater(float(model.embedding(uv)[0, 0, 3, 3]), 0)
        uv[0, 0, 3, 2] = 0
        uv[0, 0, 3, 1] = 1
        self.assertEqual(float(model.embedding(uv)[0, 0, 3, 3]), 0)

    def test_a_and_b_match_d_except_data_architecture_and_output(self):
        baseline = json.loads((ROOT.parent / "v5/exp_d/config_exp_d.json").read_text())
        a = json.loads((ROOT / "exp_a/config_exp_a.json").read_text())
        b = json.loads((ROOT / "exp_b/config_exp_b.json").read_text())
        variable = {"experiment", "train_csv", "architecture", "output_dir",
                    "d_checkpoint", "validation_csv"}
        for key in set(baseline) - variable:
            self.assertEqual(a[key], baseline[key], key)
            self.assertEqual(b[key], baseline[key], key)
        self.assertEqual(a["train_csv"], b["train_csv"])
        self.assertEqual(a["sampling"], "one_pixel_per_instance_id")
        self.assertEqual(b["sampling"], a["sampling"])
        for config in (a, b):
            self.assertNotIn("d_checkpoint", config)
            self.assertNotIn("validation_csv", config)

    def test_relation_only_startup_never_loads_d(self):
        sys.path.insert(0, str(ROOT.parent / "v5/exp_b"))
        import train_exp_b as trainer

        class SmallDataset(torch.utils.data.Dataset):
            def __init__(self):
                self.rows = [{"sample": str(i), "source_sample": str(i)}
                             for i in range(100)]

            def __len__(self):
                return len(self.rows)

            def __getitem__(self, index):
                raise AssertionError("Zero-epoch startup must not read images")

        from exp_b.model import ARCHITECTURE, ContextUVRelation
        for experiment, model_class, architecture in (
                ("a", UVResidualMLP, trainer.ARCHITECTURE),
                ("b", ContextUVRelation, ARCHITECTURE)):
            config = json.loads((ROOT / f"exp_{experiment}" /
                                 f"config_exp_{experiment}.json").read_text())
            config["epochs"] = 0
            config["train_csv"] = str((ROOT.parents[1] /
                                       "data/v1_addv6/generated_full/manifest.csv").resolve())
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "config.json"
                path.write_text(json.dumps(config))
                args = SimpleNamespace(config=path, output=Path(directory) / "run", device="cpu")
                with patch.object(trainer, "build_dataset", side_effect=lambda *a, **k: SmallDataset()), \
                        patch.object(trainer, "load_v4", side_effect=AssertionError("D loaded")):
                    trainer.run(args, model_class=model_class,
                                expected_architecture=architecture)

    def test_luminance_feature_separates_neutral_black_and_gray(self):
        from common.features import pixel_uv_luminance
        rgb = torch.tensor([[[[0.0, .3]], [[0.0, .3]], [[0.0, .3]]]])
        features = pixel_uv_luminance(rgb, "srgb")
        self.assertEqual(features.shape, (1, 3, 1, 2))
        self.assertTrue(torch.allclose(features[0, :2, 0, 0], features[0, :2, 0, 1]))
        self.assertLess(float(features[0, 2, 0, 0]), float(features[0, 2, 0, 1]))

    def test_c_uses_only_three_by_three_luminance_context_while_d_keeps_two_views(self):
        from exp_c.model import UVLuminanceRelation
        from exp_d.model import ContextUVLuminanceRelation
        c = UVLuminanceRelation(embedding_dim=4, hidden=8)
        d = ContextUVLuminanceRelation(embedding_dim=4, hidden=8)
        c_convs = [layer for layer in c.embedding.modules()
                   if isinstance(layer, torch.nn.Conv2d)]
        self.assertEqual(len(c_convs), 1)
        self.assertEqual(c_convs[0].kernel_size, (3, 3))
        self.assertEqual(c_convs[0].in_channels, 3)
        self.assertEqual(d.embedding.center[0].kernel_size, (1, 1))
        self.assertEqual(d.embedding.local[0].kernel_size, (3, 3))
        self.assertEqual(d.embedding.center[0].in_channels, 3)
        self.assertEqual(d.embedding.local[0].in_channels, 3)
        self.assertFalse(hasattr(d.embedding, "context"))
        ids = torch.tensor([[[1, 1, 2], [1, 2, 2]]])
        refs, valid = sample_instance_references(ids)
        features = torch.randn(1, 3, 2, 3)
        for model in (c, d):
            output = model(features, refs, valid)
            loss = uv_instance_relation_loss(output["relation_logits"], refs, ids,
                                             torch.ones_like(ids[:, None], dtype=torch.bool), valid)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))

    def test_c_d_configs_match_a_b_except_luminance_architecture_and_output(self):
        for base_name, new_name in (("a", "c"), ("b", "d")):
            base = json.loads((ROOT / f"exp_{base_name}" /
                               f"config_exp_{base_name}.json").read_text())
            new = json.loads((ROOT / f"exp_{new_name}" /
                              f"config_exp_{new_name}.json").read_text())
            for key in set(base) - {"experiment", "architecture", "output_dir"}:
                self.assertEqual(new[key], base[key], key)
            self.assertEqual(new["input_features"], "uv_linear_luminance")
            self.assertNotIn("d_checkpoint", new)

    def test_c_d_train_and_infer_use_luminance_features(self):
        from common.features import pixel_uv_luminance
        from exp_c.model import ARCHITECTURE as C_ARCH, UVLuminanceRelation
        from exp_d.model import ARCHITECTURE as D_ARCH, ContextUVLuminanceRelation
        sys.path.insert(0, str(ROOT.parent / "v5/exp_b"))
        sys.path.insert(0, str(ROOT.parent / "v5/exp_d"))
        import train_exp_b as trainer
        import infer_exp_d as infer

        class TinyDataset(torch.utils.data.Dataset):
            def __init__(self):
                self.rows = [{"sample": str(i), "source_sample": str(i)} for i in range(8)]

            def __len__(self):
                return len(self.rows)

            def set_epoch(self, epoch):
                pass

            def __getitem__(self, index):
                rgb = torch.full((3, 4, 4), .3 + index * .01)
                ids = torch.zeros(4, 4, dtype=torch.long)
                ids[:, 2:] = 1
                return {"rgb": rgb, "instance_ids": ids}

        for name, model_class, architecture in (
                ("c", UVLuminanceRelation, C_ARCH),
                ("d", ContextUVLuminanceRelation, D_ARCH)):
            config = json.loads((ROOT / f"exp_{name}" / f"config_exp_{name}.json").read_text())
            config.update(epochs=1, relation_validation_fraction=.5, batch_size=4)
            config["train_csv"] = str((ROOT.parents[1] /
                                       "data/v1_addv6/generated_full/manifest.csv").resolve())
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config_path = root / "config.json"
                config_path.write_text(json.dumps(config))
                args = SimpleNamespace(config=config_path, output=root / "run", device="cpu")
                with patch.object(trainer, "build_dataset", side_effect=lambda *a, **k: TinyDataset()), \
                        patch.object(trainer, "load_v4", side_effect=AssertionError("D loaded")):
                    trainer.run(args, model_class=model_class,
                                expected_architecture=architecture,
                                feature_fn=pixel_uv_luminance)
                self.assertTrue((root / "run/best.pt").is_file())
                input_dir, display_dir = root / "input", root / "jpg"
                input_dir.mkdir(); display_dir.mkdir()
                image = Image.new("RGB", (4, 4), (80, 80, 80))
                image.save(input_dir / "sample.png")
                image.save(display_dir / "sample.jpg")
                infer_args = SimpleNamespace(
                    checkpoint=root / "run/best.pt", input=input_dir,
                    display_dir=display_dir, output=root / "result", device="cpu",
                    chunk=8, same_probability=.5, area_percent=10.,
                    opening_size=1, alpha=.45, limit=None)
                infer.run(infer_args, model_class=model_class,
                          expected_architecture=architecture,
                          expected_experiment=f"exp-{name}", label=f"exp-{name}",
                          feature_fn=pixel_uv_luminance)
                self.assertTrue((root / "result/comparison/sample.png").is_file())


if __name__ == "__main__":
    unittest.main()
