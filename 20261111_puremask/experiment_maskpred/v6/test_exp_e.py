import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "v5" / "common"))


class ExpETest(unittest.TestCase):
    def test_v3_filter_matches_training_bilateral_parameters(self):
        import cv2
        from exp_e.prepare_v3_input import FILTER, bilateral_filter_rgb

        rgb = np.arange(8 * 9 * 3, dtype=np.uint8).reshape(8, 9, 3)
        expected = cv2.bilateralFilter(rgb, 7, 40, 5)

        np.testing.assert_array_equal(bilateral_filter_rgb(rgb), expected)
        self.assertEqual(FILTER, {"d": 7, "sigma_color": 40, "sigma_space": 5})

    def test_gray_otsu_regions_cover_pixels_and_split_a_gray_edge(self):
        from exp_e.regions import gray_otsu_regions

        rgb = np.zeros((24, 32, 3), dtype=np.uint8)
        rgb[:, :16] = 35
        rgb[:, 16:] = 210
        labels, threshold = gray_otsu_regions(rgb)

        self.assertEqual(labels.shape, rgb.shape[:2])
        self.assertTrue(np.all(labels > 0))
        self.assertGreaterEqual(np.unique(labels).size, 2)
        self.assertGreaterEqual(threshold, 0)

    def test_training_model_is_exp_b_and_uses_original_id_relation_loss(self):
        from exp_b.model import ContextUVRelation
        from exp_e.model import RegionContextUVRelation
        from uv_residual import sample_instance_references, uv_instance_relation_loss

        model = RegionContextUVRelation(embedding_dim=4, hidden=8)
        self.assertIs(model.__class__, ContextUVRelation)
        baseline = ContextUVRelation(embedding_dim=4, hidden=8)
        self.assertEqual(model.state_dict().keys(), baseline.state_dict().keys())
        ids = torch.zeros((1, 8, 8), dtype=torch.long)
        ids[:, :, 4:] = 20
        features = torch.rand((1, 2, 8, 8), requires_grad=True)

        refs, ref_valid = sample_instance_references(ids)
        output = model(features, refs, ref_valid)
        loss = uv_instance_relation_loss(
            output["relation_logits"], output["reference_indices"], ids,
            torch.ones_like(ids[:, None], dtype=torch.bool), output["reference_valid"])
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.embedding.local[0].weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.pair[0].weight.grad.abs().sum()), 0)

    def test_training_manifest_changes_only_image_path_and_preserves_gt_paths(self):
        import csv
        from exp_e.prepare_manifest import create_filtered_manifest

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ids.png").touch()
            (root / "mask.png").touch()
            filtered = root / "bilateral"
            filtered.mkdir()
            (filtered / "sample.png").touch()
            source = root / "source.csv"
            source.write_text(
                "sample,split,image_norm_srgb,mask,instance_ids,source_sample\n"
                "sample,train,images/sample.png,mask.png,ids.png,source\n")
            output = root / "train_manifest.csv"

            create_filtered_manifest(source, filtered, output)

            with output.open(newline="", encoding="utf-8-sig") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(Path(row["image_norm_srgb"]), filtered / "sample.png")
            self.assertEqual(Path(row["instance_ids"]), root / "ids.png")
            self.assertEqual(Path(row["mask"]), root / "mask.png")

    def test_concurrent_manifest_preparation_uses_independent_temporary_files(self):
        import exp_e.prepare_manifest as prepare_manifest

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ids.png").touch()
            (root / "mask.png").touch()
            filtered = root / "bilateral"
            filtered.mkdir()
            (filtered / "sample.png").touch()
            source = root / "source.csv"
            source.write_text(
                "sample,split,image_norm_srgb,mask,instance_ids,source_sample\n"
                "sample,train,images/sample.png,mask.png,ids.png,source\n")
            output = root / "train_manifest.csv"
            barrier = threading.Barrier(2)
            original_create = prepare_manifest.create_filtered_manifest

            def synchronized_create(*args):
                return original_create(*args)

            def worker():
                barrier.wait(timeout=5)
                return prepare_manifest.ensure_filtered_manifest(source, filtered, output)

            with patch.object(prepare_manifest, "create_filtered_manifest",
                              wraps=synchronized_create) as create:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(worker) for _ in range(2)]
                    results = [future.result() for future in futures]
                    self.assertEqual(sorted(results), [(1, False), (1, True)])
                self.assertEqual(create.call_count, 1)

    def test_inference_groups_candidate_regions_without_leaving_pixels_unassigned(self):
        from exp_e.infer_exp_e import region_groups
        from exp_e.model import RegionContextUVRelation
        from exp_e.regions import gray_otsu_regions
        from uv_residual import pixel_uv

        rgb = np.zeros((24, 32, 3), dtype=np.uint8)
        rgb[:, :16] = 40
        rgb[:, 16:] = 210
        proposals, _ = gray_otsu_regions(rgb)
        model = RegionContextUVRelation(embedding_dim=4, hidden=8).eval()
        features = pixel_uv(torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255)
        groups, _, _ = region_groups(model, features, proposals, chunk=8, threshold=.5)

        self.assertEqual(groups.shape, proposals.shape)
        self.assertTrue(np.all(groups > 0))
        region_group_sets = [set(np.unique(groups[proposals == proposal]))
                             for proposal in np.unique(proposals)]
        for index, group_set in enumerate(region_group_sets):
            for other_set in region_group_sets[index + 1:]:
                self.assertTrue(group_set.isdisjoint(other_set))

    def test_region_grouping_does_not_transitively_merge_a_dissimilar_pair(self):
        from exp_e.infer_exp_e import complete_link_groups

        probabilities = np.array([
            [1.0, .9, .1],
            [.9, 1.0, .9],
            [.1, .9, 1.0],
        ], dtype=np.float32)

        groups = complete_link_groups(probabilities, threshold=.5)

        self.assertNotEqual(groups[0], groups[2])
        self.assertEqual(groups[0], groups[1])

    def test_area_threshold_applies_to_each_connected_piece(self):
        from exp_e.infer_exp_e import select_large_components

        groups = np.zeros((10, 10), dtype=np.int32)
        groups[:2, :3] = 1
        groups[8:, 7:] = 1
        groups[3:6, 3:7] = 2

        selected = select_large_components(groups, minimum_area=.1, opening_size=1)

        self.assertEqual(np.count_nonzero(selected), 12)
        self.assertTrue(np.all(selected[groups == 1] == 0))
        self.assertEqual(np.unique(selected[groups == 2]).size, 1)
        self.assertGreater(int(selected[4, 4]), 0)

    def test_five_by_five_opening_removes_thin_bridge_before_final_area_check(self):
        from exp_e.infer_exp_e import select_large_components

        groups = np.zeros((24, 24), dtype=np.int32)
        groups[3:12, 2:11] = 1
        groups[3:12, 13:22] = 1
        groups[7, 11:13] = 1

        selected = select_large_components(groups, minimum_area=.1, opening_size=5)

        self.assertEqual(int(selected[7, 11]), 0)
        self.assertEqual(int(selected[7, 12]), 0)
        self.assertGreater(int(selected[7, 6]), 0)
        self.assertGreater(int(selected[7, 17]), 0)
        self.assertNotEqual(int(selected[7, 6]), int(selected[7, 17]))


if __name__ == "__main__":
    unittest.main()
