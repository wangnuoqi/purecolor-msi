import ast
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
TXT_SPLIT_INDEX_FILE = ROOT / "dataloaders" / "txt_split_index.py"
TXT_SPLIT_DATASET_FILE = ROOT / "dataloaders" / "txt_split_dataset.py"
MODEL_FACTORY_FILE = ROOT / "models" / "model_factory.py"
EVALUATE_FILE = ROOT / "evaluate.py"


def _load_module_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_function_from_ast(path: Path, function_name: str, namespace: dict):
    source = path.read_text(encoding="utf-8")
    module_ast = ast.parse(source, filename=str(path))
    target = None
    for node in module_ast.body:
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            target = node
            break
    if target is None:
        raise AssertionError(f"{function_name} not found in {path}")
    isolated_module = ast.Module(body=[target], type_ignores=[])
    ast.fix_missing_locations(isolated_module)
    exec(compile(isolated_module, str(path), "exec"), namespace)
    return namespace[function_name]


class TxtSplitIndexTests(unittest.TestCase):
    def test_collects_png_and_npy_records_from_txt_ids(self):
        module = _load_module_from_path("txt_split_index", TXT_SPLIT_INDEX_FILE)

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            txt_path = root / "training.txt"
            rgb_dir = root / "rgb"
            wp_dir = root / "wp"
            rgb_dir.mkdir()
            wp_dir.mkdir()

            txt_path.write_text("sample_a\nsample_b\n", encoding="utf-8")
            (rgb_dir / "sample_a.png").write_bytes(b"a")
            (rgb_dir / "sample_b.png").write_bytes(b"b")
            (wp_dir / "sample_a.npy").write_bytes(b"c")
            (wp_dir / "sample_b.npy").write_bytes(b"d")

            records = module.collect_txt_split_records(txt_path, rgb_dir, wp_dir)

            self.assertEqual([record.sample_id for record in records], ["sample_a", "sample_b"])
            self.assertEqual(records[0].rgb_path.name, "sample_a.png")
            self.assertEqual(records[1].wp_path.name, "sample_b.npy")


class TxtSplitDatasetTests(unittest.TestCase):
    def test_txt_split_dataset_defines_epcc_specific_class(self):
        source = TXT_SPLIT_DATASET_FILE.read_text(encoding="utf-8")
        self.assertIn("class TxtSplitEdgePCCDataset", source)
        self.assertIn("extract_statistical_features(", source)
        self.assertIn("kornia.filters.sobel", source)
        self.assertIn("torch.cat([feature_data, edge_feature_data]", source)


class ModelFactoryMappingTests(unittest.TestCase):
    def test_txt_split_uses_epcc_specific_dataset_class(self):
        resolve_dataset_key = _load_function_from_ast(
            MODEL_FACTORY_FILE,
            "resolve_dataset_key",
            namespace={},
        )

        self.assertEqual(resolve_dataset_key("epcc", "txt_split"), "txt_split_epcc")


class EvaluateSplitTests(unittest.TestCase):
    def test_resolves_val_or_test_txt_for_txt_split_evaluation(self):
        resolve_txt_split_eval_txt = _load_function_from_ast(
            EVALUATE_FILE,
            "resolve_txt_split_eval_txt",
            namespace={},
        )

        args = type("Args", (), {"eval_split": "val", "val_txt": "val.txt", "test_txt": "test.txt"})()
        self.assertEqual(resolve_txt_split_eval_txt(args), "val.txt")

        args.eval_split = "test"
        self.assertEqual(resolve_txt_split_eval_txt(args), "test.txt")

    def test_learning_methods_use_single_process_path(self):
        source = EVALUATE_FILE.read_text(encoding="utf-8")
        self.assertIn("if method in learning_based_methods:", source)
        self.assertIn("thread_num = 1", source)


if __name__ == "__main__":
    unittest.main()
