import ast
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TRAIN_FILE = ROOT / "train.py"
ARGS_FILE = ROOT / "args.py"


class _Compose:
    def __init__(self, transforms):
        self.transforms = transforms


class _RandomCrop:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class _RandomNoise:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


def _load_function(path: Path, function_name: str, namespace: dict):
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


class BuildTrainTransformTests(unittest.TestCase):
    def test_disabled_augmentation_returns_no_transform(self):
        build_train_transform = _load_function(
            TRAIN_FILE,
            "build_train_transform",
            {"Compose": _Compose, "RandomCrop": _RandomCrop, "RandomNoise": _RandomNoise},
        )
        args = types.SimpleNamespace(use_augmentation=0)

        transform = build_train_transform(args)

        self.assertIsNone(transform)

    def test_enabled_augmentation_uses_crop_and_noise_only(self):
        build_train_transform = _load_function(
            TRAIN_FILE,
            "build_train_transform",
            {"Compose": _Compose, "RandomCrop": _RandomCrop, "RandomNoise": _RandomNoise},
        )
        args = types.SimpleNamespace(use_augmentation=1)

        transform = build_train_transform(args)

        self.assertEqual(
            [type(item).__name__ for item in transform.transforms],
            ["_RandomCrop", "_RandomNoise"],
        )


class ArgsDefaultTests(unittest.TestCase):
    def test_defaults_match_txt_split_configuration(self):
        source = ARGS_FILE.read_text(encoding="utf-8")
        self.assertIn('default="txt_split"', source)
        self.assertIn('default=1000, help="number of total training epochs"', source)
        self.assertIn('default=32,', source)
        self.assertIn('default=2e-3, help="learning rate"', source)
        self.assertIn('default=42, help="the random seed in training"', source)
        self.assertIn('default=32,\n        help="batch size for validation"', source)
        self.assertIn('default=0,\n        help="number of warmup epochs before cosine decay"', source)
        self.assertIn('default=1.0,\n        help="minimum lr ratio used by cosine decay"', source)
        self.assertIn('default=8, help="number of workers in dataloader"', source)

    def test_early_stop_defaults_exist(self):
        source = ARGS_FILE.read_text(encoding="utf-8")
        self.assertIn(
            '--enable_early_stop",\n        type=int,\n        default=1,',
            source,
        )
        self.assertIn(
            '--early_stop_window", type=int, default=15',
            source,
        )
        self.assertIn(
            '--early_stop_delta",\n        type=float,\n        default=0.1,',
            source,
        )

    def test_learning_rate_is_not_scaled_by_batch_size(self):
        source = ARGS_FILE.read_text(encoding="utf-8")
        self.assertNotIn("batch_ratio = opt.batch_size / 32", source)
        self.assertNotIn("opt.lr = opt.lr * batch_ratio", source)

    def test_tensorboard_dir_argument_exists(self):
        source = ARGS_FILE.read_text(encoding="utf-8")
        self.assertIn('--tensorboard_dir', source)
        self.assertIn('tensorboard_logs', source)
        self.assertIn('--device', source)


class TrainImplementationTests(unittest.TestCase):
    def test_train_script_does_not_depend_on_lightning(self):
        source = TRAIN_FILE.read_text(encoding="utf-8")
        self.assertNotIn("import lightning as L", source)
        self.assertNotIn("import pytorch_lightning as L", source)
        self.assertNotIn("LightningModule", source)
        self.assertNotIn("L.Trainer", source)

    def test_train_script_supports_dataparallel(self):
        source = TRAIN_FILE.read_text(encoding="utf-8")
        self.assertIn("torch.nn.DataParallel", source)

    def test_train_script_writes_tensorboard_scalars(self):
        source = TRAIN_FILE.read_text(encoding="utf-8")
        self.assertIn("SummaryWriter", source)
        self.assertIn('writer.add_scalar("train/loss"', source)
        self.assertIn('writer.add_scalar("val/ae"', source)
        self.assertIn('writer.add_scalar("train/lr"', source)


class EarlyStopDecisionTests(unittest.TestCase):
    def test_requires_full_window_before_stopping(self):
        should_stop_early = _load_function(TRAIN_FILE, "should_stop_early", {})

        self.assertFalse(should_stop_early([1.0, 1.02, 1.01], 15, 0.1))

    def test_stops_when_window_range_is_below_delta(self):
        should_stop_early = _load_function(TRAIN_FILE, "should_stop_early", {})

        history = [
            1.00,
            1.03,
            0.99,
            1.02,
            1.01,
            1.04,
            1.00,
            1.01,
            1.05,
            1.02,
            1.00,
            1.03,
            1.01,
            1.04,
            1.02,
        ]
        self.assertTrue(should_stop_early(history, 15, 0.1))

    def test_does_not_stop_when_window_range_hits_delta(self):
        should_stop_early = _load_function(TRAIN_FILE, "should_stop_early", {})

        history = [
            1.00,
            1.10,
            1.03,
            1.07,
            1.04,
            1.08,
            1.01,
            1.05,
            1.09,
            1.06,
            1.02,
            1.04,
            1.03,
            1.08,
            1.05,
        ]
        self.assertFalse(should_stop_early(history, 15, 0.1))


if __name__ == "__main__":
    unittest.main()
