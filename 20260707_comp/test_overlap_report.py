from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
MODULE_PATH = PROJECT_ROOT / "vis" / "generate_overlap_report.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("generate_overlap_report", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class OverlapReportTest(unittest.TestCase):
    def test_generate_report_and_copy_outputs(self) -> None:
        module = _load_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pred_dir = root / "pred"
            vis_dir = root / "vis"
            pcc_dir = pred_dir / "PCC"
            pcanet_dir = pred_dir / "pcanet"
            gt_dir = root / "gt"
            pcc_dir.mkdir(parents=True)
            pcanet_dir.mkdir(parents=True)
            gt_dir.mkdir()
            (vis_dir / "vis_pccworst25").mkdir(parents=True)
            (vis_dir / "vis_pcanetworst25").mkdir(parents=True)
            (vis_dir / "vis_pccbest25").mkdir(parents=True)
            (vis_dir / "vis_pcanetbest25").mkdir(parents=True)

            samples = {
                "sample_a": (
                    np.array([0.5, 0.25, 0.25], dtype=np.float32),
                    np.array([0.5, 0.25, 0.25], dtype=np.float32),
                    np.array([0.5, 0.25, 0.25], dtype=np.float32),
                ),
                "sample_b": (
                    np.array([0.1, 0.8, 0.1], dtype=np.float32),
                    np.array([0.2, 0.6, 0.2], dtype=np.float32),
                    np.array([0.6, 0.2, 0.2], dtype=np.float32),
                ),
            }
            for stem, (pcanet, pcc, gt) in samples.items():
                np.save(pcanet_dir / f"{stem}.npy", pcanet)
                np.save(pcc_dir / f"{stem}.npy", pcc)
                np.save(gt_dir / f"{stem}.npy", gt)
                for folder in ("vis_pccworst25", "vis_pcanetworst25", "vis_pccbest25", "vis_pcanetbest25"):
                    (vis_dir / folder / f"{stem}__comparison.png").write_bytes(b"png")

            (pred_dir / "pcc_worst25.txt").write_text(
                "sample_name\tpcc_angular_error_deg\tpcnet_pred_white_point\tpcc_pred_white_point\tgt_white_point\n"
                "sample_b\t1.0\t0.1,0.8,0.1\t0.2,0.6,0.2\t0.6,0.2,0.2\n",
                encoding="utf-8",
            )
            (pred_dir / "pcanet_worst25.txt").write_text(
                "sample_name\tpcanet_angular_error_deg\tpcnet_pred_white_point\tpcc_pred_white_point\tgt_white_point\n"
                "sample_b\t2.0\t0.1,0.8,0.1\t0.2,0.6,0.2\t0.6,0.2,0.2\n",
                encoding="utf-8",
            )
            (pred_dir / "pcc_best25.txt").write_text(
                "sample_name\tpcc_angular_error_deg\tpcc_pred_white_point\tpcnet_pred_white_point\tgt_white_point\n"
                "sample_a\t0.0\t0.5,0.25,0.25\t0.5,0.25,0.25\t0.5,0.25,0.25\n",
                encoding="utf-8",
            )
            (pred_dir / "pcanet_best25.txt").write_text(
                "sample_name\tpcanet_angular_error_deg\tpcnet_pred_white_point\tpcc_pred_white_point\tgt_white_point\n"
                "sample_a\t0.0\t0.5,0.25,0.25\t0.5,0.25,0.25\t0.5,0.25,0.25\n",
                encoding="utf-8",
            )

            report_path = vis_dir / "overlap_report.md"
            output_root = vis_dir / "overlap_subsets"
            module.generate_report_and_copy(
                predresult_dir=pred_dir,
                vis_root=vis_dir,
                gt_dir=gt_dir,
                report_path=report_path,
                output_root=output_root,
            )

            self.assertTrue(report_path.is_file())
            report = report_path.read_text(encoding="utf-8")
            self.assertIn("Worst25 Overlap", report)
            self.assertIn("Best25 Overlap", report)
            self.assertTrue((output_root / "worst_overlap" / "sample_b__comparison.png").is_file())
            self.assertTrue((output_root / "best_overlap" / "sample_a__comparison.png").is_file())


if __name__ == "__main__":
    unittest.main()
