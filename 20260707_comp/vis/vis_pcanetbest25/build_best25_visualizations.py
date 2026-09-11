from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vis.common_visualizer import run_cli


DEFAULT_TXT_PATH = PROJECT_ROOT / "predresult" / "pcanet_best25.txt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "vis" / "vis_pcanetbest25"


def main() -> None:
    run_cli(
        default_txt_path=DEFAULT_TXT_PATH,
        default_output_dir=DEFAULT_OUTPUT_DIR,
        description="Generate white-balance visualizations for PCNet best-25 samples.",
    )


if __name__ == "__main__":
    main()
