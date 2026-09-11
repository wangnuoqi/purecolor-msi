import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2] / "Color-Constancy-PCC"
WINDOWS_DEFAULT_DATA_PATH = r"D:\nuoqi\Color-Constancy-PCC\dataset\purecolor_20260624_rgbwp"
WINDOWS_DEFAULT_SPLIT_DIR = r"D:\nuoqi\Pure-Color\20260707_comp"
LINUX_DEFAULT_DATA_PATH = "/mnt/d/nuoqi/Color-Constancy-PCC/dataset/purecolor_20260624_rgbwp"
ORIGINAL_DEFAULT_DATA_PATH = "/mnt/d/nuoqi/Color-Constancy-PCC/dataset/purecolor_20260624_rgbwp"
ORIGINAL_DEFAULT_SPLIT_DIR = "/mnt/d/nuoqi/Pure-Color/20260707_comp"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def normalize_args(args):
    if getattr(args, "data_path", None) in {ORIGINAL_DEFAULT_DATA_PATH, WINDOWS_DEFAULT_DATA_PATH}:
        args.data_path = WINDOWS_DEFAULT_DATA_PATH if sys.platform == "win32" else LINUX_DEFAULT_DATA_PATH
    if getattr(args, "split_dir", None) in {ORIGINAL_DEFAULT_SPLIT_DIR, WINDOWS_DEFAULT_SPLIT_DIR}:
        args.split_dir = str(SCRIPT_DIR)
    return args


if __name__ == "__main__":
    from config.settings import set_seed  # noqa: E402
    from train_list_split import main, parse_args  # noqa: E402

    args = parse_args()
    args = normalize_args(args)
    set_seed(args.seed)
    main(args)
