from pathlib import Path

PROJECT_ROOT_V30 = Path(__file__).resolve().parents[2]
DEFAULT_RGB_DIR_V30 = "/mnt/d/nuoqi/Pure-Color/20260624_msiawb/rgb_input_resize16"
DEFAULT_MS_DIR_V30 = "/mnt/d/nuoqi/Pure-Color/20260624_msiawb/msi_input"
DEFAULT_WP_DIR_V30 = "/mnt/d/nuoqi/Pure-Color/20260624_msiawb/rgb_wp"
DEFAULT_TRAIN_TXT_V30 = str(PROJECT_ROOT_V30 / "Dataset" / "training.txt")
DEFAULT_VAL_TXT_V30 = str(PROJECT_ROOT_V30 / "Dataset" / "val.txt")
DEFAULT_TEST_TXT_V30 = str(PROJECT_ROOT_V30 / "Dataset" / "testv2.txt")
DEFAULT_EXPERIMENT_ROOT_V30 = str(PROJECT_ROOT_V30)
DEFAULT_OFFICIAL_EPCC_CHECKPOINT_V30 = "/mnt/d/nuoqi/Pure-Color/20260709_methods/epcc-master/epcc-master/checkpoints/epcc#renorm#rgb_input_resize16&training#val/best.ckpt"
