import argparse
import os
import re

if os.name == "nt":
    DEFAULT_RGB_DIR = r"D:\nuoqi\Pure-Color\20260624_msiawb\rgb_input_resize16"
    DEFAULT_WP_DIR = r"D:\nuoqi\Pure-Color\20260624_msiawb\rgb_wp"
    DEFAULT_TRAIN_TXT = r"D:\nuoqi\Pure-Color\20260707_comp\Dataset\training.txt"
    DEFAULT_VAL_TXT = r"D:\nuoqi\Pure-Color\20260707_comp\Dataset\val.txt"
    DEFAULT_TEST_TXT = r"D:\nuoqi\Pure-Color\20260707_comp\Dataset\test.txt"
else:
    DEFAULT_RGB_DIR = r"/mnt/d/nuoqi/Pure-Color/20260624_msiawb/rgb_input_resize16"
    DEFAULT_WP_DIR = r"/mnt/d/nuoqi/Pure-Color/20260624_msiawb/rgb_wp"
    DEFAULT_TRAIN_TXT = r"/mnt/d/nuoqi/Pure-Color/20260707_comp/Dataset/training.txt"
    DEFAULT_VAL_TXT = r"/mnt/d/nuoqi/Pure-Color/20260707_comp/Dataset/val.txt"
    DEFAULT_TEST_TXT = r"/mnt/d/nuoqi/Pure-Color/20260707_comp/Dataset/test.txt"


def parse_func():
    parse = argparse.ArgumentParser(description="Training Options")
    parse.add_argument(
        "--project_name",
        type=str,
        default="UCC + ALS based AWB for dominant color scene",
    )

    parse.add_argument(
        "--version",
        type=str,
        default="0.0.1",
        help="the version of current dataset and model \
                           should be formated as 'version.release.modifications'",
    )

    parse.add_argument(
        "--model_name", type=str, default="fc4", help="the name of the model"
    )

    parse.add_argument(
        "--dataset_format",
        type=str,
        default="txt_split",
        help="dataset format: ['legacy', 'txt_split']",
    )

    parse.add_argument(
        "--channels", type=int, default=9, help="number of spectrum channels"
    )

    parse.add_argument(
        "--data_dir", type=str, default=r"", help="directory storing the training data"
    )

    parse.add_argument(
        "--val_dir", type=str, default=r"", help="directory storing the validation data"
    )

    parse.add_argument(
        "--test_dir",
        type=str,
        default=r"./input",
        help="directory storing the test data",
    )

    parse.add_argument(
        "--rgb_dir",
        type=str,
        default=DEFAULT_RGB_DIR,
        help="directory storing rgb png inputs for txt_split datasets",
    )

    parse.add_argument(
        "--wp_dir",
        type=str,
        default=DEFAULT_WP_DIR,
        help="directory storing white-point npy labels for txt_split datasets",
    )

    parse.add_argument(
        "--train_txt",
        type=str,
        default=DEFAULT_TRAIN_TXT,
        help="txt split file for training samples",
    )

    parse.add_argument(
        "--val_txt",
        type=str,
        default=DEFAULT_VAL_TXT,
        help="txt split file for validation samples",
    )

    parse.add_argument(
        "--test_txt",
        type=str,
        default=DEFAULT_TEST_TXT,
        help="txt split file for test samples",
    )

    parse.add_argument(
        "--eval_split",
        type=str,
        default="val",
        help="txt split name for evaluation: ['val', 'test']",
    )

    parse.add_argument("--out_dir", type=str, default="output", help="output directory")

    parse.add_argument(
        "--epochs", type=int, default=400, help="number of total training epochs"
    )

    parse.add_argument(
        "--cross_validation",
        type=int,
        default=0,
        help="whether to use cross validation, when it is true, \
              fold_num models will be trained and evaluated independently",
    )

    parse.add_argument(
        "--fold_num", type=int, default=5, help="the number of fold of cross validation"
    )

    parse.add_argument("--fold_index", type=int, default=0, help="the index of fold")

    parse.add_argument(
        "--ckpt",
        type=str,
        default="./checkpoints/best.ckpt",
        help="path to checkpoint",
    )

    parse.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="batch size (in distributed mode, it represents data fed to each GPU)",
    )

    parse.add_argument(
        "--val_batch_size",
        type=int,
        default=16,
        help="batch size for validation",
    )

    parse.add_argument(
        "--optimizer",
        type=str,
        default="adam",
        help="the name of optimizer, currently support ['adam', 'adamw']",
    )

    parse.add_argument("--lr", type=float, default=1e-4, help="learning rate")

    parse.add_argument(
        "--warmup_epochs",
        type=int,
        default=5,
        help="number of warmup epochs before cosine decay",
    )

    parse.add_argument(
        "--min_lr_ratio",
        type=float,
        default=0.1,
        help="minimum lr ratio used by cosine decay",
    )

    parse.add_argument("--input_size", type=int, default=256, help="input image size")

    parse.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="torch device used for single-card inference",
    )

    parse.add_argument(
        "--thread_num",
        type=int,
        default=1,
        help="number of worker processes for evaluate/test scripts",
    )

    parse.add_argument(
        "--devices",
        type=int,
        default=1,
        help="number of GPUs to use in Lightning trainer",
    )

    parse.add_argument(
        "--strategy",
        type=str,
        default="auto",
        help="Lightning training strategy, e.g. auto or ddp",
    )

    parse.add_argument(
        "--random_seed", type=int, default=42, help="the random seed in training"
    )

    parse.add_argument(
        "--resume", type=int, default=0, help="whether to resume training"
    )

    parse.add_argument(
        "--checkpoint_path",
        type=str,
        default="checkpoints",
        help="directory to save checkpoints",
    )

    parse.add_argument(
        "--num_workers", type=int, default=4, help="number of workers in dataloader"
    )

    parse.add_argument(
        "--save_iter",
        type=int,
        default=100,
        help="save model checkpoint after certain epochs",
    )

    parse.add_argument(
        "--shuffle",
        type=int,
        default=1,
        help="whether to shuffle data, results should be different only when cross validation is used",
    )

    parse.add_argument(
        "--post_process",
        type=int,
        default=0,
        help="whether to post process the predicted white point",
    )

    parse.add_argument(
        "--use_augmentation",
        type=int,
        default=0,
        help="whether to apply training data augmentation",
    )

    parse.add_argument(
        "--use_wandb",
        type=int,
        default=0,
        help="whether to enable wandb experiment logging",
    )

    parse.add_argument(
        "--enable_early_stop",
        type=int,
        default=0,
        help="whether to enable validation angular-error stability early stop",
    )

    parse.add_argument(
        "--early_stop_window", type=int, default=15, help="validation window size"
    )

    parse.add_argument(
        "--early_stop_delta",
        type=float,
        default=0.1,
        help="maximum allowed angular-error range inside the early-stop window",
    )

    parse.add_argument("--tag", type=str, default="", help="tag for the model")

    opt = parse.parse_args()
    verify_args(opt)
    opt.model_basename = opt.model_name

    opt = format_args(opt)
    return opt


def format_args(opt):
    if opt.dataset_format == "txt_split":
        opt.data_dir = []
        opt.val_dir = []
        opt.test_dir = []
        rgb_name = os.path.basename(opt.rgb_dir.rstrip("/\\")) or "rgb"
        train_name = os.path.splitext(os.path.basename(opt.train_txt))[0]
        val_name = os.path.splitext(os.path.basename(opt.val_txt))[0]
        test_name = os.path.splitext(os.path.basename(opt.test_txt))[0]
        opt.dataset_name = "{}&{}#{}".format(rgb_name, train_name, val_name)
        opt.test_dataset_name = "{}&{}".format(rgb_name, test_name)
        if opt.cross_validation != 0:
            assert opt.fold_num > 1, "fold_num should be greater than 1"
            assert (
                opt.fold_index >= 0 and opt.fold_index < opt.fold_num
            ), "fold_index should be in [0, fold_num)"
            if opt.shuffle == 0:
                opt.tag = "fold_{}_{}".format(opt.fold_index, opt.fold_num)
            else:
                opt.tag = "fold_{}_{}_shuffle".format(opt.fold_index, opt.fold_num)
        if opt.tag != "" and opt.tag is not None:
            opt.model_tagged_name = "{}#{}".format(opt.model_basename, opt.tag)
        else:
            opt.model_tagged_name = opt.model_basename
        opt.model_name = "{}#{}".format(opt.model_tagged_name, opt.dataset_name)
        return opt

    opt.data_dir = opt.data_dir.split(",")
    opt.data_dir = [x.strip() for x in opt.data_dir]
    opt.dataset_name = list(map(os.path.basename, opt.data_dir))
    opt.dataset_name = "#".join(opt.dataset_name)

    opt.val_dir = opt.val_dir.split(",")
    opt.val_dir = [x.strip() for x in opt.val_dir]
    opt.val_dataset_name = list(map(os.path.basename, opt.val_dir))
    opt.val_dataset_name = "#".join(opt.val_dataset_name)
    opt.dataset_name = "{}&{}".format(opt.dataset_name, opt.val_dataset_name)

    opt.test_dir = opt.test_dir.split(",")
    opt.test_dir = [x.strip() for x in opt.test_dir]
    opt.test_dataset_name = list(map(os.path.basename, opt.test_dir))
    opt.test_dataset_name = "#".join(opt.test_dataset_name)

    if opt.cross_validation != 0:
        assert opt.fold_num > 1, "fold_num should be greater than 1"
        assert (
            opt.fold_index >= 0 and opt.fold_index < opt.fold_num
        ), "fold_index should be in [0, fold_num)"
        if opt.shuffle == 0:
            opt.tag = "fold_{}_{}".format(opt.fold_index, opt.fold_num)
        else:
            opt.tag = "fold_{}_{}_shuffle".format(opt.fold_index, opt.fold_num)
    if opt.tag != "" and opt.tag is not None:
        opt.model_tagged_name = "{}#{}".format(opt.model_basename, opt.tag)
    else:
        opt.model_tagged_name = opt.model_basename
    opt.model_name = "{}#{}".format(opt.model_tagged_name, opt.dataset_name)
    return opt


def verify_args(opt):
    pass
