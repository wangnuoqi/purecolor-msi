import argparse
import sys
from pathlib import Path


def load_simple_yaml_mapping(path):
    config = {}
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if ":" not in line:
                raise ValueError(f"Invalid YAML line: {raw_line.rstrip()}")
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            config[key] = parse_yaml_scalar(value)
    return config


def parse_yaml_scalar(value):
    if value == "":
        return ""
    lowered = value.lower()
    if lowered == "true":
        return 1
    if lowered == "false":
        return 0
    if value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def build_train_argv(config, extra_args):
    argv = []
    for key, value in config.items():
        if value is None:
            continue
        argv.extend([f"--{key}", str(value)])
    argv.extend(extra_args)
    return argv


def parse_launcher_args(argv=None):
    parser = argparse.ArgumentParser(description="Launch train.py from a YAML config")
    parser.add_argument("--config", required=True, help="path to yaml config file")
    return parser.parse_known_args(argv)


def main(argv=None):
    args, extra_args = parse_launcher_args(argv)
    config_path = Path(args.config)
    config = load_simple_yaml_mapping(config_path)
    train_argv = build_train_argv(config, extra_args)

    from train import main as train_main
    from args import parse_func

    old_argv = sys.argv[:]
    try:
        sys.argv = ["train.py"] + train_argv
        train_args = parse_func()
    finally:
        sys.argv = old_argv

    train_main(train_args)


if __name__ == "__main__":
    main()
