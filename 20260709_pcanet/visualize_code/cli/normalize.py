from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from visualize.adapters import normalize_model_source
from visualize.configs import load_analysis_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize configured model sources.")
    parser.add_argument("config_path")
    args = parser.parse_args()

    config = load_analysis_config(args.config_path)
    output_dir = config.output_root / "normalized"
    output_dir.mkdir(parents=True, exist_ok=True)
    for source in config.models:
        normalized = normalize_model_source(config, source)
        (output_dir / f"{normalized.model_name}.json").write_text(
            json.dumps(asdict(normalized), indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
