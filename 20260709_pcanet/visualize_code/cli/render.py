from __future__ import annotations

import argparse

from .run_analysis import run_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Run visualize analysis with rendering.")
    parser.add_argument("config_path")
    parser.add_argument("--top-ratio", type=float, default=0.1)
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()
    run_analysis(
        config_path=args.config_path,
        top_ratio=args.top_ratio,
        top_k=args.top_k,
        render=True,
    )


if __name__ == "__main__":
    main()
