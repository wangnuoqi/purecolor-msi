"""Apply the V8 3x3 mean filter to a directory of PNG images."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    sources = sorted(args.input_dir.glob("*.png"))
    if not sources:
        parser.error(f"no PNG images found in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cv2.setNumThreads(1)
    for source in sources:
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Cannot read {source}")
        filtered = cv2.blur(image, (3, 3), borderType=cv2.BORDER_REFLECT_101)
        destination = args.output_dir / source.name
        if not cv2.imwrite(str(destination), filtered):
            raise OSError(f"Cannot write {destination}")
    print(f"Filtered {len(sources)} images into {args.output_dir}")


if __name__ == "__main__":
    main()
