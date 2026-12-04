"""Checks that tool exports retain foreground, reviewed background, and ignore semantics."""
import base64
import contextlib
import io
import json
from pathlib import Path
import tempfile
import struct
import zlib
import unittest
from argparse import Namespace

import numpy as np
import tifffile
from PIL import Image

from mask_io import export_masks, labelme_bundle, read_gray, read_rgb
from render_annotation_image import render_image


class MaskExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        Image.fromarray(np.full((8, 10, 3), 127, np.uint8)).save(self.root / "image.png")
        self.region = np.zeros((8, 10), np.uint8)
        self.region[1:5, 1:5] = 255
        Image.fromarray(self.region).save(self.root / "region.png")
        self.config = {"sample_id": "test", "image": "image.png", "review_status": "synthetic_demo",
                       "full_image_reviewed": False,
                       "regions": [{"region_id": 258, "type": "uniform_color", "mask": "region.png",
                                    "similarity_group_id": 7}]}

    def export(self):
        with contextlib.redirect_stdout(io.StringIO()):
            export_masks(self.config, self.root, self.root / "out")
        return np.asarray(Image.open(self.root / "out/semantic.png"))

    def test_unmarked_pixels_stay_ignore_and_ids_preserve_16_bits(self):
        semantic = self.export()
        self.assertEqual(semantic[0, 0], 255)
        self.assertEqual(semantic[2, 2], 1)
        ids = np.asarray(Image.open(self.root / "out/region_ids.png"))
        self.assertEqual(ids[2, 2], 258)
        report = json.loads((self.root / "out/quality_report.json").read_text())
        self.assertFalse(report["training_allowed"])

    def test_explicit_ignore_overrides_full_review_and_foreground(self):
        self.config["full_image_reviewed"] = True
        ignored = np.zeros((8, 10), np.uint8)
        ignored[2, 2] = 255
        Image.fromarray(ignored).save(self.root / "ignore.png")
        self.config["ignore_mask"] = "ignore.png"
        semantic = self.export()
        self.assertEqual(semantic[0, 0], 0)
        self.assertEqual(semantic[2, 2], 255)
        self.assertEqual(semantic[1, 1], 1)
        valid = np.asarray(Image.open(self.root / "out/valid.png"))
        self.assertEqual(valid[2, 2], 0)

    def test_partial_review_only_makes_reviewed_background_negative(self):
        reviewed = np.zeros((8, 10), np.uint8)
        reviewed[0, :3] = 255
        Image.fromarray(reviewed).save(self.root / "reviewed.png")
        self.config["reviewed_mask"] = "reviewed.png"
        semantic = self.export()
        self.assertEqual(semantic[0, 1], 0)
        self.assertEqual(semantic[0, 5], 255)

    def test_overlapping_foreground_is_rejected(self):
        self.config["regions"].append({"region_id": 2, "type": "repeated_pattern", "mask": "region.png"})
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.export()
        self.assertFalse((self.root / "out").exists())

    def test_soft_mask_is_not_silently_accepted(self):
        self.region[0, 0] = 128
        Image.fromarray(self.region).save(self.root / "region.png")
        with self.assertRaisesRegex(ValueError, "gray"):
            self.export()

    def test_transparent_cutout_is_rejected(self):
        Image.new("RGBA", (10, 8), (255, 255, 255, 0)).save(self.root / "region.png")
        with self.assertRaisesRegex(ValueError, "opaque"):
            self.export()

    def test_16bit_rgb_region_is_not_silently_decoded_as_8bit(self):
        def chunk(name, payload):
            return struct.pack(">I", len(payload)) + name + payload + struct.pack(">I", zlib.crc32(name + payload))
        raw = b"\x00" + struct.pack(">HHH", 65535, 65535, 65535)
        payload = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 16, 2, 0, 0, 0))
        payload += chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
        path = self.root / "mask16.png"
        path.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, "bit"):
            read_rgb(path)

    def test_wrong_canvas_is_rejected(self):
        Image.new("L", (8, 10), 255).save(self.root / "region.png")
        with self.assertRaisesRegex(ValueError, "size"):
            self.export()

    def test_palette_is_resolved_by_color_not_index(self):
        p = Image.fromarray(np.array([[0, 1]], np.uint8)).convert("P")
        palette = [0] * 768
        palette[3:6] = [128, 0, 0]
        p.putpalette(palette)
        p.save(self.root / "palette.png")
        self.assertEqual(read_rgb(self.root / "palette.png")[0, 1].tolist(), [128, 0, 0])
        with self.assertRaisesRegex(ValueError, "Colored"):
            read_gray(self.root / "palette.png")

    def test_labelme_sam_mask_hole_and_ignore_survive_conversion(self):
        patch = np.full((3, 3), 255, np.uint8)
        patch[1, 1] = 0
        stream = io.BytesIO()
        Image.fromarray(patch).save(stream, format="PNG")
        shapes = [{"label": "repeated_pattern", "shape_type": "mask", "points": [[1, 1], [3, 3]],
                   "mask": base64.b64encode(stream.getvalue()).decode(), "group_id": 5},
                  {"label": "ignore", "shape_type": "rectangle", "points": [[1, 1], [1, 1]]}]
        obj = {"imageWidth": 10, "imageHeight": 8, "shapes": shapes}
        (self.root / "label.json").write_text(json.dumps(obj))
        args = Namespace(input=self.root / "label.json", image=self.root / "image.png",
                         out=self.root / "bundle", full_review=True, review_status="synthetic_demo")
        with contextlib.redirect_stdout(io.StringIO()):
            labelme_bundle(args)
        self.config = json.loads((args.out / "manifest.json").read_text())
        with contextlib.redirect_stdout(io.StringIO()):
            export_masks(self.config, args.out, self.root / "converted")
        semantic = np.asarray(Image.open(self.root / "converted/semantic.png"))
        self.assertEqual(semantic[1, 1], 255)
        self.assertEqual(semantic[1, 2], 2)
        self.assertEqual(semantic[2, 2], 0)
        self.assertEqual(self.config["regions"][0]["similarity_group_id"], 5)

    def test_unaccepted_status_does_not_produce_labels(self):
        self.config["review_status"] = "candidate"
        with self.assertRaisesRegex(ValueError, "review_status"):
            self.export()

    def test_annotation_preview_preserves_geometry_and_uses_one_channel_mapping(self):
        source = np.zeros((3, 5, 3), dtype=np.uint16)
        source[0, 0] = [12000, 24000, 36000]
        tifffile.imwrite(self.root / "source.tiff", source, photometric="rgb")
        output = self.root / "display.png"
        metadata = render_image(self.root / "source.tiff", output, gamma=1.0)
        self.assertEqual(metadata["source_shape_hw"], [3, 5])
        self.assertEqual(metadata["mapping"], "shared full-scale gamma; no resize/crop/channel normalization")
        rgb = np.asarray(Image.open(output))
        self.assertEqual(rgb.shape, (3, 5, 3))
        self.assertEqual(rgb[0, 0].tolist(), [47, 93, 140])
        self.assertEqual(np.unique(rgb[1, 1]).tolist(), [0])

    def test_annotation_preview_rejects_non_rgb_and_existing_output(self):
        Image.fromarray(np.zeros((3, 5), dtype=np.uint16)).save(self.root / "gray.tiff")
        with self.assertRaisesRegex(ValueError, "HxWx3"):
            render_image(self.root / "gray.tiff", self.root / "gray.png")
        (self.root / "existing.png").touch()
        with self.assertRaisesRegex(ValueError, "exists"):
            render_image(self.root / "source.tiff", self.root / "existing.png")


if __name__ == "__main__":
    unittest.main()
