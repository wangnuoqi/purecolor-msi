from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw


def app_dir() -> Path:
    """Return the directory beside the source script or frozen executable."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def pick_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class SamSession:
    def __init__(self, checkpoint: str, output_root: str):
        from segment_anything import SamPredictor, sam_model_registry
        self.device = pick_device()
        self.model = sam_model_registry["vit_b"](checkpoint=checkpoint)
        self.model.to(device=self.device)
        self.predictor = SamPredictor(self.model)
        self.image: np.ndarray | None = None
        self.points: list[list[int]] = []
        self.labels: list[int] = []
        self.masks: list[np.ndarray] = []
        self.scores: list[float] = []
        self.image_paths: list[str] = []
        self.image_index = -1
        self.current_path = ""
        self.combined_mask: np.ndarray | None = None
        self.current_dir = ""
        self.completed: dict[str, dict] = {}
        self.output_dir: Path | None = None
        self.mask_dir: Path | None = None
        self.valid_dir: Path | None = None
        self.mix_dir: Path | None = None
        self.started = time.time()
        self.output_root = Path(output_root).expanduser().resolve()

    def load(self, image: Any):
        if image is None:
            raise gr.Error("请先上传 RGB 图片")
        arr = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
        self.image = arr.astype(np.uint8)
        self.predictor.set_image(self.image)
        self.points.clear(); self.labels.clear(); self.masks.clear(); self.scores.clear()
        self.combined_mask = np.zeros(self.image.shape[:2], dtype=bool)
        self.started = time.time()
        return self.render(), f"已加载图片，设备: {self.device}。请选择 positive/negative 后点击图像。"

    def list_images(self, image_dir: str):
        directory = Path(image_dir).expanduser()
        if not directory.is_dir():
            return gr.update(choices=[], value=None), f"目录不存在: {directory}"
        self.current_dir = str(directory)
        self.mask_dir = directory / "mask"
        self.output_dir = self.mask_dir
        self.valid_dir = directory / "valid_mask"
        self.mix_dir = directory / "mix"
        for folder in (self.output_dir, self.mask_dir, self.valid_dir, self.mix_dir):
            folder.mkdir(exist_ok=True)
        self.load_progress()
        files = sorted([*directory.glob("*.png"), *directory.glob("*.jpg"), *directory.glob("*.jpeg")])
        generated_dirs = {self.output_dir, self.mask_dir, self.valid_dir, self.mix_dir}
        files = [p for p in files if p.parent not in generated_dirs]
        choices = [str(p) for p in files if p.name not in self.completed]
        self.image_paths = choices
        self.image_index = 0 if choices else -1
        return gr.update(choices=choices, value=choices[0] if choices else None), self.progress_text(len(files))

    def load_progress(self):
        self.completed = {}
        if not self.output_dir:
            return
        path = Path(self.current_dir) / "valid_mask.csv"
        if path.exists():
            with path.open(encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self.completed[row["image_name"]] = row

    def progress_text(self, total: int | None = None):
        total = total if total is not None else len(self.image_paths) + len(self.completed)
        done = len(self.completed)
        return f"进度: {done}/{total}，待处理: {max(0, total - done)}"

    def write_progress(self, image_name: str, status: str, areas: str = "", area_ratios: str = ""):
        if not self.output_dir:
            return
        path = Path(self.current_dir) / "valid_mask.csv"
        fields = ["image_name", "status", "area_count", "area_ratios", "updated_at"]
        rows = list(self.completed.values())
        row = {"image_name": image_name, "status": status, "area_count": areas,
               "area_ratios": area_ratios, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.completed[image_name] = row
        rows = list(self.completed.values())
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)

    def choose_directory(self, current_dir: str):
        """Open a native folder picker on the machine running the app."""
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        initial = current_dir if Path(current_dir).is_dir() else str(Path.home())
        selected = filedialog.askdirectory(initialdir=initial)
        root.destroy()
        if selected:
            return selected, "已选择目录，请点击‘刷新图片列表’。"
        return current_dir, "未更改目录。"

    def load_path(self, image_path: str):
        if not image_path or not Path(image_path).is_file():
            raise gr.Error("请选择存在的图片")
        self.current_path = image_path
        if image_path in self.image_paths:
            self.image_index = self.image_paths.index(image_path)
        return self.load(Image.open(image_path))

    def move_image(self, delta: int):
        if not self.image_paths:
            raise gr.Error("请先刷新图片列表")
        self.image_index = (self.image_index + delta) % len(self.image_paths)
        path = self.image_paths[self.image_index]
        self.current_path = path
        return self.load(Image.open(path))[0], gr.update(value=path), f"第 {self.image_index + 1}/{len(self.image_paths)} 张：{path}"

    def add_point(self, evt: gr.SelectData, mode: str):
        if self.image is None:
            raise gr.Error("请先加载图片")
        x, y = int(evt.index[0]), int(evt.index[1])
        self.points.append([x, y]); self.labels.append(1 if mode == "positive" else 0)
        return self.render(), self.points_text()

    def clear_points(self):
        self.points.clear(); self.labels.clear(); self.masks.clear(); self.scores.clear()
        return self.render(), "已清除提示点。"

    def predict(self):
        if self.image is None or not self.points:
            raise gr.Error("请先加载图片并添加至少一个提示点")
        masks, scores, _ = self.predictor.predict(
            point_coords=np.asarray(self.points), point_labels=np.asarray(self.labels), multimask_output=True
        )
        self.masks = [m.astype(bool) for m in masks]
        self.scores = [float(x) for x in scores]
        choices = [f"候选 {i + 1} | SAM score={score:.3f}" for i, score in enumerate(self.scores)]
        return self.render(0), gr.update(choices=choices, value=choices[0]), self.points_text()

    def choose_mask(self, choice: str):
        return self.render(self.choice_index(choice))

    def save(self, choice: str, label_type: str, sample_id: str, region_id: int):
        if self.image is None or not self.masks:
            raise gr.Error("请先预测候选 mask")
        if not sample_id.strip():
            raise gr.Error("请填写 sample_id")
        index = self.choice_index(choice); sample_id = sample_id.strip(); region_id = int(region_id)
        if not self.output_dir:
            raise gr.Error("请先选择并刷新图片目录")
        root = self.mask_dir; root.mkdir(exist_ok=True); regions = root / "regions"; regions.mkdir(parents=True, exist_ok=True)
        region_mask = self.masks[index].astype(bool)
        self.combined_mask = region_mask if self.combined_mask is None else (self.combined_mask | region_mask)
        area = float(region_mask.mean()); combined_area = float(self.combined_mask.mean())
        stem = Path(self.current_path).stem
        import shutil
        shutil.copy2(self.current_path, root / Path(self.current_path).name)
        output_name = f"{stem}__r{region_id:04d}__area_{area:.4f}.png"
        Image.fromarray(region_mask.astype(np.uint8), mode="L").save(root / output_name)
        Image.fromarray(self.combined_mask.astype(np.uint8), mode="L").save(root / f"{stem}__combined__area_{combined_area:.4f}.png")
        (root / f"{stem}__area.json").write_text(json.dumps({"region_id": region_id, "region_area_ratio": area,
            "combined_area_ratio": combined_area, "region_pixels": int(region_mask.sum()),
            "combined_pixels": int(self.combined_mask.sum()), "height": self.image.shape[0],
            "width": self.image.shape[1]}, indent=2) + "\n")
        if not (root / "annotation_rgb.png").exists(): Image.fromarray(self.image).save(root / "annotation_rgb.png")
        manifest_path = root / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
            "sample_id": sample_id, "image": "annotation_rgb.png", "protocol_version": "puremask-tools-v2",
            "review_status": "candidate", "full_image_reviewed": False, "regions": []
        }
        manifest["regions"] = [r for r in manifest["regions"] if r["region_id"] != region_id]
        manifest["regions"].append({"region_id": region_id, "type": label_type, "mask": output_name,
                                     "source_method": "sam_vit_b_point_prompt",
                                     "tool_settings": {"device": self.device, "sam_score": self.scores[index]}})
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        (root / "prompts.json").write_text(json.dumps({"points": self.points, "labels": self.labels, "scores": self.scores,
            "selected_index": index, "elapsed_seconds": round(time.time() - self.started, 2)}, indent=2) + "\n")
        image_name = Path(self.current_path).name
        previous = self.completed.get(image_name, {})
        ids = [x for x in previous.get("area_count", "").split(",") if x]
        ratios = [x for x in previous.get("area_ratios", "").split(",") if x]
        if str(region_id) not in ids: ids.append(str(region_id)); ratios.append(f"{area:.6f}")
        self.write_progress(image_name, "masked", ",".join(ids), ",".join(ratios))
        return (f"已保存区域 {region_id}。本区域面积: {area:.2%}，累计 mask 面积: {combined_area:.2%}。"
                f"输出: {root / output_name}。保存后可继续换点并保存下一个区域。")

    def classify_current(self, category: str):
        if not self.current_path:
            raise gr.Error("请先加载图片")
        source = Path(self.current_path)
        target_dir = self.mix_dir if category == "mix" else self.valid_dir
        if target_dir is None:
            raise gr.Error("请先选择并刷新图片目录")
        target_dir.mkdir(exist_ok=True)
        import shutil
        shutil.copy2(source, target_dir / source.name)
        self.write_progress(source.name, category)
        return f"已将 {source.name} 归类为 {category}，复制到 {target_dir}。"

    def accept(self, sample_id: str):
        sample_id = sample_id.strip()
        if not sample_id:
            raise gr.Error("请填写 sample_id")
        manifest_path = self.output_root / sample_id / "manifest.json"
        if not manifest_path.exists():
            raise gr.Error("还没有保存 region")
        manifest = json.loads(manifest_path.read_text())
        manifest["review_status"] = "accepted"
        manifest["training_allowed"] = True
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        return f"已确认 {sample_id}。可运行 mask_io.py assemble 生成 semantic/binary/valid。"

    def render(self, index: int | None = None):
        if self.image is None: return None
        image = Image.fromarray(self.image).convert("RGBA")
        if index is not None and self.masks:
            overlay = Image.new("RGBA", image.size, (20, 200, 120, 0))
            overlay.putalpha(Image.fromarray((self.masks[index] * 105).astype(np.uint8)))
            image = Image.alpha_composite(image, overlay)
        draw = ImageDraw.Draw(image)
        for (x, y), label in zip(self.points, self.labels):
            color = (30, 220, 80, 255) if label else (240, 60, 60, 255)
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color, outline=(255, 255, 255, 255), width=2)
        return image.convert("RGB")

    def choice_index(self, choice: str) -> int:
        if not choice: return 0
        return max(0, min(int(choice.split()[1]) - 1, len(self.masks) - 1))

    def points_text(self) -> str:
        return "提示点: " + ", ".join(f"({'+' if l else '-'} {x},{y})" for (x, y), l in zip(self.points, self.labels))


def build_demo(checkpoint: str, output_root: str, image_dir: str):
    session = SamSession(checkpoint, output_root)
    with gr.Blocks(title="SAM Purecolor Labeler") as demo:
        gr.Markdown("# SAM Purecolor Labeler\nM3 本地点提示标注器。先用 3–5 张图验证速度和边界质量。")
        with gr.Row():
            with gr.Column(scale=3):
                image = gr.Image(type="pil", label="RGB image", interactive=True)
                status = gr.Textbox(label="状态", value=f"设备: {session.device}", interactive=False)
            with gr.Column(scale=1):
                image_dir_box = gr.Textbox(label="图片目录", value=image_dir)
                choose_dir = gr.Button("选择目录")
                image_files = gr.Dropdown(label="选择图片", choices=[])
                refresh = gr.Button("刷新图片列表")
                with gr.Row():
                    previous = gr.Button("上一张")
                    next_image = gr.Button("下一张")
                load_selected = gr.Button("加载选中图片")
                mode = gr.Radio(["positive", "negative"], value="positive", label="下一次点击")
                clear = gr.Button("清除提示点"); predict = gr.Button("Predict masks", variant="primary")
                candidates = gr.Dropdown(label="候选 mask", choices=[])
                label_type = gr.Dropdown(["uniform_color", "repeated_pattern"], value="uniform_color", label="区域类型")
                sample_id = gr.Textbox(label="sample_id", placeholder="例如 IMG_0001"); region_id = gr.Number(label="region_id", value=1, precision=0)
                mix = gr.Button("Mix", variant="secondary")
                valid = gr.Button("Valid mask", variant="secondary")
                save = gr.Button("Save mask", variant="primary")
                saved = gr.Textbox(label="输出", interactive=False)
        choose_dir.click(session.choose_directory, [image_dir_box], [image_dir_box, status])
        refresh.click(session.list_images, [image_dir_box], [image_files, status])
        load_selected.click(session.load_path, [image_files], [image, status])
        previous.click(lambda: session.move_image(-1), [], [image, image_files, status])
        next_image.click(lambda: session.move_image(1), [], [image, image_files, status])
        image.select(session.add_point, [mode], [image, status])
        clear.click(session.clear_points, [], [image, status])
        predict.click(session.predict, [], [image, candidates, status])
        candidates.change(session.choose_mask, [candidates], [image])
        save.click(session.save, [candidates, label_type, sample_id, region_id], [saved])
        mix.click(lambda: session.classify_current("mix"), [], [saved])
        valid.click(lambda: session.classify_current("valid_mask"), [], [saved])
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-root", default=str(app_dir() / "runs"))
    parser.add_argument("--image-dir", default=str(app_dir() / "input" / "pure_raw"))
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if not Path(args.checkpoint).exists(): raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    build_demo(args.checkpoint, args.output_root, args.image_dir).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__": main()
