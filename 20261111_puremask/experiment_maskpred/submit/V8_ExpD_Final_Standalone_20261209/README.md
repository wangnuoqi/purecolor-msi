# V8 Exp-D Final Standalone

This folder contains an independent V8 Exp-D learned-gate release with inference and training code. The model code and inference entry point are local to this folder. The original experiment tree is not imported at runtime.

## Contents

- `checkpoint_best.pt` is copied from `exp_d/runs/exp-d-gate-center3x3/best.pt`.
- `model.py` defines the B relation branch, C relation branch, learned gate, and sRGB-to-UV transform.
- `infer.py` scores each unordered pixel pair once, then runs condensed average-linkage clustering, 5x5 morphological opening, 10% area filtering, and JPG comparison rendering. The model, clustering threshold, and output postprocessing remain unchanged; the reduced pair count makes inference faster while preserving the binary mask in V5 equivalence checks.
- `VERSION.json` records checkpoint provenance and inference defaults.
- `training/` contains the V8 Exp-D B/C/Gate training entry point, shared training modules, and configs.

## Training

Training expects the V1 Add V8 dataset at `20261111_puremask/data/v1_addv8/generated_full`, with its manifest and image folders. The configs resolve this path relative to the config file.

Run these commands from the `training` directory. Train B and C independently, then train the gate after both branch checkpoints exist:

```bash
cd training

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
CUDA_MODULE_LOADING=LAZY OMP_NUM_THREADS=1 \
torchrun --standalone --nproc_per_node=2 train_exp_d.py \
  --branch b --config config_exp_d_b.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3 \
CUDA_MODULE_LOADING=LAZY OMP_NUM_THREADS=1 \
torchrun --standalone --nproc_per_node=2 train_exp_d.py \
  --branch c --config config_exp_d_c.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
CUDA_MODULE_LOADING=LAZY OMP_NUM_THREADS=1 \
torchrun --standalone --nproc_per_node=2 train_exp_d.py \
  --config config_exp_d_gate.json
```

Run directories are under `training/runs`. Each stage writes `latest.pt`, `best.pt`, validation history, and the resolved data split. Resume an interrupted stage with `--resume`.

The B config reads `images_norm_srgb`. The C config reads `images_norm_srgb_mean3x3_filtered`. Gate training reads both corresponding views, loads each branch's `best.pt`, freezes the branch weights, and optimizes the gate.

The checkpoint SHA-256 is `c7dce5c410cedacbddca87af36134403e5013645b56db8120cb36b1e4975d485`. Its checkpoint epoch is 6 and its recorded best validation balanced accuracy is 0.9432083.

## Python requirements

Python 3.9 or newer with PyTorch, NumPy, SciPy, OpenCV, and Pillow. These are runtime libraries. No Python modules from the original experiment directory are needed.

Install dependencies into your chosen environment with:

```bash
python -m pip install -r requirements.txt
```

## Input layout

Provide three folders with matching captures:

- `--input` contains model-input 48x64 norm-sRGB PNGs.
- `--filtered-input` contains paired 48x64 3x3 mean-filtered PNGs. This matches the final Exp-D C branch and Gate training inputs. with the same filenames.
- `--display-input` contains corresponding JPGs for the comparison panels. Exact matching stems work. Names with a numeric prefix may instead match on the capture suffix after the first underscore.

All three image dimensions must match. The inference uses the PNG pair. The JPG is the visual base for the overlay.

Example:

```bash
python infer.py \
  --input /path/to/norm_srgb_v2 \
  --filtered-input /path/to/images_norm_srgb_mean3x3_filtered \
  --display-input /path/to/jpg \
  --output /path/to/result \
  --device cuda:0
```

The defaults retain the V8 Exp-D evaluation settings: same probability 0.5, 5x5 opening, and 10% minimum connected-region area. `--limit 1` runs a single PNG for a quick check.

Output contains fused masks, two-panel comparisons, JPG copies, `per_image.csv`, and `summary.json`.

## Checkpoint note

The copied file is the current `best.pt` from the Exp-D center-3x3 run. The archived `v3_norm_srgb_v2_expd_gate/summary.json` reports a different checkpoint hash and epoch 2. That earlier evaluation used a checkpoint snapshot that is no longer present in the experiment tree. This folder preserves the available current best checkpoint, epoch 6.
