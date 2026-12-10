# PureMask V8 数据生成

发布仓库包含可运行的 [V8 生成入口](generate_data.py)、[V1 色源读取代码](code/v1_addv3/generate_data.py)、[V6 场景和照明代码](code/v1_addv6/generate_data.py)及[均值滤波工具](filter_mean3x3.py)。生成器代码快照来自原实验工作区的 `v1_addv8`、`v1_addv3` 和 `v1_addv6`。运行时需提供原有的 Pure 色源和 V6 清单，发布仓库不包含这些数据文件。

输出为 **48×64（高×宽）的 8-bit RGB PNG** 和同尺寸的像素标签。历史完整批次使用 145 个 Pure 色源、随机种子 `20261203` 和 32 个 worker，共 20,000 张。原始结果见 `v1_addv8/generated_full/generation.json` 和 `v1_addv8/generated_full/preview.png`。

## 1. 从 Pure 图像提取底色

- 以 `v1/full_mask` 中的 PNG 为索引，与 `v1/linearraw_png` 中的线性 PNG 配对。源图要求是三通道 `uint8`，只保留 mask 全部为 255 的配对，按源图去重。
- 先用 OpenCV `INTER_AREA` 把源图缩到 48×64，再分别对三个通道在整张图上取中位数。OpenCV 读入顺序为 BGR，V8 在合成时转换为 RGB。每个源图只贡献一个线性底色。
- 每张合成图按所需的 palette 数量从色源池不放回抽样。背景色块和纹理中的各个颜色都使用这套取色逻辑。实现见 [色源读取代码](code/v1_addv3/generate_data.py)。V8 布局与成像入口见 [generate_data.py](generate_data.py)，照明和 sRGB 编码复用 [V6 模块](code/v1_addv6/generate_data.py)。

## 2. 在 48×64 网格上生成场景

样本序号从 1 开始。奇数生成 `color_blocks`，偶数生成 `pattern`，完整批次各 10,000 张。每张图通过 `SeedSequence([seed, index])` 独立初始化随机数。

| 场景 | 实例数来源 | 布局与标签 |
| --- | --- | --- |
| `color_blocks` | 从 V6 清单中 `illumination` 行的 `tile_count` 经验分布抽样 | 扭曲 Voronoi 划分，每个色块必须有像素。`palette_id` 与 `instance_id` 一一对应。历史批次为 4–65 个实例。 |
| `pattern` | 从 V6 清单中 `pattern` 行的 `tile_count` 经验分布抽样 | 用「目标实例数减一」个 Voronoi 色块作背景，再叠加重复纹理。背景实例在纹理外必须保留像素。纹理整体使用一个 `instance_id`，内部按纹理颜色分配多个 `palette_id`。历史批次为 4–8 个实例。 |

块数权重来自 `v1_addv6/generated_full/manifest.csv`。纹理轮廓可为圆形类（椭圆）、方形、水平条或垂直条，重复单元边长为 4–9 像素。历史批次的纹理均使用三个 palette 色。若抽到 V6 参考分布中的 3 实例场景，代码会用两个纹理色。

## 3. 在线性域加 gain 和照明

1. 每个 palette 色分别为 R、G、B 独立抽取一个 `Uniform[0, 5)` gain，与底色逐通道相乘。属于同一个 palette 的像素共享这组三通道 gain。
2. 在整张图上施加一个平滑的二维照明场。同一位置的三个通道乘相同的照明系数。照明由随机方向的平滑明暗坡度，加上一个亮斑和一个暗斑组成。
3. 照明后按像素、按通道执行 `clip(0, 255)`，然后 `np.rint` 取整并转 `uint8`，保存到 `images_linear`。**超过 255 的值直接饱和为 255，图中其余值各自保留。** 这一步会丢失饱和位置的峰值差异，后续 min-max 无法恢复。

线性存盘值的计算式为：

```text
linear[y, x, c] = uint8(round(clip(base_rgb[palette, c] × gain[palette, c] × light[y, x], 0, 255)))
```

## 4. 归一化、编码和滤波

| 输出 | 处理 |
| --- | --- |
| `images_norm_srgb` | 从 `images_linear` 对应的线性数组取整张图和三个通道共用的最小值和最大值，做 `(x − min) / (max − min)`。常量图置零。随后做标准 sRGB 编码，乘 255、四舍五入并转 `uint8`。 |
| `images_grayworld_norm_srgb` | 从同一份已裁剪、量化的线性图计算三个通道的均值。每个通道乘「三个通道均值的平均 / 当前通道均值」，均值为零的通道取 gain 1。再执行同一套全图 min-max、sRGB 编码和 8-bit 量化。 |
| 两个 `*_bilateral_filtered` | 生成器分别对两条已经编码的 sRGB 路径做双边滤波。参数为 `d=7`、`sigmaColor=40`、`sigmaSpace=5`、`BORDER_REFLECT_101`。 |
| 两个 `*_mean3x3_filtered` | [filter_mean3x3.py](filter_mean3x3.py) 分别读取两条未滤波 sRGB 路径，执行 `cv2.blur`，窗口 3×3，边界模式 `BORDER_REFLECT_101`。这是单独运行的后处理。 |

**最终 Exp-D 训练数据**使用同名的 `images_norm_srgb` 和 `images_norm_srgb_mean3x3_filtered`。B 分支读未滤波图，C 分支读均值滤波图，Gate 训练同时读两者。双边滤波 PNG 虽由 V8 生成器输出，但不在这次最终 Exp-D 训练配置中使用。独立推理包也应传入与训练一致的 3×3 均值滤波图，以及用于展示的 JPG。 [Exp-D Gate 训练配置](../../experiment_maskpred/submit/V8_ExpD_Final_Standalone_20261209/training/config_exp_d_gate.json) · [独立推理说明](../../experiment_maskpred/submit/V8_ExpD_Final_Standalone_20261209/README.md)

## 5. 标签与清单

| 目录或文件 | 内容 |
| --- | --- |
| `instance_ids`、`instances` | 实例 ID 图及其彩色预览。一个纹理内部的所有颜色共享实例 ID。 |
| `palette_ids` | 像素绑定的 palette ID，用于追踪实际参与着色的源底色。 |
| `region_ids` | 对每个实例的像素做四邻域连通分解，各连通区独立编号。 |
| `boundary_masks` | 四邻域相邻像素的实例 ID 不同时，将边界两侧像素标记为 255。 |
| `pattern_masks`、`masks` | 分别记录整个纹理范围、全图中面积最大的实例连通区，前景为 255。 |
| `manifest.csv` | 每样本一行，记录图像和标签路径、场景、实例数、`tile_count`（palette 数）、照明参数、源图和 gain。历史批次全部标为 `train`。 |
| `generation.json`、`preview.png` | 批次参数与统计，以及前 10 张的总览图。 |

## 6. 复现命令

在安装了 NumPy 和 OpenCV 的 Python 环境中，从发布仓库根目录运行。将 `--data-root` 指向原始 PureMask `data` 目录，该目录需要包含 `v1/linearraw_png`、`v1/full_mask` 和 `v1_addv6/generated_full/manifest.csv`。输出放到发布仓库中的独立目录。首次检查先生成 10 张。

```bash
cd /mnt/d/ResearchCode/Pure-Color-Final

python '20261111_puremask/data/data generation/generate_data.py' \
  --data-root /mnt/d/ResearchCode/Pure-Color/20261111_puremask/data \
  --count 10 --seed 20261203 --workers 2 \
  --output '20261111_puremask/data/data generation/generated_preview_10'
```

完整批次使用历史设置。

```bash
cd /mnt/d/ResearchCode/Pure-Color-Final

python '20261111_puremask/data/data generation/generate_data.py' \
  --data-root /mnt/d/ResearchCode/Pure-Color/20261111_puremask/data \
  --count 20000 --seed 20261203 --workers 32 \
  --output '20261111_puremask/data/data generation/generated_full'
```

生成器默认拒绝覆盖已有输出目录。要复现最终 Exp-D 的 3×3 均值滤波分支，完整批次生成后运行：

```bash
python '20261111_puremask/data/data generation/filter_mean3x3.py' \
  --input-dir '20261111_puremask/data/data generation/generated_full/images_norm_srgb' \
  --output-dir '20261111_puremask/data/data generation/generated_full/images_norm_srgb_mean3x3_filtered'
```
