# Runway Edge Detection · 机场跑道边线检测

从机载相机的进近与着陆视频中定位跑道两侧的白色标线，逐帧输出左右线段的端点坐标和跟踪状态。项目用 **OpenCV 线段检测** 和 **PyTorch U-Net 分割** 独立处理同一段视频，生成红线叠加视频、同步对比画面和 CSV 记录。

| 传统视觉 · LSD 与几何筛选 | 深度学习 · U-Net 与线段拟合 |
| :---: | :---: |
| ![传统视觉在八张验证图中的检测结果](outputs/evaluation/validation_traditional.jpg) | ![U-Net 在同一组验证图中的检测结果](outputs/evaluation/validation_deep.jpg) |

两组图使用相同的裁剪区域，红线表示两种方法预测的可见标线。点击图片可放大查看。

## 快速开始

仓库包含[模型权重](models/edge_net.pt)、公开图像和边线标注。无需重新训练或准备视频，即可复现单帧评估。

### 安装与验证

以下命令在 Windows PowerShell 中执行。项目已在 Python 3.14.2 和 CPU 版 PyTorch 上验证，依赖见 [requirements.txt](requirements.txt)。

```powershell
git clone https://github.com/BaoJunYao/runway-edge-detection.git
cd runway-edge-detection
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B -m runway.evaluation --set validation
```

最后一条命令会在 [outputs/evaluation/](outputs/evaluation/) 生成两种方法的预测图和 `validation.json`。省略 `--set validation` 可运行全部四组评估。

### 处理视频

将 `landing.mp4` 替换为本地视频路径。默认同时运行两种方法，结果写入指定目录。

```powershell
.\.venv\Scripts\python.exe -B main.py --input "landing.mp4" --output "outputs/landing"
```

| 参数 | 说明 |
| --- | --- |
| `--input` | 输入视频路径，默认为 `test_video/runway.mp4` |
| `--method` | `both` 同时运行两种方法，`traditional` 仅运行传统视觉，`deep` 仅运行 U-Net |
| `--output` | 输出目录。使用默认输入和 `both` 时默认为 `outputs/` |

Windows 用户也可按[输入说明](test_video/README.md)放置视频，双击 [run.cmd](run.cmd) 启动。仓库不包含原始测试视频或由其生成的视频和截图。

## 检测与跟踪

| 模块 | 实现 |
| --- | --- |
| [传统视觉](runway/detection/classical.py) | 在原图和局部放大区域使用 LSD 提取线段，根据白漆对比度、线段方向和透视关系筛选左右边线。 |
| [U-Net](runway/detection/network.py) | 分别预测左右标线的像素概率，结合多视图推理、线段拟合和几何检查恢复端点。 |
| [时序跟踪](runway/video/tracking.py) | 两种方法分别维护跟踪历史。利用稀疏光流估计帧间位移，在预测位置附近搜索连续亮带。连续恢复最多 8 帧，场景切换时清空历史。 |
| [视频处理](runway/video/pipeline.py) | 读取视频、叠加红线、生成三栏对比画面，并在替换输出前[核验视频及表格](runway/video/verify.py)。 |

### 输出文件

同时运行两种方法时会生成以下文件。视频使用原始帧率，端点坐标以原始画面的左上角为原点，单位为像素。

| 文件 | 内容 |
| --- | --- |
| `traditional.mp4`、`deep.mp4` | 分别叠加两种方法检测结果的原尺寸视频 |
| `comparison.mp4` | 从左到右依次为原画面、传统视觉和 U-Net，附时间和左右跟踪状态 |
| `preview.jpg`、`comparison.jpg` | 单帧预览和多时刻对照图 |
| [frames.csv](outputs/frames.csv) | 每帧每种方法一条记录，含时间戳、左右状态、线段端点及处理耗时。帧号从 0 开始，缺失端点留空 |
| [summary.csv](outputs/summary.csv) | 双侧、单侧及缺失帧数，最长连续不完整帧数，以及平均、中位和 P95 处理耗时 |

## 评估结果

### 单帧定位

[评分程序](runway/evaluation/metrics.py) 将预测线与标注线映射到 256 × 160 的图像上，按左右两侧分别匹配，容许约 3 像素的位置偏差。汇总匹配像素数后计算精确率、召回率和 F1。此项评估不使用视频跟踪。

| 数据分组 | 样本数 | 传统视觉 F1 | U-Net F1 |
| --- | ---: | ---: | ---: |
| [开发验证](outputs/evaluation/validation.json) | 8 | 0.952 | 0.954 |
| [模拟近景](outputs/evaluation/near.json) | 24 | 0.695 | 0.671 |
| [困难样本](outputs/evaluation/holdout.json) | 8 | 0.628 | 0.631 |
| [跨航次样本](outputs/evaluation/unseen.json) | 8 | 0.737 | 0.773 |

两种方法在开发验证集上的 F1 接近。模拟近景中，传统视觉高出 0.024。跨航次样本中，U-Net 高出 0.036。模拟近景由 8 张验证图各变换 3 次生成。困难样本和跨航次样本未参与训练，但曾用于排错和版本选择。样本规模有限，结果仅反映这些场景下的表现。

### 视频跟踪

以下结果来自一段 1280 × 720、25 FPS、共 375 帧的视频。处理耗时包含检测、跟踪和绘制，未计入视频解码、三栏排版和编码写入。

| 方法 | 双侧检出 | 单侧检出 | 两侧均缺失 | 双侧覆盖率 | 平均耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 传统视觉 | 361 | 11 | 3 | 96.27% | 56.02 ms/帧 |
| U-Net | 360 | 5 | 10 | 96.00% | 43.16 ms/帧 |

**双侧覆盖率**统计同时输出左右线段的帧占比，包括跟踪恢复的结果。该视频缺少逐帧人工标注，因此无法据此判断定位准确率。远处的平行道路、近景轮胎印和画面失真仍可能造成误检或断线。

## 数据与训练

公开数据集包含 270 张原图及跑道区域标注。本项目按来源片段划分样本，另行标注可见白线端点。训练集包含 10 个片段的 65 张照片，其中 6 张没有可辨边线。开发验证集包含另外 3 个片段的 8 张照片。视频输入与训练数据相互独立。

- [样本清单](data/split.csv) · [端点标注与裁剪索引](data/annotations/) · [原尺寸掩膜](data/masks/)
- [训练程序](runway/training/train.py) 从 `models/initial.pt` 开始微调 48 轮。训练时以 32% 的概率抽取[模拟场景](runway/training/simulator.py)，覆盖轮胎印、侧路、入口条纹和缺失边线。
- 当前权重取自微调第 16 轮，分割阈值为 0.65。[训练记录](models/training_history.json) 使用单尺度验证选取权重，完整推理还包含多视图和几何检查。

<details>
<summary>重建数据索引、掩膜并训练模型</summary>

已有端点标注可直接使用。前两条命令用于重建首批候选图索引、审阅图、掩膜和分组清单。训练会覆盖 `models/edge_net.pt` 和 `models/training_history.json`，如需保留当前模型，请先备份。

```powershell
.\.venv\Scripts\python.exe -B -m runway.training.prepare_data
.\.venv\Scripts\python.exe -B -m runway.training.export_masks
.\.venv\Scripts\python.exe -B -m runway.training.train
.\.venv\Scripts\python.exe -B -m runway.evaluation
```

</details>

## 数据来源

GH Daniel（2026），[Runway from Landing Aircraft Perspective Dataset, v1](https://zenodo.org/records/18328871)，Zenodo，DOI [10.5281/zenodo.18328871](https://doi.org/10.5281/zenodo.18328871)。原始数据集采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。

本项目在原始数据基础上增加了样本分组、左右边线标注、掩膜和预测可视化。各航次的视频作者与原始链接见[数据集仓库](https://github.com/Hayniel/Real-Aircraft-Landing-Footage-Dataset)。标注规则和样本示例见[素材说明](materials/sources_and_selection_notes.txt)。
