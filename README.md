# 作业二 · 机场跑道左右白线检测

程序逐帧读取飞机着陆视频，分别用传统视觉和 U-Net 找出跑道左右两侧的白色标线，并用红线标出检测结果。

## 第一次打开

**从 GitHub 下载后**，先按下方“换电脑时安装环境”一节安装依赖。仓库包含模型权重、公开照片、标注和评估结果。即使没有课程视频，也能运行自动测试和四组公开样本评估。处理视频前，请按[测试视频说明](test_video/README.md)准备输入。

![公开验证图片上的 U-Net 边线检测结果](outputs/evaluation/validation_deep.jpg)

[查看相同图片上的传统视觉结果](outputs/evaluation/validation_traditional.jpg)

### 在已配置的电脑上

1. **看效果**　打开 本地三栏对比视频 `outputs/comparison.mp4`。从左到右依次是原画面、传统视觉、U-Net。它是普通视频，可以暂停和拖动进度条。
2. **重新运行**　在本机双击 [run.cmd](run.cmd)。程序会调用 [main.py](main.py)，加载现有模型，检查完整视频与表格后更新 `outputs/`。不需要训练。
3. **读代码**　先看 [视频处理流程](runway/video/pipeline.py) 中的 `process()`，再选下面一种检测方法看。所有数据和模型的路径统一在 [config.py](runway/config.py) 中设置。

老师提供的 `test_video/runway.mp4` 只用于测试和检查。训练与单帧评估使用公开素材及其标注。

课程视频、成品视频和对应的截图只保留在本机。运行程序后，可在本地查看 `outputs/preview.jpg`。

视频下方的状态分别对应左线和右线。`Detected` 表示当帧检出，可能经过平滑处理。`Recovered` 表示根据历史位置在本帧重新找到了白线。`Missing` 表示没有找到可靠的线段。

## 目录与代码

```text
runway-edge-detection/
├── run.cmd                  Windows 一键运行
├── main.py                  Python 主入口
├── README.md                使用说明
├── requirements.txt         环境依赖
├── runway/                  Python 源码
│   ├── config.py            项目路径和网络输入尺寸
│   ├── detection/           单帧检测和线段筛选
│   ├── video/               视频读写、跟踪、画线、检查
│   ├── training/            样本处理、数据增强、模型训练
│   └── evaluation/          四组公开样本评估和评分
├── test_video/              本机测试视频和输入说明
├── materials/               公开原图、原始标签和来源说明
├── data/                    自制标注、审阅图、掩膜和分组清单
├── models/                  当前模型、初始权重和训练记录
├── outputs/                 成品视频、预览图和两份 CSV
│   └── evaluation/          四组单帧评估结果和对照图
├── tests/                   检测与跟踪的自动测试
├── archive/                 仅本机保留的历史备份
└── .venv/                   本机的 Python 环境
```

### 从一帧画面到红线视频

1. [pipeline.py](runway/video/pipeline.py) 读取一帧原图，分别交给两种检测器。两种方法各自计算候选线、维护跟踪历史。
2. [classical.py](runway/detection/classical.py) 在原图和局部放大区域查找直线段，按明暗对比和透视关系选出左右线。[network.py](runway/detection/network.py) 用小型 U-Net 估计左右白线的位置，再拟合线段。
3. `detection/` 下的 `paint.py`、`stripe.py`、`wide_view.py` 和 `surface.py` 负责校正位置、检查白漆及过滤部分干扰。
4. [tracking.py](runway/video/tracking.py) 用光流估计上一帧线段在当前帧的位置。检测短暂丢失时，沿预测位置取 64 个横截面重新找白线，连续恢复最多 8 帧。证据不足时停止画线，画面切换时清空跟踪历史。
5. [presentation.py](runway/video/presentation.py) 画红线、排版三栏画面。[verify.py](runway/video/verify.py) 核对视频和 CSV，并导出预览图。

## 输出与检查

| 文件 | 可以查看的内容 |
| --- | --- |
| `outputs/traditional.mp4` · `outputs/deep.mp4` | 两份只叠加红线的原尺寸结果 |
| `outputs/comparison.mp4` · `outputs/comparison.jpg` | 同一时刻的原画面和两种检测结果 |
| [统计汇总](outputs/summary.csv) | 双侧、单侧、缺失帧数，最长连续不完整帧数和处理耗时 |
| [逐帧记录](outputs/frames.csv) | 每种方法每帧一行，含时间、状态和端点坐标。CSV 帧号从 0 开始，视频画面计数从 1 开始 |
| 本机 `outputs/evaluation/tracking_comparison.jpg` | 留存的历史截图，重新运行不会更新这张图 |

原片和两份单独结果均为 1280 × 720，25 帧/秒，共 375 帧。三栏视频为 1920 × 504。以下为随项目保留的一次运行记录。

| 方法 | 双侧出线 | 单侧出线 | 两侧均未检出 | 平均计算时间 |
| --- | ---: | ---: | ---: | ---: |
| 传统视觉 | 361 帧 | 11 帧 | 3 帧 | 56.02 ms/帧 |
| U-Net | 360 帧 | 5 帧 | 10 帧 | 43.16 ms/帧 |

**出线帧数不能作为定位准确率。** 测试视频缺少逐帧人工参考标注。耗时包含检测、跟踪和绘制，不含解码、三栏排版和写入。重新运行后的数值以 CSV 为准。

建议暂停查看第 8.24 秒和第 9.76 秒，U-Net 分别只画出一侧和两侧均未画出。第 14.40 至 14.92 秒画面出现失真和轮胎印干扰，两种方法仍有断线。

### 公开图片上的单帧评估

| 公开样本 | 传统方法 F1 | U-Net F1 |
| --- | ---: | ---: |
| [开发验证，8 张图](outputs/evaluation/validation.json) | 0.952 | 0.954 |
| [模拟近景，24 个画面](outputs/evaluation/near.json) | 0.695 | 0.671 |
| [困难复核，8 张图](outputs/evaluation/holdout.json) | 0.628 | 0.631 |
| [跨航次复核，8 张图](outputs/evaluation/unseen.json) | 0.737 | 0.773 |

F1 综合精确率与召回率。评分把图像缩放至 256 × 160，左右线分开计算，容许约 3 像素误差。模拟近景由 8 张验证图各变换 3 次得到。困难复核和跨航次复核里的照片未参与训练，但曾用于排错及取舍版本，不能当作全新盲测。不同方法在不同场景各有优劣，当前样本量不足以证明哪一种始终更好。

## 运行和复现

所有命令都在项目根目录的 PowerShell 中执行。日常只需双击 `run.cmd`，也可以使用以下命令。

```powershell
.\.venv\Scripts\python.exe -B main.py
```

只跑一种方法时，默认写入 `outputs/traditional/` 或 `outputs/deep/`。换视频时可指定单独的输出目录。

```powershell
.\.venv\Scripts\python.exe -B main.py --method traditional
.\.venv\Scripts\python.exe -B main.py --method deep
.\.venv\Scripts\python.exe -B main.py --input "other.mp4" --output "outputs/other"
```

### 测试和评估

下面三条命令依次运行自动测试、核对现有成品视频及表格、评估四组公开样本。第二条命令需要先运行视频检测。自动测试和公开样本评估可独立运行。

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B -m runway.video.verify
.\.venv\Scripts\python.exe -B -m runway.evaluation
```

只评估一组时，在最后一条命令后追加 `--set near`。可选组名为 `validation`、`near`、`holdout` 和 `unseen`。对应 JSON 文件中的 `traditional` 和 `deep` 分别记录两种方法的结果。

### 训练数据与模型

原始 270 张公开照片放在 `materials`。训练使用 10 个片段的 65 张照片，其中 59 张有边线、6 张没有可辨边线。开发验证使用另外 3 个片段的 8 张照片。见 [分组清单](data/split.csv)。左右线段端点见 [edge_traces.txt](data/annotations/edge_traces.txt) 和 [extra_traces.txt](data/annotations/extra_traces.txt)，对应 200 × 120、220 × 126 两种审阅图块。各自的裁剪框索引把端点映射回原图。`data/masks` 记录位置，线宽为示意值。

当前模型从 `models/initial.pt` 的 64 轮模型继续训练 48 轮，选取其中第 16 轮，阈值 0.65。[训练记录](models/training_history.json) 中选择权重时用单尺度验证。实际推理还包含多视图和几何检查。[simulator.py](runway/training/simulator.py) 在训练抽样时以 32% 的概率提供模拟图，包含轮胎印、侧路、入口标记和缺失边线。模型权重保存在 `models/edge_net.pt`。

[标注目录](data/annotations/) 存放索引和端点，[审阅图](data/review/) 方便对照原图检查。`materials/` 中配套的原始标注描述跑道区域，自制标注记录实际可见的两条白线。

**只有需要重新训练时才执行下面三条命令。** 它们依次生成首批候选图和索引、导出掩膜与分组清单、训练模型。补充样本直接沿用保存的索引和描线。第三步会更新 `models/edge_net.pt` 和训练记录，之后要重新评估并运行主程序。

```powershell
.\.venv\Scripts\python.exe -B -m runway.training.prepare_data
.\.venv\Scripts\python.exe -B -m runway.training.export_masks
.\.venv\Scripts\python.exe -B -m runway.training.train
```

### 换电脑时安装环境

本机测试环境为 Python 3.14.2、NumPy 2.4.1、OpenCV 5.1.0 和 PyTorch 2.14.1 CPU 版。新电脑先建环境并安装依赖。有 FFmpeg 和 libx264 时使用 H.264 编码，否则保存为 MPEG-4。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

## 素材与历史备份

公开照片来自 GH Daniel 的 Runway from Landing Aircraft Perspective Dataset。原始发布页标注 CC BY 4.0，片段原作者和网址见[素材来源说明](materials/sources_and_selection_notes.txt)。本项目增加了筛选、左右边线端点标注和分组。[Zenodo 数据集](https://zenodo.org/records/18328871) · [原视频出处](https://github.com/Hayniel/Real-Aircraft-Landing-Footage-Dataset)

本机的 `archive/source_history.zip` 保留整理前的源码、模型权重和实验记录。`before_cleanup/` 对应本次整理前的版本，其他子目录对应更早的版本。备份省略了旧视频和调试截图。当前运行、评估、训练都不依赖备份。
