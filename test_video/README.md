# 视频输入

视频文件由使用者在本地提供，不参与训练或单帧评估。建议使用能看到跑道两侧白色标线的前视视频，画面宽度和高度均需为偶数。

## 默认路径

将视频保存为 `test_video/runway.mp4`。在 Windows 下安装项目依赖后，双击根目录的 `run.cmd`，或从项目根目录执行以下命令。

```powershell
.\.venv\Scripts\python.exe -B main.py
```

默认输出目录为 `outputs/`。重新运行会更新其中的视频、预览图及同名 CSV 文件。

## 指定输入与输出

使用 `--input` 可以保留原始文件名。为不同视频指定独立的输出目录，可以保留已有结果。

```powershell
.\.venv\Scripts\python.exe -B main.py --input "landing.mp4" --output "outputs/landing"
```

[返回项目主页](../README.md)
