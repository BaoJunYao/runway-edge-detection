# 测试视频

老师提供的测试视频仅保存在本机。将视频命名为 `runway.mp4` 并放在这个目录下，安装依赖后回到项目根目录，双击 `run.cmd` 即可运行。模型训练和公开样本评估不会读取此目录。

也可以保留自己的视频文件名，从项目根目录运行以下命令。将输入路径替换为你的视频路径。

```powershell
.\.venv\Scripts\python.exe -B main.py --input "other.mp4" --output "outputs/other"
```

[返回使用说明](../README.md)
