"""相对于项目目录定位数据。在不同工作目录启动时仍使用同一套文件。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ANNOTATIONS = DATA / "annotations"
REVIEW = DATA / "review"
SOURCE = ROOT / "materials" / "Real_Aircraft_Landing_Footage_Dataset"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
EVALUATION = OUTPUTS / "evaluation"
SIZE = (256, 160)  # 网络输入与评分图像的宽度、高度
