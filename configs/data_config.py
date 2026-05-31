"""数据集配置模块

定义数据集相关的所有配置参数。
论文使用的数据集:
- UCF-101: 101类，13320视频
- Something-Something-V2: 174类，220K视频（无音频）
- Kinetics-600: 600类，480K视频

数据预处理:
- resize到(256, 340)
- 裁剪到(224, 224)
- Patch大小: 16x16

参考: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class DataConfig:
    """数据集配置

    Example:
        >>> config = DataConfig(ucf101_root="/path/to/ucf101")
        >>> train_loader, val_loader = get_dataloaders(config)
    """
    # 数据集根目录
    data_root: str = "./data/datasets"

    # UCF-101配置
    ucf101_root: str = "./data/datasets/ucf101"
    ucf101_split_path: str = "./data/datasets/ucf101TrainTestlist"

    # Something-Something-V2配置
    ssv2_root: str = "./data/datasets/ssv2"

    # Kinetics-600配置
    kinetics_root: str = "./data/datasets/kinetics600"

    # 视频特征提取配置
    codec: str = "h264"              # 视频编码格式
    video_ext: str = ".mp4"          # 视频文件扩展名

    # 音频特征配置
    audio_sample_rate: int = 16000   # 音频采样率
    audio_segments: int = 8          # 音频分段数（与视觉帧数对齐）
    vggish_model_path: Optional[str] = None  # VGGish模型路径

    # 图像预处理配置
    resize_size: tuple = (340, 256)  # resize尺寸 (H, W)
    crop_size: int = 224             # 裁剪尺寸
    patch_size: int = 16             # Patch大小

    # 数据加载配置
    num_workers: int = 4             # 数据加载线程数
    pin_memory: bool = True          # 固定内存（加速GPU传输）
