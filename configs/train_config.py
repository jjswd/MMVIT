"""训练配置模块

定义MM-ViT训练的所有超参数和配置。
论文默认配置:
- 优化器: SGD, lr=0.5, momentum=0.9
- 批量大小: 8
- 训练轮数: 100
- 学习率调度: 验证精度停滞时除以10
- 混合精度: 支持

参考: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainConfig:
    """训练配置

    包含所有训练相关的超参数。

    Example:
        >>> config = TrainConfig(epochs=100, lr=0.5, batch_size=8)
        >>> trainer = Trainer(model, train_loader, val_loader, config)
    """
    # 数据集
    dataset: str = "ucf101"  # 数据集名称: ucf101, ssv2, kinetics600

    # 优化器配置
    optimizer: str = "sgd"           # 优化器类型
    learning_rate: float = 0.5       # 初始学习率（论文默认0.5）
    momentum: float = 0.9            # SGD动量
    weight_decay: float = 1e-4       # 权重衰减

    # 学习率调度
    lr_scheduler: str = "plateau"    # 调度器类型: plateau, cosine
    lr_patience: int = 3             # 学习率降低的耐心值
    lr_factor: float = 0.1           # 学习率降低因子
    min_lr: float = 1e-6             # 最小学习率

    # 训练配置
    epochs: int = 100                # 训练轮数
    batch_size: int = 8              # 批量大小（论文默认8）
    warmup_epochs: int = 5           # 预热轮数

    # 混合精度训练
    use_amp: bool = True             # 是否使用混合精度（加速训练）

    # 数据增强
    use_random_horizontal_flip: bool = True   # 随机水平翻转（SSv2设为False）
    use_random_crop: bool = True              # 随机裁剪

    # 推理配置
    num_crops: int = 3               # 空间裁剪数量（左、中、右）
    num_temporal_views: int = 1      # 时间视图数量

    # 检查点配置
    save_dir: str = "./checkpoints"  # 检查点保存目录
    save_every: int = 10             # 每N个epoch保存一次
    resume_from: Optional[str] = None  # 从检查点恢复训练

    # 日志配置
    log_dir: str = "./logs"          # 日志目录
    log_every: int = 10              # 每N个batch记录一次

    # 设备配置
    device: str = "cuda"             # 设备: cuda或cpu
    num_gpus: int = 1                # GPU数量

    # 预训练配置
    pretrained_backbone: bool = True  # 是否使用预训练backbone
    freeze_layers: int = 0           # 冻结前N层（0表示全部微调）
