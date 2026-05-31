"""模型配置模块

定义MM-ViT模型的所有架构参数。
论文最佳配置:
- 模型变体: MM-ViT III
- 跨模态注意力: Merged-Attention
- 注意力顺序: 时间 -> 跨模态 -> 空间
- Backbone: ViT-B/16 (ImageNet-21K预训练)

四种模型变体:
- MM-ViT I: 联合时空模态注意力，复杂度最高
- MM-ViT II: 分解时空注意力，减少32% FLOPs
- MM-ViT III: 分解时空跨模态注意力（推荐），复杂度最低
- MM-ViT IV: 局部分解时空跨模态注意力，使用局部窗口

参考: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
"""
from dataclasses import dataclass, field
from typing import Literal, List


@dataclass
class ModelConfig:
    """MM-ViT模型配置

    Example:
        >>> config = ModelConfig(variant="III", cross_modal_attn="merged")
        >>> model = MMViT(**config.__dict__)
    """
    # 模型变体: "I", "II", "III", "IV"
    variant: Literal["I", "II", "III", "IV"] = "III"

    # 跨模态注意力: "merged", "co", "shift_merge"
    cross_modal_attn: Literal["merged", "co", "shift_merge"] = "merged"

    # 注意力顺序 (MM-ViT III): time -> cross_modal -> spatial
    # 论文发现此顺序效果最佳
    attn_order: List[str] = field(default_factory=lambda: ["time", "cross_modal", "spatial"])

    # ViT配置
    backbone: str = "vit_base_patch16_224.augreg_in21k"  # timm模型名称
    pretrained: bool = True          # 使用ImageNet-21K预训练
    embed_dim: int = 768             # 嵌入维度（ViT-B为768）
    num_heads: int = 12              # 注意力头数（ViT-B为12）
    num_layers: int = 12             # Transformer层数（ViT-B为12）
    mlp_ratio: float = 4.0           # MLP扩展比例
    dropout: float = 0.1             # dropout概率

    # 输入配置
    img_size: int = 224              # 输入图像尺寸
    patch_size: int = 16             # Patch大小（与ViT-B/16一致）
    num_temporal_frames: int = 8     # 时间帧数（论文使用8或16）
    num_modalities: int = 4          # 模态数量（I, M, R, A）

    # 分类配置
    num_classes: int = 101           # 分类类别数（UCF-101=101）

    # MM-ViT IV 局部窗口配置
    local_spatial_window: int = 0    # 空间窗口大小 M = N/4
    local_temporal_window: int = 0   # 时间窗口大小 F = T/2

    def __post_init__(self):
        """初始化后处理

        对于MM-ViT IV，自动计算局部窗口大小。
        """
        if self.variant == "IV":
            num_patches = (self.img_size // self.patch_size) ** 2
            self.local_spatial_window = num_patches // 4
            self.local_temporal_window = self.num_temporal_frames // 2
