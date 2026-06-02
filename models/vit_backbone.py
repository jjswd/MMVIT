"""ViT骨干网络模块

封装timm库中预训练的Vision Transformer (ViT) 模型作为特征提取器。
论文使用ViT-B/16，预训练于ImageNet-21K数据集。

参考:
- ViT论文: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"
- timm库: https://github.com/huggingface/pytorch-image-models
"""
import torch
import torch.nn as nn
import timm


class ViTBackbone(nn.Module):
    """ViT骨干网络

    加载预训练的ViT模型，提取图像特征。
    移除原始的分类头，只保留特征提取部分。

    常用模型配置:
    - vit_base_patch16_224: ViT-B/16, embed_dim=768, num_heads=12, num_layers=12
    - vit_large_patch16_224: ViT-L/16, embed_dim=1024, num_heads=16, num_layers=24
    - vit_huge_patch14_224: ViT-H/14, embed_dim=1280, num_heads=16, num_layers=32

    Args:
        model_name: timm模型名称，默认使用ViT-B/16 (ImageNet-21K预训练)
        pretrained: 是否加载预训练权重

    Example:
        >>> backbone = ViTBackbone("vit_base_patch16_224.augreg_in21k")
        >>> x = torch.randn(1, 3, 224, 224)
        >>> features = backbone(x)  # (1, 197, 768) - 1 CLS + 196 patches
    """

    def __init__(self, model_name: str = "vit_base_patch16_224.augreg_in21k", pretrained: bool = True):
        super().__init__()

        # 使用timm加载预训练模型
        # num_classes=0 表示移除分类头，只保留特征提取部分
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)

        # 提取关键组件，便于后续使用
        # patch嵌入层：将图像分割为patches并嵌入
        self.patch_embed = self.backbone.patch_embed
        # CLS token：用于分类的特殊token
        self.cls_token = self.backbone.cls_token
        # 位置编码：记录每个token的位置信息
        self.pos_embed = self.backbone.pos_embed
        # Transformer编码器层
        self.blocks = self.backbone.blocks
        # 最终的LayerNorm
        self.norm = self.backbone.norm
        # 嵌入维度（ViT-B为768）
        self.embed_dim = self.backbone.embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: (B, C, H, W) 输入图像
                B: batch size
                C: 通道数（RGB为3）
                H, W: 图像高度和宽度（默认224x224）

        Returns:
            (B, num_tokens, embed_dim) 特征序列
            num_tokens = 1 (CLS) + (H/16) * (W/16) (patches)
        """
        # Patch嵌入：将图像分割为16x16的patches
        # x: (B, 3, 224, 224) -> (B, 768, 14, 14)
        x = self.patch_embed(x)

        # 展平并转置：(B, 768, 14, 14) -> (B, 196, 768)
        x = x.flatten(2).transpose(1, 2)

        # 添加CLS token
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, 197, 768)

        # 添加位置编码
        x = x + self.pos_embed

        # 通过Transformer编码器
        for block in self.blocks:
            x = block(x)

        # 最终LayerNorm
        x = self.norm(x)

        return x

    def freeze_layers(self, num_layers: int = 0):
        """冻结前N层的参数

        用于迁移学习时冻结浅层特征，只微调深层。

        Args:
            num_layers: 冻结的层数，0表示全部可训练

        Example:
            >>> backbone = ViTBackbone()
            >>> backbone.freeze_layers(6)  # 冻结前6层
        """
        if num_layers > 0:
            # 冻结Transformer编码器的前N层
            for i, block in enumerate(self.blocks):
                if i < num_layers:
                    for param in block.parameters():
                        param.requires_grad = False

            # 冻结patch嵌入层
            for param in self.patch_embed.parameters():
                param.requires_grad = False

            # 冻结位置编码
            self.pos_embed.requires_grad = False

if __name__ == "__main__":


    backbone = timm.create_model("vit_base_patch16_224.augreg_in21k", pretrained=False)

    print(backbone.norm_pre)