"""MM-ViT主模型模块

实现Multi-Modal Video Transformer的完整架构。
支持四种模型变体（MM-ViT I/II/III/IV）和三种跨模态注意力机制。

论文: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
核心创新:
1. 直接在压缩视频域操作，利用I帧、运动向量、残差和音频四种模态
2. 设计四种可扩展的模型变体，分解自注意力计算
3. 提出三种跨模态注意力机制融合多模态信息

最佳配置:
- 模型变体: MM-ViT III
- 跨模态注意力: Merged-Attention
- 注意力顺序: 时间 -> 跨模态 -> 空间
"""
import torch
import torch.nn as nn
from einops import rearrange
from typing import Literal

from models.vit_backbone import ViTBackbone
from models.attention import TemporalAttention, SpatialAttention, JointAttention
from models.cross_modal_attention import MergedAttention, CoAttention, ShiftMergeAttention


class MMViT(nn.Module):
    """Multi-Modal Video Transformer

    MM-ViT的核心类，实现论文中描述的完整模型架构。

    模型流程:
    1. 将I帧、运动向量、残差分别通过各自的patch嵌入层
    2. 音频通过线性层投影到相同维度
    3. 在空间维度复制音频token以对齐视觉token
    4. 添加CLS token和位置编码
    5. 通过多个MMViTBlock进行特征提取
    6. 使用CLS token输出进行分类

    Args:
        variant: 模型变体 ('I', 'II', 'III', 'IV')
            - I: 联合时空模态注意力，复杂度最高
            - II: 分解时空注意力，减少32% FLOPs
            - III: 分解时空跨模态注意力（推荐），复杂度最低
            - IV: 局部分解时空跨模态注意力，使用局部窗口
        cross_modal_attn: 跨模态注意力类型
            - 'merged': 合并注意力（推荐，性能最佳）
            - 'co': 协同注意力
            - 'shift_merge': 移位合并注意力（效率最高）
        backbone_name: timm模型名称
        pretrained: 是否使用ImageNet-21K预训练权重
        num_classes: 分类类别数 (UCF-101=101, SSv2=174, Kinetics-600=600)
        num_temporal_frames: 时间帧数（论文使用8或16）
        num_modalities: 模态数量（默认4：I帧、运动向量、残差、音频）
        embed_dim: 嵌入维度（ViT-B为768）
        num_heads: 注意力头数（ViT-B为12）
        num_layers: Transformer层数（ViT-B为12）
        mlp_ratio: MLP扩展比例（默认4.0）
        dropout: dropout概率
    """

    def __init__(
        self,
        variant: Literal["I", "II", "III", "IV"] = "III",
        cross_modal_attn: Literal["merged", "co", "shift_merge"] = "merged",
        backbone_name: str = "vit_base_patch16_224.augreg_in21k",
        pretrained: bool = True,
        num_classes: int = 101,
        num_temporal_frames: int = 8,
        num_modalities: int = 4,
        embed_dim: int = 768,
        num_heads: int = 12,
        num_layers: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()
        self.variant = variant
        self.num_temporal_frames = num_temporal_frames # 这个参数的值有待商榷
        self.num_modalities = num_modalities
        self.embed_dim = embed_dim

        # 预训练的ViT backbone（用于特征提取）
        self.backbone = ViTBackbone(backbone_name, pretrained)

        # 为每种视觉模态创建独立的patch嵌入层
        # 与VIT-B/16 一样，patch大小为16*16 后续可以修改成初始化参数
        # 这里原论文不太一致，原论文说是是用一个线性层，而不是卷积层，但效果是一样的
        # I帧：3通道RGB图像
        self.patch_embed_I = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16)
        # 运动向量：2通道（x, y方向的运动）
        self.patch_embed_M = nn.Conv2d(2, embed_dim, kernel_size=16, stride=16)
        # 残差：3通道RGB图像
        self.patch_embed_R = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16)
        # 音频：128维VGGish特征 -> embed_dim
        self.audio_embed = nn.Linear(128, embed_dim)

        # 位置编码
        # 计算总token数: CLS + T * N * |S|
        # T=8帧, N=196 patches (14x14), |S|=4模态
        # 总计: 1 + 8 * 196 * 4 = 6273 tokens
        num_patches = 196  # (224/16)^2 这里后续也可以修改成按配置计算
        total_tokens = num_temporal_frames * num_patches * num_modalities + 1
        self.pos_embed = nn.Parameter(torch.zeros(1, total_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02) # 超出范围的会被重新抽取直到在范围内的正态分布初始化

        # CLS token（用于分类）
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Transformer编码器层
        self.layers = nn.ModuleList([
            MMViTBlock(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                dropout=dropout, variant=variant, cross_modal_type=cross_modal_attn,
                num_temporal_frames=num_temporal_frames, num_patches=num_patches,
                num_modalities=num_modalities
            ) for _ in range(num_layers)
        ])

        # 最终LayerNorm
        self.norm = nn.LayerNorm(embed_dim)

        # 分类头
        self.head = nn.Linear(embed_dim, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, i_frames, motion_vectors, residuals, audio=None):
        """
        前向传播

        Args:
            i_frames: (B, T, C, H, W) I帧，B=batch size, T=时间步, C=3, H=W=224
            motion_vectors: (B, T, 2, H, W) 运动向量，2通道(x, y)
            residuals: (B, T, C, H, W) 残差，3通道RGB
            audio: (B, T, 128) 音频特征，可选

        Returns:
            (B, num_classes) 分类logits
        """
        B, T, C, H, W = i_frames.shape

        # Patch嵌入：将各模态转换为token序列
        i_embed = self._embed_patches(i_frames, self.patch_embed_I)  # (B, T, N, D)
        m_embed = self._embed_patches(motion_vectors, self.patch_embed_M)
        r_embed = self._embed_patches(residuals, self.patch_embed_R)

        # 音频嵌入
        if audio is not None:
            a_embed = self.audio_embed(audio)  # (B, T, D)
            # 在空间维度复制N次，与视觉token对齐
            N = i_embed.shape[2]
            a_embed = a_embed.unsqueeze(2).expand(-1, -1, N, -1)  # (B, T, N, D)
        else:
            a_embed = torch.zeros_like(i_embed)

        # 拼接所有模态: (B, T, N, 4, D)
        x = torch.stack([i_embed, m_embed, r_embed, a_embed], dim=3)

        # 添加CLS token
        # cls_tokens = self.cls_token.expand(B, -1, -1).unsqueeze(1)
        cls_tokens = self.cls_token.expand(B, -1, -1)

        # 展平所有token: (B, T*N*4, D)
        x = rearrange(x, 'b t n s d -> b (t n s) d')
        x = torch.cat([cls_tokens, x], dim=1)

        # 添加位置编码
        x = x + self.pos_embed

        # 通过Transformer编码器
        for layer in self.layers:
            x = layer(x)

        # 最终LayerNorm
        x = self.norm(x)

        # 使用CLS token输出进行分类
        x = x[:, 0]
        return self.head(x)

    def _embed_patches(self, x, embed_layer):
        """
        将视频帧嵌入为patch序列

        Args:
            x: (B, T, C, H, W) 输入视频
            embed_layer: patch嵌入层（Conv2d）

        Returns:
            (B, T, N, D) patch嵌入序列
        """
        B, T, C, H, W = x.shape

        # 重塑为 (B*T, C, H, W)
        x = x.reshape(B * T, C, H, W)

        # Patch嵌入: (B*T, D, H', W')
        x = embed_layer(x)

        # 展平: (B*T, N, D)
        x = x.flatten(2).transpose(1, 2)

        # 重塑回 (B, T, N, D)
        return x.reshape(B, T, -1, x.shape[-1])


class MMViTBlock(nn.Module):
    """MM-ViT Transformer块

    根据模型变体实现不同的注意力组合：
    - MM-ViT I: 联合注意力
    - MM-ViT II: 时间注意力 -> 空间注意力
    - MM-ViT III: 时间注意力 -> 跨模态注意力 -> 空间注意力（推荐）
    - MM-ViT IV: 局部时间注意力 -> 局部跨模态注意力 -> 局部空间注意力

    Args:
        dim: 嵌入维度
        num_heads: 注意力头数
        mlp_ratio: MLP扩展比例
        dropout: dropout概率
        variant: 模型变体
        cross_modal_type: 跨模态注意力类型
        num_temporal_frames: 时间帧数
        num_patches: 每帧的patch数量
        num_modalities: 模态数量
    """

    def __init__(self, dim, num_heads, mlp_ratio, dropout, variant, cross_modal_type,
                 num_temporal_frames, num_patches, num_modalities):
        super().__init__()
        self.variant = variant
        self.T = num_temporal_frames
        self.N = num_patches
        self.S = num_modalities

        # 根据变体选择注意力模块
        if variant == "I":
            # MM-ViT I: 联合时空模态注意力
            self.joint_attn = JointAttention(dim, num_heads, dropout)
        elif variant == "II":
            # MM-ViT II: 分解时空注意力
            self.temporal_attn = TemporalAttention(dim, num_heads, dropout)
            self.spatial_attn = SpatialAttention(dim, num_heads, dropout)
        else:
            # MM-ViT III/IV: 分解时空跨模态注意力
            self.temporal_attn = TemporalAttention(dim, num_heads, dropout)
            self.spatial_attn = SpatialAttention(dim, num_heads, dropout)
            # 选择跨模态注意力类型
            if cross_modal_type == "merged":
                self.cross_modal_attn = MergedAttention(dim, num_heads, dropout)
            elif cross_modal_type == "co":
                self.cross_modal_attn = CoAttention(dim, num_heads, dropout)
            else:
                self.cross_modal_attn = ShiftMergeAttention(dim)

        # LayerNorms（用于Pre-Norm架构）
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(4)])

        # 前馈网络（MLP）
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim), nn.Dropout(dropout)
        )

    def forward(self, x):
        """
        前向传播

        Args:
            x: (B, L, D) 输入tensor
                L = 1 + T*N*|S|（CLS token + 所有模态的token）

        Returns:
            (B, L, D) 输出tensor
        """
        # 分离CLS token
        cls_token = x[:, :1]
        x = x[:, 1:]

        # 根据变体执行不同的注意力组合
        if self.variant == "I":
            x = self._joint_attention(x)
        elif self.variant == "II":
            x = self._factorized_space_time(x)
        else:
            x = self._factorized_space_time_cross_modal(x)

        # 拼接CLS token
        return torch.cat([cls_token, x], dim=1)

    def _joint_attention(self, x):
        """MM-ViT I: 联合注意力"""
        residual = x
        x = self.norms[0](x)
        x = residual + self.joint_attn(x)

        residual = x
        x = self.norms[-1](x)
        x = residual + self.mlp(x)
        return x

    def _factorized_space_time(self, x):
        """MM-ViT II: 分解时空注意力"""
        B = x.shape[0]
        x = x.reshape(B, self.T, self.N * self.S, -1)

        # 时间注意力
        residual = x
        x = self.norms[0](x)
        x_t = rearrange(x, 'b t n d -> (b n) t d')
        x_t = self.temporal_attn(x_t.unsqueeze(1)).squeeze(1)
        x = residual + rearrange(x_t, '(b n) t d -> b t n d', b=B, n=self.N)

        # 空间注意力
        residual = x
        x = self.norms[1](x)
        x_s = rearrange(x, 'b t n d -> (b t) n d')
        x_s = self.spatial_attn(x_s.unsqueeze(1)).squeeze(1)
        x = residual + rearrange(x_s, '(b t) n d -> b t n d', b=B, t=self.T)

        # MLP
        residual = x
        x = self.norms[-1](x)
        x = residual + self.mlp(x)

        return x.reshape(B, self.T * self.N * self.S, -1)

    def _factorized_space_time_cross_modal(self, x):
        """MM-ViT III: 分解时空跨模态注意力（推荐）"""
        B = x.shape[0]
        x = x.reshape(B, self.T, self.N, self.S, -1)

        # 1. 时间注意力
        residual = x
        x = self.norms[0](x)
        x_t = rearrange(x, 'b t n s d -> (b n s) t d')
        x_t = self.temporal_attn(x_t)
        x = residual + rearrange(x_t, '(b n s) t d -> b t n s d', b=B, n=self.N, s=self.S)

        # 2. 跨模态注意力
        residual = x
        x = self.norms[1](x)
        x_cm = rearrange(x, 'b t n s d -> (b t n) s d')
        if isinstance(self.cross_modal_attn, ShiftMergeAttention):
            x_cm = self.cross_modal_attn(x_cm)
        else:
            x_cm = self.cross_modal_attn(x_cm[:, :1], x_cm, x_cm)
        x = residual + rearrange(x_cm, '(b t n) s d -> b t n s d', b=B, t=self.T, n=self.N)

        # 3. 空间注意力
        residual = x
        x = self.norms[2](x)
        x_s = rearrange(x, 'b t n s d -> (b t s) n d')
        x_s = self.spatial_attn(x_s)
        x = residual + rearrange(x_s, '(b t s) n d -> b t n s d', b=B, t=self.T, s=self.S)

        # 4. MLP
        residual = x
        x = self.norms[3](x)
        x = residual + self.mlp(x)

        return x.reshape(B, self.T * self.N * self.S, -1)

if __name__ == "__main__":
    b, t, n, s, d = 1, 5, 196, 4, 768
    x = torch.randn(b, t, n, s, d)
    x = rearrange(x, 'b t n s d -> b (t n s) d')
    cls_tokens = torch.zeros(1, 1, 768).expand(b, -1, -1)
    x = torch.cat([cls_tokens, x], dim=1)
    print(x.shape)
