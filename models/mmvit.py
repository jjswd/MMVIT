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
from typing import Literal, Union, Tuple

from models.attention import MultiHeadAttention
from models.cross_modal_attention import ShiftMergeAttention
from models.vit_utils import DropPath, load_pretrained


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
        pos_drop_rate: 位置编码 dropout 概率
        drop_path_rate: stochastic depth decay rule 深度学习正则化策略, 训练时随机让一小部分batch不参与训练
        attn_dropout: 注意力分数 dropout 概率
    """

    def __init__(
        self,
        variant: Literal["I", "II", "III", "IV"] = "III",
        cross_modal_attn: Literal["merged", "co", "shift_merge"] = "merged",
        img_size: Union[int, Tuple[int, int]] =224,
        patch_size: Union[int, Tuple[int, int]] =16,
        backbone_name: str = "vit_base_patch16_224.augreg_in21k",
        pretrained: bool = True,
        num_classes: int = 101,
        num_temporal_frames: int = 8,
        num_modalities: int = 4,
        embed_dim: int = 768,
        num_heads: int = 12,
        num_layers: int = 12,
        mlp_ratio: float = 4.0,
        pos_drop_rate: float = 0.,
        drop_path_rate: float = 0.,
        proj_dropout: float = 0.,
        attn_dropout: float = 0.,
    ):
        super().__init__()
        self.variant = variant
        self.num_temporal_frames = num_temporal_frames # 这个参数的值有待商榷
        self.num_modalities = num_modalities
        self.embed_dim = embed_dim

        # 为每种视觉模态创建独立的patch嵌入层
        # 与VIT-B/16 一样，patch大小为16*16 后续可以修改成初始化参数
        # 这里原论文不太一致，原论文说是是用一个线性层，而不是卷积层，但效果是一样的
        # I帧：3通道RGB图像
        self.patch_embed_I = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        # 运动向量：2通道（x, y方向的运动）
        self.patch_embed_M = nn.Conv2d(2, embed_dim, kernel_size=patch_size, stride=patch_size)
        # 残差：3通道RGB图像
        self.patch_embed_R = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        # 音频：128维VGGish特征 -> embed_dim
        self.audio_embed = nn.Linear(128, embed_dim)

        # 位置编码
        # 计算总token数: CLS + T * N * |S|
        # T=8帧, N=196 patches (14x14), |S|=4模态
        # 总计: 1 + 8 * 196 * 4 = 6273 tokens
        # num_patches = 196  # (224/16)^2 这里后续也可以修改成按配置计算
        num_patches = self._get_patch_number(img_size, patch_size)
        self.pos_embed_cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed_I = nn.Parameter(torch.zeros(1, num_temporal_frames, num_patches, embed_dim))
        self.pos_embed_M = nn.Parameter(torch.zeros(1, num_temporal_frames, num_patches, embed_dim))
        self.pos_embed_R = nn.Parameter(torch.zeros(1, num_temporal_frames, num_patches, embed_dim))
        self.pos_embed_A = nn.Parameter(torch.zeros(1, num_temporal_frames, embed_dim))
        self.pos_drop = nn.Dropout(p=pos_drop_rate)

        # CLS token（用于分类）
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Transformer编码器层
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_layers)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            MMViTBlock(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                dropout=proj_dropout, attn_dropout=attn_dropout, variant=variant, cross_modal_type=cross_modal_attn,
                num_temporal_frames=num_temporal_frames, num_patches=num_patches,
                num_modalities=num_modalities, drop_path=dpr[i]
            ) for i in range(num_layers)
        ])

        # 最终LayerNorm
        self.norm = nn.LayerNorm(embed_dim)

        # 分类头
        self.head = nn.Linear(embed_dim, num_classes)

        # 根据 pretrained 初始化模型权重
        if pretrained:
            load_pretrained(self, backbone_name, num_classes, num_temporal_frames, variant, cross_modal_attn)
        else:
            nn.init.trunc_normal_(self.pos_embed_I, std=0.02)  # 超出范围的会被重新抽取直到在范围内的正态分布初始化
            nn.init.trunc_normal_(self.pos_embed_M, std=0.02)
            nn.init.trunc_normal_(self.pos_embed_R, std=0.02)
            nn.init.trunc_normal_(self.pos_embed_A, std=0.02)
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            nn.init.trunc_normal_(self.head.weight, std=0.02)
            nn.init.zeros_(self.head.bias)
            self.apply(self._init_weights)
        ## 初始化时间和跨模态连接层
        if variant == "II":
            i = 0
            for m in self.blocks.modules():
                m_str = str(m)
                if 'Block' in m_str:
                    if i > 0:
                        nn.init.constant_(m.temporal_fc.weight, 0)
                        nn.init.constant_(m.temporal_fc.bias, 0)
                    i += 1
        elif variant == "III":
            i = 0
            for m in self.blocks.modules():
                m_str = str(m)
                if 'Block' in m_str:
                    if i > 0:
                        nn.init.constant_(m.temporal_fc.weight, 0)
                        nn.init.constant_(m.temporal_fc.bias, 0)
                        nn.init.constant_(m.cross_modal_fc.weight, 0)
                        nn.init.constant_(m.cross_modal_fc.bias, 0)
                    i += 1


    def _get_patch_number(self, img_size, patch_size) -> int:
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        total_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
        return total_patches

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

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

        # 添加CLS token
        # 添加cls 位置编码
        cls_tokens = self.cls_token.expand(B, -1, -1) + self.pos_embed_cls

        # 模态token位置编码 修改：加载权重时注意修改名字和位置编码的权重形状
        i_pos = i_embed + self.pos_embed_I
        m_pos = m_embed + self.pos_embed_M
        r_pos = r_embed + self.pos_embed_R

        # 音频嵌入
        if audio is not None:
            a_embed = self.audio_embed(audio) # (B, T, D)
            a_pos = a_embed + self.pos_embed_A
            # 在空间维度复制N次，与视觉token对齐
            N = i_embed.shape[2]
            a_pos = a_pos.unsqueeze(2).expand(-1, -1, N, -1)  # (B, T, N, D)
            # 拼接所有模态: (B, T, N, 4, D)
            x = torch.stack([i_pos, m_pos, r_pos, a_pos], dim=3)
        else:
            # 拼接所有模态: (B, T, N, 3, D)
            x = torch.stack([i_embed, m_embed, r_embed], dim=3)

        # 展平所有token: (B, T*N*4, D)
        x = rearrange(x, 'b t n s d -> b (t n s) d')
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.pos_drop(x)

        # 通过Transformer编码器
        for block in self.blocks:
            x = block(x)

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
        dropout: 注意力输出投影dropout概率
        attn_dropout: 注意力分数dropout
        variant: 模型变体
        cross_modal_type: 跨模态注意力类型
        num_temporal_frames: 时间帧数
        num_patches: 每帧的patch数量
        num_modalities: 模态数量
    """

    def __init__(self, dim, num_heads, mlp_ratio, dropout, attn_dropout, variant, cross_modal_type,
                 num_temporal_frames, num_patches, num_modalities, drop_path: float = 0., act_layer: nn.Module = nn.GELU,):
        super().__init__()
        self.variant = variant
        self.T = num_temporal_frames
        self.N = num_patches
        self.S = num_modalities

        self.cross_modal_type = cross_modal_type
        if variant == "I":
            # MM-ViT I: 联合时空模态注意力
            self.joint_norm = nn.LayerNorm(dim)
            self.joint_attn = MultiHeadAttention(dim, num_heads, dropout, attn_dropout)
        elif variant == "II":
            # MM-ViT II: 分解时空注意力
            self.temporal_norm = nn.LayerNorm(dim)
            self.temporal_attn = MultiHeadAttention(dim, num_heads, dropout, attn_dropout)
            self.temporal_fc = nn.Linear(dim, dim)
            self.spatial_norm = nn.LayerNorm(dim)
            self.spatial_attn = MultiHeadAttention(dim, num_heads, dropout, attn_dropout)
        else:
            # MM-ViT III/IV: 分解时空跨模态注意力
            self.temporal_norm = nn.LayerNorm(dim)
            self.temporal_attn = MultiHeadAttention(dim, num_heads, dropout, attn_dropout)
            self.temporal_fc = nn.Linear(dim, dim)
            self.spatial_norm = nn.LayerNorm(dim)
            self.spatial_attn = MultiHeadAttention(dim, num_heads, dropout, attn_dropout)
            # 选择跨模态注意力类型
            self.cross_modal_norm = nn.LayerNorm(dim)
            if cross_modal_type == "shift_merge":
                self.cross_modal_attn = ShiftMergeAttention(dim)
            else:
                self.cross_modal_attn = MultiHeadAttention(dim, num_heads, dropout, attn_dropout)
            self.cross_modal_fc = nn.Linear(dim, dim)
        # drop path
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # LayerNorms（用于Pre-Norm架构）
        # self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(4)])
        self.norm2 = nn.LayerNorm(dim)
        # 前馈网络（MLP）
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = Mlp(dim, mlp_hidden, drop=dropout, act_layer=act_layer)

    def forward(self, x):
        """
        前向传播

        Args:
            x: (B, L, D) 输入tensor
                L = 1 + T*N*|S|（CLS token + 所有模态的token）

        Returns:
            (B, L, D) 输出tensor
        """

        # 根据变体执行不同的注意力组合
        if self.variant == "I":
            x = self._joint_attention(x)
        elif self.variant == "II":
            x = self._factorized_space_time(x)
        else:
            x = self._factorized_space_time_cross_modal(x)


        return x
    def _joint_attention(self, x):
        """MM-ViT I: 联合注意力"""
        residual = x
        x = self.joint_norm(x)
        x = residual + self.joint_attn(x)

        residual = x
        x = self.norm2(x)
        x = residual + self.mlp(x)
        return x

    def _factorized_space_time(self, x):
        """MM-ViT II: 分解时空注意力"""
        B = x.shape[0]
        # x = x.reshape(B, self.T, self.N, self.S, -1)

        # 时间注意力
        residual = x
        x = self.temporal_norm(x)
        # x_t = rearrange(x, 'b t n d -> (b n) t d')
        x_t = rearrange(x, 'b (t n s) d -> (b n) (t s) d', t=self.T, n=self.N)
        x_t = self.temporal_attn(x_t)
        x = residual + rearrange(x_t, "(b n) (t s) d -> b (t n s) d", t=self.T, n=self.N)

        # 空间注意力
        residual = x
        x = self.spatial_norm(x)
        x_s = rearrange(x, "b (t n s) d -> (b t) (n s) d", t=self.T, n=self.N)
        x_s = self.spatial_attn(x_s)
        x = residual + rearrange(x_s, "(b t) (n s) d -> b (t n s) d", t=self.T, n=self.N)

        # MLP
        residual = x
        x = self.norm2(x)
        x = residual + self.mlp(x)

        # return x.reshape(B, self.T * self.N * self.S, -1)
        return x

    def _factorized_space_time_cross_modal(self, x):
        """MM-ViT III: 分解时空跨模态注意力（推荐）"""
        B = x.shape[0]
        init_cls_token = x[:, 0, :].unsqueeze(1)
        x = x[:, 1:, :]
        x = x.reshape(B, self.T, self.N, self.S, -1)

        # 1. 时间注意力
        x_t = rearrange(x, 'b t n s d -> (b n s) t d')
        x_t = self.drop_path(self.temporal_attn(self.temporal_norm(x_t)))
        x_t = self.temporal_fc(x_t)
        x = x + rearrange(x_t, '(b n s) t d -> b t n s d', b=B, n=self.N, s=self.S)

        # 2. 跨模态注意力
        x_cm = rearrange(x, 'b t n s d -> (b t n) s d')
        if isinstance(self.cross_modal_attn, ShiftMergeAttention):
            x_cm = self.drop_path(self.cross_modal_attn(self.cross_modal_norm(x_cm)))
        else:
            mask = None
            if self.cross_modal_type == "co":
                mask = torch.eye(self.S, device=x_cm.device)
            x_cm = self.drop_path(self.cross_modal_attn(self.cross_modal_norm(x_cm), mask)) # 这里需要修改，两种交叉注意力也得改
        x_cm = self.cross_modal_fc(x_cm)
        x = x + rearrange(x_cm, '(b t n) s d -> b t n s d', b=B, t=self.T, n=self.N)

        # 3. 空间注意力
        # 空间注意力需带上cls token
        cls_token = init_cls_token.repeat(1, self.T * self.S, 1)
        cls_token = rearrange(cls_token, "b t d -> (b t) d").unsqueeze(1)
        x_s = rearrange(x, 'b t n s d -> (b t s) n d')
        x_s = torch.cat((cls_token, x_s), dim=1)
        x_s = self.drop_path(self.spatial_attn(self.spatial_norm(x_s)))

        # 处理cls token
        cls_token = x_s[:, 0, :]
        cls_token = rearrange(cls_token, "(b t) d -> b t d", b=B)
        cls_token = torch.mean(cls_token, dim=1, keepdim=True)
        x_s = rearrange(x_s[:, 1:, :], '(b t s) n d -> b (t n s) d', b=B, t=self.T, s=self.S)
        x = torch.cat((cls_token, x_s), dim=1) + torch.cat((init_cls_token, rearrange(x, "b t n s d -> b (t n s) d")), dim=1)

        # 4. MLP
        residual = x
        x = residual + self.drop_path(self.mlp(self.norm2(x)))

        return x

class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features=None, out_features=None, act_layer: nn.Module = nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(p=drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    # 测试模型创建
    print("Creating MMViT model...")
    model = MMViT(
        variant="III",
        cross_modal_attn="merged",
        pretrained=True,
        num_classes=101,
        num_temporal_frames=8,
        num_modalities=4,
        embed_dim=768,
        num_heads=12,
        num_layers=12
    )

    # 测试前向传播
    print("\nTesting forward pass...")
    batch_size = 2
    T = 8
    H, W = 224, 224

    i_frames = torch.randn(batch_size, T, 3, H, W)
    motion_vectors = torch.randn(batch_size, T, 2, H, W)
    residuals = torch.randn(batch_size, T, 3, H, W)
    audio = torch.randn(batch_size, T, 128)

    output = model(i_frames, motion_vectors, residuals, audio)
    print(f"Output shape: {output.shape}")
    print(f"Output dtype: {output.dtype}")

    print("\nTest completed successfully!")
