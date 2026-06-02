"""跨模态注意力机制模块

实现论文中提出的三种跨模态注意力机制：
1. Merged-Attention (合并注意力) - 推荐使用，性能最佳
2. Co-Attention (协同注意力) - 只与其他模态交互
3. Shift-Merge Attention (移位合并注意力) - 计算效率高

参考论文: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
Section 3.3: Multi-modal Video Transformers
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MergedAttention(nn.Module):
    """合并注意力模块 (推荐)

    Query来自一个模态，Key和Value来自所有模态（包括自身）。
    这是论文中性能最佳的跨模态注意力机制。

    论文中的公式 (16):
        A(q^{(l,s)}, K^{(l,s')}, V^{(l,s')}) = Softmax(q·K^T / sqrt(d)) · V
        其中 s' = S，即考虑所有模态

    优点：
    - 共享keys和values，获得全面的视频内容理解
    - 在UCF-101和SSv2上均取得最佳准确率

    Args:
        dim: 输入特征的嵌入维度
        num_heads: 多头注意力的头数
        dropout: dropout概率

    Input shape:
        query: (B, N, D) - 来自一个模态的查询
        key: (B, M, D) - 所有模态的键，M = N * num_modalities
        value: (B, M, D) - 所有模态的值

    Output shape:
        (B, N, D) - 与query形状相同
    """

    def __init__(self, dim: int, num_heads: int = 12, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # 分离的QKV投影层（不同于自注意力的合并投影）
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            query: (B, N, D) 查询tensor，来自一个模态
            key: (B, M, D) 键tensor，来自所有模态
            value: (B, M, D) 值tensor，来自所有模态

        Returns:
            (B, N, D) 输出tensor
        """
        B, N, D = query.shape
        M = key.shape[1]

        # 投影并重塑为多头格式
        # q: (B, num_heads, N, head_dim)
        q = self.q_proj(query).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        # k: (B, num_heads, M, head_dim)
        k = self.k_proj(key).reshape(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        # v: (B, num_heads, M, head_dim)
        v = self.v_proj(value).reshape(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # 计算注意力分数
        # attn: (B, num_heads, N, M)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # 加权求和
        # x: (B, num_heads, N, head_dim)
        x = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = self.out_proj(x)
        return x


class CoAttention(nn.Module):
    """协同注意力模块

    Query来自一个模态，Key和Value只来自其他模态（不包括自身）。
    这类似于Transformer解码器中的交叉注意力。

    论文中的描述:
        s' = S \ s，即只与其他模态交互

    Args:
        dim: 输入特征的嵌入维度
        num_heads: 多头注意力的头数
        dropout: dropout概率

    Input shape:
        query: (B, N, D) - 来自一个模态的查询
        key: (B, M, D) - 其他模态的键
        value: (B, M, D) - 其他模态的值
        self_mask: (B, N, M) - 可选的掩码，标记自身模态的位置

    Output shape:
        (B, N, D) - 与query形状相同
    """

    def __init__(self, dim: int, num_heads: int = 12, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            query: (B, N, D) 查询tensor
            key: (B, M, D) 键tensor（来自其他模态）
            value: (B, M, D) 值tensor（来自其他模态）
            self_mask: (B, N, M) 可选掩码，用于排除自身模态

        Returns:
            (B, N, D) 输出tensor
        """
        B, N, D = query.shape
        M = key.shape[1]

        # 投影
        q = self.q_proj(query).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(key).reshape(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(value).reshape(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # 注意力计算
        attn = (q @ k.transpose(-2, -1)) * self.scale

        # 应用掩码（排除自身模态）
        self_mask = torch.eye(N, device=query.device)
        attn = attn.masked_fill(self_mask.unsqueeze(0), float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = self.out_proj(x)
        return x


class ShiftMergeAttention(nn.Module):
    """移位合并注意力模块

    无需查询和键，直接操作值嵌入。
    将值嵌入分为4部分，在不同模态间移位混合。
    计算效率高，性能接近Merged-Attention。

    论文中的公式 (17)-(20):
        r^{(l,I)} = v1^{(l,I)} ⊕ v1^{(l,M)} ⊕ v1^{(l,R)} ⊕ v1^{(l,A)} + v^{(l,I)}
        ...（其他模态类似）

    优点：
    - 无需计算注意力权重，计算效率高
    - 通过可学习的混合权重自适应融合

    Args:
        dim: 输入特征的嵌入维度
        num_modalities: 模态数量（默认4：I帧、运动向量、残差、音频）

    Input shape:
        (B, T, N, S, D) - [batch, 时间步, patch数量, 模态数, 嵌入维度]

    Output shape:
        (B, T, N, S, D) - 与输入形状相同
    """

    def __init__(self, dim: int, num_modalities: int = 4):
        super().__init__()
        self.num_modalities = num_modalities
        self.dim_per_portion = dim // 4  # 每个部分的维度

        # 可学习的混合权重，用于自适应融合不同部分
        self.mix_weights = nn.Parameter(torch.ones(num_modalities, 4) / 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: (B, T, N, S, D) 输入tensor
                B: batch size
                T: 时间步数
                N: patch数量
                S: 模态数量
                D: 嵌入维度

        Returns:
            (B, T, N, S, D) 输出tensor
        """
        B, T, N, S, D = x.shape
        modalities = x.unbind(dim=-2)
        # 将值嵌入分为4个部分
        portions = x.split(self.dim_per_portion, dim=-1)
        v1, v2, v3, v4 = portions

        # 移位混合：每个模态接收来自不同模态的不同部分
        # 这实现了跨模态信息的交互
        # r1 = torch.cat([v1[:, :, :, 0:1], v2[:, :, :, 1:2], v3[:, :, :, 2:3], v4[:, :, :, 3:4]], dim=-1)
        # r2 = torch.cat([v1[:, :, :, 1:2], v2[:, :, :, 2:3], v3[:, :, :, 3:4], v4[:, :, :, 0:1]], dim=-1)
        # r3 = torch.cat([v1[:, :, :, 2:3], v2[:, :, :, 3:4], v3[:, :, :, 0:1], v4[:, :, :, 1:2]], dim=-1)
        # r4 = torch.cat([v1[:, :, :, 3:4], v2[:, :, :, 0:1], v3[:, :, :, 1:2], v4[:, :, :, 2:3]], dim=-1)
        r1 = v1.flatten(dim=-2) + modalities[0]
        r2 = v2.flatten(dim=-2) + modalities[1]
        r3 = v3.flatten(dim=-2) + modalities[2]
        r4 = v4.flatten(dim=-2) + modalities[3]
        # 堆叠所有模态的结果
        r = torch.stack([r1, r2, r3, r4], dim=3)

        # # 应用可学习的混合权重
        # weights = F.softmax(self.mix_weights, dim=-1)
        # r = (r * weights.view(1, 1, 1, S, 4)).sum(dim=-1) # 修改这里有问题
        #
        # # 残差连接
        # return x + r
        return r


class CrossModalTransformerBlock(nn.Module):
    """跨模态Transformer块

    包含跨模态注意力和前馈网络的标准Transformer块。
    用于MM-ViT III和IV中，实现跨模态特征交互。

    Args:
        dim: 输入特征的嵌入维度
        num_heads: 多头注意力的头数
        mlp_ratio: MLP扩展比例
        dropout: dropout概率
        cross_modal_type: 跨模态注意力类型 ('merged', 'co', 'shift_merge')

    Input shape:
        query: (B, N, D) 查询tensor
        key_value: (B, M, D) 可选的键值tensor

    Output shape:
        (B, N, D) 输出tensor
    """

    def __init__(self, dim: int, num_heads: int = 12, mlp_ratio: float = 4.0, dropout: float = 0.1, cross_modal_type: str = "merged"):
        super().__init__()
        # LayerNorm用于稳定训练
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        # 根据类型选择跨模态注意力
        if cross_modal_type == "merged":
            self.cross_attn = MergedAttention(dim, num_heads, dropout)
        elif cross_modal_type == "co":
            self.cross_attn = CoAttention(dim, num_heads, dropout)
        elif cross_modal_type == "shift_merge":
            self.cross_attn = ShiftMergeAttention(dim)
        else:
            raise ValueError(f"Unknown cross_modal_type: {cross_modal_type}")

        # 前馈网络（MLP）
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim), nn.Dropout(dropout)
        )

    def forward(self, query: torch.Tensor, key_value: torch.Tensor = None, self_mask: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播

        Args:
            query: (B, N, D) 查询tensor
            key_value: (B, M, D) 可选的键值tensor，如果为None则使用query
            self_mask: (B, N, M) 可选掩码

        Returns:
            (B, N, D) 输出tensor
        """
        if key_value is None:
            key_value = query

        # 跨模态注意力 + 残差连接
        residual = query
        query = self.norm1(query)

        if isinstance(self.cross_attn, ShiftMergeAttention):
            cross_out = self.cross_attn(query)
        else:
            cross_out = self.cross_attn(query, key_value, key_value, self_mask)
        query = residual + cross_out

        # 前馈网络 + 残差连接
        residual = query
        query = self.norm2(query)
        query = residual + self.mlp(query)

        return query
