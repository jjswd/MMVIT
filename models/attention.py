"""基础注意力机制模块

实现MM-ViT中使用的三种基础注意力机制：
1. 时间注意力 (TemporalAttention) - 跨时间步的注意力
2. 空间注意力 (SpatialAttention) - 跨空间位置的注意力
3. 联合注意力 (JointAttention) - 同时处理时空维度

参考论文: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class TemporalAttention(nn.Module):
    """时间注意力模块

    对同一空间位置跨时间步的token计算注意力。
    用于捕获视频帧之间的时间依赖关系。

    论文中的公式 (9):
        y^{(l,s)} = MSA_time(LN(z^{(l-1,s)})) + z^{(l-1,s)}

    Args:
        dim: 输入特征的嵌入维度
        num_heads: 多头注意力的头数
        dropout: dropout概率

    Input shape:
        (B, T, N, D) - [batch, 时间步, patch数量, 嵌入维度]

    Output shape:
        (B, T, N, D) - 与输入形状相同
    """

    def __init__(self, dim: int, num_heads: int = 12, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5  # 缩放因子，防止内积过大

        # QKV投影层：将输入映射为查询、键、值
        self.qkv = nn.Linear(dim, dim * 3)
        # 输出投影层
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入tensor，形状为 (B, T, N, S, D)
                B: batch size
                T: 时间步数（采样的帧数）
                N: 每帧的patch数量
                S: 模态数
                D: 嵌入维度

        Returns:
            输出tensor，形状为 (B, T, N, S, D)
        """
        B, T, N, S, D = x.shape

        # 重塑为 (B*N, T*S, D)
        # 将同一空间位置的跨时间步token放在一起计算注意力
        x = rearrange(x, 'b t n s d -> (b n) (t s) d')

        # 计算QKV
        # qkv形状: (B*N, T*S, 3*D)
        qkv = self.qkv(x).reshape(-1, T*S, 3, self.num_heads, self.head_dim)
        # 调整维度顺序: (3, B*N, num_heads, T*S, head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        # 分离Q, K, V
        q, k, v = qkv.unbind(0)

        # 计算注意力分数
        # attn形状: (B*N, num_heads, T*S, T*S)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        # 应用softmax归一化
        attn = F.softmax(attn, dim=-1)
        # 应用dropout
        attn = self.dropout(attn)

        # 加权求和
        # x形状: (B*N, num_heads, T*S, head_dim)
        x = (attn @ v).transpose(1, 2).reshape(-1, T*S, D)
        # 输出投影
        x = self.proj(x)

        # 重塑回原始形状 (B, T, N, S, D)
        return rearrange(x, '(b n) (t s) d -> b t n s d', b=B, n=N, t=T, s=S)


class SpatialAttention(nn.Module):
    """空间注意力模块

    对同一时间步内所有空间位置的token计算注意力。
    用于捕获每帧内不同patch之间的空间依赖关系。

    论文中的公式 (14):
        y''^{(l,s)} = MSA_space(LN(y'^{(l,s)})) + y'^{(l,s)}

    Args:
        dim: 输入特征的嵌入维度
        num_heads: 多头注意力的头数
        dropout: dropout概率

    Input shape:
        (B, T, N, D) - [batch, 时间步, patch数量, 嵌入维度]

    Output shape:
        (B, T, N, D) - 与输入形状相同
    """

    def __init__(self, dim: int, num_heads: int = 12, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入tensor，形状为 (B, T, N, S, D)

        Returns:
            输出tensor，形状为 (B, T, N, S, D)
        """
        B, T, N, S, D = x.shape

        # 重塑为 (B*T, N*S, D)
        # 将同一时间步内的所有空间位置放在一起计算注意力
        x = rearrange(x, 'b t n s d -> (b t) (n s) d')

        # 计算QKV
        qkv = self.qkv(x).reshape(-1, N*S, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # 注意力计算
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(-1, N*S, D)
        x = self.proj(x)

        # 重塑回 (B, T, N, S, D)
        return rearrange(x, '(b t) (n s) d -> b t n s d', b=B, t=T, n=N, s=S)


class JointAttention(nn.Module):
    """联合时空注意力模块 (MM-ViT I)

    对所有token对计算注意力，包括时间和空间维度。
    这是最简单但计算复杂度最高的方式，复杂度为O((T*N)^2)。

    论文中的公式 (5)-(8):
        q^{(l,s)} = W_Q^l · LN(z^{(l-1,s)})
        k^{(l,s)} = W_K^l · LN(z^{(l-1,s)})
        v^{(l,s)} = W_V^l · LN(z^{(l-1,s)})
        α(p,t) = Softmax(q·k^T / sqrt(d))

    Args:
        dim: 输入特征的嵌入维度
        num_heads: 多头注意力的头数
        dropout: dropout概率

    Input shape:
        (B, T, N, D) - [batch, 时间步, patch数量, 嵌入维度]

    Output shape:
        (B, T, N, D) - 与输入形状相同
    """

    def __init__(self, dim: int, num_heads: int = 12, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入tensor，形状为 (B, T*N*S, D)

        Returns:
            输出tensor，形状为 (B, T*N*S, D)
        """
        B, TN, D = x.shape

        # 重塑为 (B, T*N, D)
        # 将所有时间步和空间位置的token展平
        # x = rearrange(x, 'b t n d -> b (t n) d')
        # TN = T * N  # 总token数量

        # 计算QKV
        qkv = self.qkv(x).reshape(-1, TN, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # 全局注意力计算
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(-1, TN, D)
        x = self.proj(x)

        # 重塑回 (B, T, N, D)
        # return rearrange(x, 'b (t n) d -> b t n d', t=T, n=N)
        return x

class MultiHeadAttention(nn.Module):
    """
    通用的多头注意力模块

    对所有token对计算注意力，包括时间和空间维度。
    这是最简单但计算复杂度最高的方式，复杂度为O(T^2)。

    Args:
        dim: 输入特征的嵌入维度
        num_heads: 多头注意力的头数
        proj_dropout: output投影层dropout概率
        attn_dropout: 注意力dropout

    Input shape:
        (B, M, D) - [batch, token数量, 嵌入维度]

    Output shape:
        (B, M, D) - 与输入形状相同
    """
    def __init__(self, dim: int, num_heads: int = 12, proj_dropout: float = 0.1, attn_dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.proj_dropout = nn.Dropout(proj_dropout)
        self.attn_dropout = nn.Dropout(attn_dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入tensor，形状为 (B, M, D)
            mask: 注意力掩码，可选 形状为(M, M)
        Returns:
            输出tensor，形状为 (B, M, D)
        """
        B, TN, D = x.shape

        # 计算QKV
        qkv = self.qkv(x).reshape(-1, TN, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # 全局注意力计算
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(0), float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(-1, TN, D)
        x = self.proj(x)
        x = self.proj_dropout(x)
        return x