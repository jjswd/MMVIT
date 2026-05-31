"""推理器模块

实现MM-ViT的推理和评估功能，包括：
1. 单次预测
2. 多视图预测（左、中、右三个空间裁剪）
3. 模型评估

论文推理配置:
- 输入: 8帧均匀采样的三元组（I帧、运动向量、残差）
- 裁剪大小: 224x224
- 多视图: 3个空间裁剪（左、中、右），平均分数
- 音频: 与视觉特征时间对齐

参考: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple

from models.mmvit import MMViT


class Predictor:
    """MM-ViT推理器

    提供模型推理和评估功能。

    Args:
        model: MM-ViT模型实例
        device: 推理设备 ('cuda' 或 'cpu')

    Example:
        >>> model = MMViT(num_classes=101)
        >>> predictor = Predictor(model, device='cuda')
        >>> logits, probs = predictor.predict(batch)
    """

    def __init__(self, model: MMViT, device: str = "cuda"):
        """
        Args:
            model: MM-ViT模型实例
            device: 推理设备
        """
        self.model = model
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()  # 设置为评估模式

    @torch.no_grad()
    def predict(self, batch: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """单次预测

        Args:
            batch: 包含以下字段的字典:
                - i_frames: (B, T, C, H, W) I帧
                - motion_vectors: (B, T, 2, H, W) 运动向量
                - residuals: (B, T, C, H, W) 残差
                - audio: (B, T, 128) 音频特征（可选）

        Returns:
            (logits, probabilities)
            - logits: (B, num_classes) 原始输出
            - probabilities: (B, num_classes) 概率分布
        """
        # 将数据移到GPU
        i_frames = batch["i_frames"].to(self.device)
        motion_vectors = batch["motion_vectors"].to(self.device)
        residuals = batch["residuals"].to(self.device)
        audio = batch.get("audio")
        if audio is not None:
            audio = audio.to(self.device)

        # 前向传播
        logits = self.model(i_frames, motion_vectors, residuals, audio)
        probs = torch.softmax(logits, dim=-1)

        return logits, probs

    @torch.no_grad()
    def predict_multi_view(self, batch: dict, num_spatial_crops: int = 3) -> torch.Tensor:
        """多视图预测

        对每个空间裁剪独立预测，然后平均分数。
        论文使用3个空间裁剪：左、中、右。

        Args:
            batch: 输入数据
            num_spatial_crops: 空间裁剪数量（默认3）

        Returns:
            平均后的概率分布 (B, num_classes)
        """
        i_frames = batch["i_frames"]
        motion_vectors = batch["motion_vectors"]
        residuals = batch["residuals"]
        audio = batch.get("audio")

        B, T, C, H, W = i_frames.shape
        all_probs = []

        # 三个空间裁剪位置：左上、中心、右下
        crop_positions = [
            (0, 0),           # 左上
            (W // 4, H // 4), # 中心
            (W // 2, H // 2), # 右下
        ]

        for left, top in crop_positions:
            # 裁剪
            i_crop = i_frames[:, :, :, top:top + H // 2, left:left + W // 2]
            mv_crop = motion_vectors[:, :, :, top:top + H // 2, left:left + W // 2]
            r_crop = residuals[:, :, :, top:top + H // 2, left:left + W // 2]

            # 上采样回原始尺寸
            i_crop = nn.functional.interpolate(
                i_crop.flatten(0, 1), size=(H, W), mode='bilinear'
            ).reshape(B, T, C, H, W)
            mv_crop = nn.functional.interpolate(
                mv_crop.flatten(0, 1), size=(H, W), mode='bilinear'
            ).reshape(B, T, 2, H, W)
            r_crop = nn.functional.interpolate(
                r_crop.flatten(0, 1), size=(H, W), mode='bilinear'
            ).reshape(B, T, C, H, W)

            # 预测
            logits = self.model(
                i_crop.to(self.device),
                mv_crop.to(self.device),
                r_crop.to(self.device),
                audio.to(self.device) if audio is not None else None
            )
            probs = torch.softmax(logits, dim=-1)
            all_probs.append(probs)

        # 平均所有裁剪的分数
        return torch.stack(all_probs).mean(dim=0)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """评估模型

        在验证集或测试集上评估模型性能。

        Args:
            dataloader: 数据加载器

        Returns:
            (loss, accuracy) 平均损失和准确率
        """
        self.model.eval()
        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in dataloader:
            i_frames = batch["i_frames"].to(self.device)
            motion_vectors = batch["motion_vectors"].to(self.device)
            residuals = batch["residuals"].to(self.device)
            audio = batch.get("audio")
            if audio is not None:
                audio = audio.to(self.device)
            labels = batch["label"].to(self.device)

            # 前向传播
            logits = self.model(i_frames, motion_vectors, residuals, audio)
            loss = criterion(logits, labels)

            # 统计
            total_loss += loss.item()
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        return total_loss / len(dataloader), 100.0 * correct / total
