"""训练器模块

实现MM-ViT的完整训练流程，包括：
1. 训练循环（前向传播、反向传播、参数更新）
2. 验证循环（模型评估）
3. 学习率调度
4. 检查点保存和加载
5. 混合精度训练支持

论文训练配置:
- 优化器: SGD
- 学习率: 0.5
- 批量大小: 8
- 学习率调度: 验证精度停滞时除以10
- 混合精度: 支持

参考: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from typing import Optional

from models.mmvit import MMViT
from configs.train_config import TrainConfig
from utils.checkpoint import save_checkpoint, load_checkpoint
from utils.logger import setup_logger


class Trainer:
    """MM-ViT训练器

    管理模型训练的完整生命周期。

    Args:
        model: MM-ViT模型实例
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        config: 训练配置
        logger: 日志记录器

    Example:
        >>> model = MMViT(num_classes=101)
        >>> train_loader, val_loader = get_dataloaders(...)
        >>> config = TrainConfig(epochs=100, lr=0.5)
        >>> trainer = Trainer(model, train_loader, val_loader, config)
        >>> trainer.train()
    """

    def __init__(self, model: MMViT, train_loader: DataLoader, val_loader: DataLoader, config: TrainConfig, logger=None):
        """
        Args:
            model: MM-ViT模型实例
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            config: 训练配置
            logger: 日志记录器
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.logger = logger or setup_logger("trainer")

        # 设备配置
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # 优化器: SGD with momentum
        self.optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay
        )

        # 学习率调度: 验证精度停滞时降低学习率
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=config.lr_factor,
            patience=config.lr_patience, min_lr=config.min_lr
        )

        # 损失函数: 交叉熵损失
        self.criterion = nn.CrossEntropyLoss()

        # 混合精度训练
        self.scaler = GradScaler() if config.use_amp else None

        # 记录最佳准确率
        self.best_acc = 0.0

    def train(self):
        """训练循环

        执行完整的训练流程：
        1. 训练一个epoch
        2. 验证
        3. 更新学习率
        4. 保存检查点
        """
        for epoch in range(self.config.epochs):
            # 训练
            train_loss, train_acc = self._train_epoch(epoch)

            # 验证
            val_loss, val_acc = self._validate(epoch)

            # 更新学习率
            self.scheduler.step(val_acc)

            # 保存最佳模型
            if val_acc > self.best_acc:
                self.best_acc = val_acc
                self._save_checkpoint(epoch, val_acc, is_best=True)

            # 定期保存检查点
            if (epoch + 1) % self.config.save_every == 0:
                self._save_checkpoint(epoch, val_acc)

            # 记录训练信息
            self.logger.info(
                f"Epoch [{epoch+1}/{self.config.epochs}] "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% "
                f"Best Acc: {self.best_acc:.2f}%"
            )

    def _train_epoch(self, epoch: int):
        """训练一个epoch

        Args:
            epoch: 当前epoch数

        Returns:
            (avg_loss, accuracy) 平均损失和准确率
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, batch in enumerate(self.train_loader):
            # 将数据移到GPU
            i_frames = batch["i_frames"].to(self.device)
            motion_vectors = batch["motion_vectors"].to(self.device)
            residuals = batch["residuals"].to(self.device)
            audio = batch["audio"].to(self.device)
            labels = batch["label"].to(self.device)

            # 清零梯度
            self.optimizer.zero_grad()

            # 混合精度训练
            if self.config.use_amp:
                with autocast():
                    outputs = self.model(i_frames, motion_vectors, residuals, audio)
                    loss = self.criterion(outputs, labels)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(i_frames, motion_vectors, residuals, audio)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

            # 统计
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        return total_loss / len(self.train_loader), 100.0 * correct / total

    @torch.no_grad()
    def _validate(self, epoch: int):
        """验证

        Args:
            epoch: 当前epoch数

        Returns:
            (avg_loss, accuracy) 平均损失和准确率
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in self.val_loader:
            i_frames = batch["i_frames"].to(self.device)
            motion_vectors = batch["motion_vectors"].to(self.device)
            residuals = batch["residuals"].to(self.device)
            audio = batch["audio"].to(self.device)
            labels = batch["label"].to(self.device)

            outputs = self.model(i_frames, motion_vectors, residuals, audio)
            loss = self.criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        return total_loss / len(self.val_loader), 100.0 * correct / total

    def _save_checkpoint(self, epoch: int, val_acc: float, is_best: bool = False):
        """保存检查点"""
        save_checkpoint(
            epoch, self.model.state_dict(), self.optimizer.state_dict(),
            val_acc, self.config.save_dir, is_best
        )

    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点

        Args:
            checkpoint_path: 检查点文件路径

        Returns:
            (epoch, val_acc) 加载的epoch和验证准确率
        """
        epoch, val_acc = load_checkpoint(checkpoint_path, self.model, self.optimizer)
        self.logger.info(f"Loaded checkpoint from epoch {epoch}, val_acc: {val_acc:.2f}%")
        return epoch, val_acc
