"""检查点工具模块

提供模型检查点的保存和加载功能。
检查点包含:
- 模型参数
- 优化器状态
- 当前epoch数
- 验证准确率

用于:
- 训练过程中保存模型
- 训练中断后恢复
- 加载预训练模型进行推理

参考: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
"""
import torch
from pathlib import Path
from typing import Tuple


def save_checkpoint(epoch: int, model_state: dict, optimizer_state: dict, val_acc: float, save_dir: str, is_best: bool = False):
    """保存检查点

    Args:
        epoch: 当前epoch数
        model_state: 模型状态字典 (model.state_dict())
        optimizer_state: 优化器状态字典 (optimizer.state_dict())
        val_acc: 验证准确率
        save_dir: 保存目录
        is_best: 是否为最佳模型

    文件命名:
        - checkpoint_epoch_{N}.pt: 第N个epoch的检查点
        - best_model.pt: 最佳模型
    """
    # 创建保存目录
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # 构建检查点字典
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model_state,
        'optimizer_state_dict': optimizer_state,
        'val_acc': val_acc,
    }

    # 保存当前epoch的检查点
    path = Path(save_dir) / f'checkpoint_epoch_{epoch+1}.pt'
    torch.save(checkpoint, path)

    # 如果是最佳模型，额外保存一份
    if is_best:
        best_path = Path(save_dir) / 'best_model.pt'
        torch.save(checkpoint, best_path)


def load_checkpoint(checkpoint_path: str, model, optimizer=None) -> Tuple[int, float]:
    """加载检查点

    Args:
        checkpoint_path: 检查点文件路径
        model: 要加载参数的模型
        optimizer: 可选的优化器

    Returns:
        (epoch, val_acc): 加载的epoch数和验证准确率

    Example:
        >>> model = MMViT(num_classes=101)
        >>> optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        >>> epoch, acc = load_checkpoint('best_model.pt', model, optimizer)
        >>> print(f"Loaded from epoch {epoch}, accuracy: {acc:.2f}%")
    """
    # 加载检查点（支持CPU加载）
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # 加载模型参数
    model.load_state_dict(checkpoint['model_state_dict'])

    # 加载优化器状态（如果提供）
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return checkpoint.get('epoch', 0), checkpoint.get('val_acc', 0.0)
