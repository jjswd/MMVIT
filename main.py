"""MM-ViT主入口脚本

提供命令行接口，支持训练和评估两种模式。

使用方法:
    # 训练
    python main.py --mode train --data_root ./data/datasets/ucf101 --epochs 100

    # 评估
    python main.py --mode eval --checkpoint ./checkpoints/best_model.pt

    # 使用不同模型变体
    python main.py --mode train --variant III --cross_modal merged

论文默认配置:
    - 模型变体: MM-ViT III
    - 跨模态注意力: Merged-Attention
    - 数据集: UCF-101
    - 批量大小: 8
    - 学习率: 0.5
    - 训练轮数: 100

参考: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
"""
import argparse
import torch
from configs.train_config import TrainConfig
from models.mmvit import MMViT
from data.datasets.ucf101_dataset import get_ucf101_dataloaders
from train.trainer import Trainer
from inference.predictor import Predictor
from utils.logger import setup_logger


def parse_args():
    """解析命令行参数

    Returns:
        argparse.Namespace: 解析后的参数
    """
    parser = argparse.ArgumentParser(description='MM-ViT: Multi-Modal Video Transformer')

    # 运行模式
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'eval'],
                        help='运行模式: train或eval')

    # 数据集配置
    parser.add_argument('--dataset', type=str, default='ucf101',
                        help='数据集名称 (ucf101, ssv2, kinetics600)')
    parser.add_argument('--data_root', type=str, default='./data/datasets/ucf101',
                        help='数据集根目录')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批量大小 (论文默认8)')
    parser.add_argument('--num_frames', type=int, default=8,
                        help='采样的帧数 (论文使用8或16)')

    # 训练配置
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.5,
                        help='学习率 (论文默认0.5)')
    parser.add_argument('--num_classes', type=int, default=101,
                        help='分类类别数 (UCF-101=101, SSv2=174, Kinetics-600=600)')

    # 模型配置
    parser.add_argument('--variant', type=str, default='III',
                        choices=['I', 'II', 'III', 'IV'],
                        help='模型变体 (推荐III)')
    parser.add_argument('--cross_modal', type=str, default='merged',
                        choices=['merged', 'co', 'shift_merge'],
                        help='跨模态注意力类型 (推荐merged)')
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help='使用ImageNet-21K预训练权重')

    # 检查点配置
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='检查点文件路径')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='检查点保存目录')
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备 (cuda或cpu)')

    return parser.parse_args()


def build_model(args):
    """构建MM-ViT模型

    Args:
        args: 命令行参数

    Returns:
        MMViT: 模型实例
    """
    return MMViT(
        variant=args.variant,
        cross_modal_attn=args.cross_modal,
        pretrained=args.pretrained,
        num_classes=args.num_classes,
        num_temporal_frames=args.num_frames,
        embed_dim=768,   # ViT-B的嵌入维度
        num_heads=12,    # ViT-B的注意力头数
        num_layers=12    # ViT-B的Transformer层数
    )


def train(args):
    """训练模型

    Args:
        args: 命令行参数
    """
    logger = setup_logger("mmvit_train")
    logger.info("Starting training...")

    # 构建模型
    model = build_model(args)

    # 加载数据
    train_loader, val_loader, _ = get_ucf101_dataloaders(
        root_dir=args.data_root,
        batch_size=args.batch_size,
        num_frames=args.num_frames
    )

    # 训练配置
    config = TrainConfig(
        dataset=args.dataset,
        learning_rate=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_dir=args.save_dir,
        device=args.device
    )

    # 创建训练器
    trainer = Trainer(model, train_loader, val_loader, config, logger)

    # 加载检查点（如果提供）
    if args.checkpoint:
        trainer.load_checkpoint(args.checkpoint)

    # 开始训练
    trainer.train()
    logger.info("Training completed!")


def evaluate(args):
    """评估模型

    Args:
        args: 命令行参数
    """
    logger = setup_logger("mmvit_eval")
    logger.info("Starting evaluation...")

    # 构建模型
    model = build_model(args)

    # 加载数据
    _, val_loader, _ = get_ucf101_dataloaders(
        root_dir=args.data_root,
        batch_size=args.batch_size,
        num_frames=args.num_frames
    )

    # 创建推理器
    predictor = Predictor(model, device=args.device)

    # 加载检查点
    if args.checkpoint:
        from utils.checkpoint import load_checkpoint
        load_checkpoint(args.checkpoint, model)

    # 评估
    loss, acc = predictor.evaluate(val_loader)
    logger.info(f"Evaluation - Loss: {loss:.4f}, Accuracy: {acc:.2f}%")


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "train":
        train(args)
    elif args.mode == "eval":
        evaluate(args)
