"""日志工具模块

提供统一的日志记录功能，支持：
1. 控制台输出
2. 文件输出
3. 自定义日志格式

日志格式:
    2024-01-01 12:00:00 - trainer - INFO - Epoch [1/100] Train Loss: 2.3456

参考: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
"""
import logging
import sys
from pathlib import Path


def setup_logger(name: str, log_file: str = None, level: int = logging.INFO) -> logging.Logger:
    """设置日志记录器

    Args:
        name: 日志记录器名称
        log_file: 日志文件路径（可选）
        level: 日志级别（默认INFO）

    Returns:
        配置好的日志记录器

    Example:
        >>> logger = setup_logger("trainer", log_file="./logs/train.log")
        >>> logger.info("Starting training...")
    """
    # 创建日志记录器
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 日志格式
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件输出（如果指定）
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
