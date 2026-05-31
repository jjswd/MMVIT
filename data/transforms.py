"""多模态数据增强模块

对I帧、运动向量、残差应用同步的空间变换。
确保所有视觉模态接受相同的数据增强，保持时空对齐。

论文要求的数据增强:
- resize到(256, 340)
- 随机裁剪到(224, 224)
- 随机水平翻转（Something-Something-V2除外）

注意: 运动向量的水平翻转需要特殊处理，x分量需要取反。

参考: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
"""
import numpy as np
import random
from typing import Tuple


class MultiModalTransform:
    """多模态同步数据增强

    确保所有视觉模态应用相同的空间变换，保持时空对齐。

    Args:
        crop_size: 裁剪尺寸（默认224）
        random_horizontal_flip: 是否随机水平翻转
        random_crop: 是否随机裁剪（False则为中心裁剪）
        flip_ratio: 翻转概率（默认0.5）

    Example:
        >>> transform = MultiModalTransform(crop_size=224, random_horizontal_flip=True)
        >>> i_frames, mvs, residuals = transform(i_frames, mvs, residuals)
    """

    def __init__(self, crop_size: int = 224, random_horizontal_flip: bool = True, random_crop: bool = True, flip_ratio: float = 0.5):
        """
        Args:
            crop_size: 裁剪尺寸（默认224）
            random_horizontal_flip: 是否随机水平翻转
            random_crop: 是否随机裁剪（False则为中心裁剪）
            flip_ratio: 翻转概率（默认0.5）
        """
        self.crop_size = crop_size
        self.random_horizontal_flip = random_horizontal_flip
        self.random_crop = random_crop
        self.flip_ratio = flip_ratio

    def __call__(self, i_frames: np.ndarray, motion_vectors: np.ndarray, residuals: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        应用数据增强

        Args:
            i_frames: (T, C, H, W) I帧
            motion_vectors: (T, 2, H, W) 运动向量
            residuals: (T, C, H, W) 残差

        Returns:
            增强后的 (i_frames, motion_vectors, residuals)
        """
        # 裁剪
        if self.random_crop:
            i_frames, motion_vectors, residuals = self._random_crop(i_frames, motion_vectors, residuals)
        else:
            i_frames, motion_vectors, residuals = self._center_crop(i_frames, motion_vectors, residuals)

        # 水平翻转
        if self.random_horizontal_flip and random.random() < self.flip_ratio:
            i_frames = self._horizontal_flip(i_frames)
            motion_vectors = self._horizontal_flip_mv(motion_vectors)
            residuals = self._horizontal_flip(residuals)

        return i_frames, motion_vectors, residuals

    def _random_crop(self, i_frames, motion_vectors, residuals):
        """随机裁剪

        对所有模态应用相同位置的随机裁剪。
        """
        _, _, H, W = i_frames.shape

        # 生成随机裁剪位置
        top = random.randint(0, H - self.crop_size)
        left = random.randint(0, W - self.crop_size)

        # 应用裁剪
        i_frames = i_frames[:, :, top:top + self.crop_size, left:left + self.crop_size]
        motion_vectors = motion_vectors[:, :, top:top + self.crop_size, left:left + self.crop_size]
        residuals = residuals[:, :, top:top + self.crop_size, left:left + self.crop_size]

        return i_frames, motion_vectors, residuals

    def _center_crop(self, i_frames, motion_vectors, residuals):
        """中心裁剪

        对所有模态应用相同位置的中心裁剪。
        用于验证和测试阶段。
        """
        _, _, H, W = i_frames.shape

        top = (H - self.crop_size) // 2
        left = (W - self.crop_size) // 2

        i_frames = i_frames[:, :, top:top + self.crop_size, left:left + self.crop_size]
        motion_vectors = motion_vectors[:, :, top:top + self.crop_size, left:left + self.crop_size]
        residuals = residuals[:, :, top:top + self.crop_size, left:left + self.crop_size]

        return i_frames, motion_vectors, residuals

    def _horizontal_flip(self, frames):
        """水平翻转图像帧

        Args:
            frames: (T, C, H, W) 图像帧

        Returns:
            (T, C, H, W) 翻转后的帧
        """
        return np.flip(frames, axis=-1).copy()

    def _horizontal_flip_mv(self, motion_vectors):
        """水平翻转运动向量

        运动向量的水平翻转需要特殊处理：
        1. x分量需要取反（因为方向反转了）
        2. 然后进行空间翻转

        Args:
            motion_vectors: (T, 2, H, W) 运动向量

        Returns:
            (T, 2, H, W) 翻转后的运动向量
        """
        mv = motion_vectors.copy()
        # x分量取反
        mv[:, 0, :, :] = -mv[:, 0, :, :]
        # 空间翻转
        return np.flip(mv, axis=-1).copy()


class NormalizeTransform:
    """归一化变换

    使用ImageNet的均值和标准差进行归一化。
    只对I帧和残差应用归一化，运动向量不需要。

    默认参数:
        mean = (0.485, 0.456, 0.406)  # ImageNet RGB均值
        std = (0.229, 0.224, 0.225)   # ImageNet RGB标准差

    Example:
        >>> normalize = NormalizeTransform()
        >>> i_frames, mvs, residuals = normalize(i_frames, mvs, residuals)
    """

    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        """
        Args:
            mean: RGB通道均值
            std: RGB通道标准差
        """
        self.mean = np.array(mean).reshape(1, 3, 1, 1)
        self.std = np.array(std).reshape(1, 3, 1, 1)

    def __call__(self, i_frames, motion_vectors, residuals):
        """
        应用归一化

        Args:
            i_frames: (T, C, H, W) I帧
            motion_vectors: (T, 2, H, W) 运动向量
            residuals: (T, C, H, W) 残差

        Returns:
            归一化后的 (i_frames, motion_vectors, residuals)
        """
        # 归一化I帧和残差
        i_frames = (i_frames - self.mean) / self.std
        residuals = (residuals - self.mean) / self.std

        return i_frames, motion_vectors, residuals
