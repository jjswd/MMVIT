"""数据集基类模块

提供多模态视频数据集的统一接口。
子类需要实现_load_metadata和_get_sample_info方法。

论文要求的数据格式:
- I帧: (T, 3, H, W) RGB图像，归一化到[0, 1]
- 运动向量: (T, 2, H, W) x和y方向的运动
- 残差: (T, 3, H, W) 运动补偿后的差异
- 音频: (T, 128) VGGish特征

数据预处理:
- resize到(256, 340)
- 随机裁剪到(224, 224)
- 随机水平翻转（SSv2除外）

参考: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
"""
import os
import numpy as np
from torch.utils.data import Dataset
from typing import Tuple, Optional
from pathlib import Path

from data.feature_extraction.video_decoder import CompressedVideoDecoder
from data.feature_extraction.audio_extractor import AudioFeatureExtractor


class BaseDataset(Dataset):
    """多模态视频数据集基类

    提供统一的数据加载接口，子类需实现元数据加载逻辑。

    Args:
        root_dir: 数据集根目录
        split: 数据集划分 (train/val/test)
        num_frames: 采样的帧数量（论文使用8或16）
        target_size: 目标尺寸 (H, W)
        crop_size: 裁剪尺寸（默认224）
        use_audio: 是否使用音频模态
        transform: 数据增强变换

    子类必须实现:
        - _load_metadata(): 加载数据集元数据
        - _get_sample_info(index): 获取单个样本信息
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        num_frames: int = 8,
        target_size: Tuple[int, int] = (256, 340),
        crop_size: int = 224,
        use_audio: bool = True,
        transform=None
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.num_frames = num_frames
        self.target_size = target_size
        self.crop_size = crop_size
        self.use_audio = use_audio
        self.transform = transform

        # 初始化特征提取器
        self.video_decoder = CompressedVideoDecoder(target_size=target_size)
        self.audio_extractor = AudioFeatureExtractor(num_segments=num_frames) # 修改: 传参修改

        # 数据列表和类别映射
        self.samples = []  # 存储所有样本信息
        self.class_to_idx = {}  # 类别名到索引的映射

        # 加载元数据
        self._load_metadata()

    def _load_metadata(self):
        """加载数据集元数据

        子类必须实现此方法，填充self.samples和self.class_to_idx。
        """
        raise NotImplementedError

    def _get_sample_info(self, index: int) -> dict:
        """获取单个样本的信息

        子类必须实现此方法。

        Args:
            index: 样本索引

        Returns:
            包含video_path, label等信息的字典
        """
        raise NotImplementedError

    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        """获取单个样本

        Args:
            index: 样本索引

        Returns:
            包含以下字段的字典:
            - i_frames: (T, C, H, W) I帧
            - motion_vectors: (T, 2, H, W) 运动向量
            - residuals: (T, C, H, W) 残差
            - audio: (T, 128) 音频特征
            - label: int 类别标签
        """
        # 获取样本信息
        sample_info = self._get_sample_info(index)
        video_path = sample_info["video_path"]
        label = sample_info["label"]

        # 解码视频，提取多模态特征
        video_data = self.video_decoder.decode_video(
            video_path, num_frames=self.num_frames, return_audio=self.use_audio
        )

        # 处理各模态
        i_frames = self._process_frames(video_data["i_frames"])
        motion_vectors = self._process_motion_vectors(video_data["motion_vectors"])
        residuals = self._process_residuals(video_data["residuals"])
        audio = self._process_audio(video_data["audio"], video_data["audio_sample_rate"])

        # 应用数据增强
        if self.transform is not None:
            i_frames, motion_vectors, residuals = self.transform(
                i_frames, motion_vectors, residuals
            )

        return {
            "i_frames": i_frames,
            "motion_vectors": motion_vectors,
            "residuals": residuals,
            "audio": audio,
            "label": label,
        }

    def _process_frames(self, frames: Optional[np.ndarray]) -> np.ndarray:
        """处理I帧

        Args:
            frames: (T, H, W, 3) 或 None

        Returns:
            (T, 3, H, W) 归一化到[0, 1]的帧
        """
        if frames is None:
            return np.zeros((self.num_frames, 3, self.crop_size, self.crop_size), dtype=np.float32)
        # 转换维度顺序: (T, H, W, C) -> (T, C, H, W)
        frames = np.transpose(frames, (0, 3, 1, 2))
        # 归一化到[0, 1]
        return frames.astype(np.float32) / 255.0

    def _process_motion_vectors(self, mvs: Optional[np.ndarray]) -> np.ndarray:
        """处理运动向量

        Args:
            mvs: (T, H, W, 2) 或 None

        Returns:
            (T, 2, H, W) 运动向量
        """
        if mvs is None:
            return np.zeros((self.num_frames, 2, self.crop_size, self.crop_size), dtype=np.float32)
        if mvs.ndim == 4:
            mvs = np.transpose(mvs, (0, 3, 1, 2))
        return mvs.astype(np.float32)

    def _process_residuals(self, residuals: Optional[np.ndarray]) -> np.ndarray:
        """处理残差

        Args:
            residuals: (T, H, W, 3) 或 None

        Returns:
            (T, 3, H, W) 归一化到[0, 1]的残差
        """
        if residuals is None:
            return np.zeros((self.num_frames, 3, self.crop_size, self.crop_size), dtype=np.float32)
        residuals = np.transpose(residuals, (0, 3, 1, 2))
        return residuals.astype(np.float32) / 255.0

    def _process_audio(self, audio: Optional[np.ndarray], sample_rate) -> np.ndarray:
        """处理音频特征

        Args:
            audio: 音频波形数据
            sample_rate: 音频采样率
        Returns:
            (T, 128) VGGish音频特征
        """
        if audio is None:
            return np.zeros((self.num_frames, 128), dtype=np.float32)
        # 提取VGGish特征
        features = self.audio_extractor.extract(audio, sample_rate)
        # 确保形状正确
        if features.shape[0] != self.num_frames or features.shape[1] != 128:
            return np.zeros((self.num_frames, 128), dtype=np.float32)
        return features.astype(np.float32)
