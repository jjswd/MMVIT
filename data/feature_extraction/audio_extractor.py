"""音频特征提取模块

使用预训练的VGGish模型将音频波形转换为128维特征向量。
论文中使用VGGish提取音频特征，然后通过线性层投影到与视觉token相同的维度。

VGGish模型:
- 输入: 音频波形 (1, 1, T)
- 输出: 128维特征向量
- 基于VGG风格的CNN架构

论文公式 (4):
    z^A_{(t)} = E^A · Φ(A_{(t)}) + PE^A
    其中Φ是VGGish模型

参考: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
"""
import math

import numpy as np
from typing import Optional
from data.vggish.get_audio_features import run_vggish_batch


class AudioFeatureExtractor:
    """音频特征提取器

    使用VGGish模型提取音频特征，将1D波形转换为128维向量。

    处理流程:
    1. 将1D音频波形分为T段（与视觉帧数对齐）
    2. 每段通过VGGish提取128维特征
    3. 输出 (T, 128) 的特征矩阵

    Args:
        num_segments: 分段数量（与视觉帧数对齐）
        vggish_model_path: VGGish模型预训练权重路径
        vggish_pca_params: VGGish pca params

    Example:
        >>> extractor = AudioFeatureExtractor(num_segments=8)
        >>> audio = np.random.randn(160000, 1)  # 10秒音频
        >>> features = extractor.extract(audio)
        >>> print(features.shape)  # (8, 128)
    """

    def __init__(
        self,
        num_segments: int = 8,
        vggish_model_path: str = "data/vggish/vggish_model.ckpt",
        vggish_pca_params: str = "data/vggish/vggish_pca_params.npz",
    ):
        """
        Args:
            num_segments: 分段数量（与视觉帧数对齐）
            vggish_model_path: VGGish模型预训练权重路径
            vggish_pca_params: VGGish pca params
        """
        self.vggish_model_path = vggish_model_path
        self.vggish_pca_params = vggish_pca_params
        self.num_segments = num_segments

    def extract(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
    ) -> np.ndarray:
        """提取音频特征

        Args:
            audio_data: 音频波形数据 (channels, samples)
            sample_rate: 原始音频采样率

        Returns:
            (num_segments, 128) 音频特征矩阵
        """

        audio_data = self._split_audio_into_segments(audio_data, self.num_segments)
        audio_features = run_vggish_batch(audio_data, self.vggish_model_path, self.vggish_pca_params, sample_rate)
        audio_features = np.asarray(ad.mean(axis=0) for ad in audio_features)

        return audio_features

    def _split_audio_into_segments(self, waveform: np.ndarray, num_segments: int) -> np.ndarray:
        """
        把波形拆分成num_segments块，最后一个块是零填充。
        """
        if waveform.ndim != 2:
            raise ValueError("waveform must be 2-D")
        n, c = waveform.shape
        if n == 0:
            raise ValueError("Empty waveform")
        seg_len = int(math.ceil(n / num_segments))
        out = np.zeros((num_segments, seg_len, c), dtype=np.float32)
        # out = []
        for i in range(num_segments):
            s = i * seg_len
            e = min((i + 1) * seg_len, n)
            if s < n:
                out[i, : e - s] = waveform[s:e]
        return out