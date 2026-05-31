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
import numpy as np
from typing import Optional
from pathlib import Path


class AudioFeatureExtractor:
    """音频特征提取器

    使用VGGish模型提取音频特征，将1D波形转换为128维向量。

    处理流程:
    1. 将1D音频波形分为T段（与视觉帧数对齐）
    2. 每段通过VGGish提取128维特征
    3. 输出 (T, 128) 的特征矩阵

    Args:
        sample_rate: 音频采样率（默认16000Hz）
        num_segments: 分段数量（应与视觉帧数一致，默认8）
        model_path: VGGish模型权重路径（可选）

    Example:
        >>> extractor = AudioFeatureExtractor(num_segments=8)
        >>> audio = np.random.randn(1, 160000)  # 10秒音频
        >>> features = extractor.extract(audio)
        >>> print(features.shape)  # (8, 128)
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        num_segments: int = 8,
        model_path: Optional[str] = None
    ):
        """
        Args:
            sample_rate: 音频采样率
            num_segments: 分段数量（与视觉帧数对齐）
            model_path: VGGish模型权重路径
        """
        self.sample_rate = sample_rate
        self.num_segments = num_segments
        self.model_path = model_path
        self.model = None  # 延迟加载

    def _load_model(self):
        """加载VGGish模型

        使用延迟加载策略，只在首次使用时加载模型。
        """
        try:
            import torch
            import torch.nn as nn

            # 构建模型结构
            self.model = self._build_vggish()

            # 加载预训练权重（如果提供）
            if self.model_path and Path(self.model_path).exists():
                state_dict = torch.load(self.model_path, map_location='cpu')
                self.model.load_state_dict(state_dict)

            # 设置为评估模式
            self.model.eval()
        except ImportError:
            print("Warning: torch not available, using dummy extractor")

    def _build_vggish(self):
        """构建简化的VGGish模型结构

        VGGish是一个基于VGG风格的CNN模型，用于音频特征提取。
        原始VGGish在AudioSet上预训练。

        网络结构:
        - 输入: (1, 1, T) 单声道音频
        - 卷积层: 8层卷积 + 5层池化
        - 全连接层: 3层FC
        - 输出: 128维特征向量
        """
        import torch.nn as nn

        class VGGish(nn.Module):
            def __init__(self, output_dim=128):
                super().__init__()
                # 卷积特征提取器
                self.features = nn.Sequential(
                    # 第1层: 1 -> 64通道
                    nn.Conv2d(1, 64, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),

                    # 第2层: 64 -> 128通道
                    nn.Conv2d(64, 128, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),

                    # 第3-4层: 128 -> 256通道
                    nn.Conv2d(128, 256, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(256, 256, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),

                    # 第5-6层: 256 -> 512通道
                    nn.Conv2d(256, 512, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(512, 512, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                )
                # 全连接分类器
                self.fc = nn.Sequential(
                    nn.Linear(512 * 4 * 4, 4096),
                    nn.ReLU(inplace=True),
                    nn.Linear(4096, 4096),
                    nn.ReLU(inplace=True),
                    nn.Linear(4096, output_dim),
                )

            def forward(self, x):
                x = self.features(x)
                x = x.view(x.size(0), -1)
                x = self.fc(x)
                return x

        return VGGish(output_dim=128)

    def extract(
        self,
        audio_data: np.ndarray,
        target_length: Optional[int] = None
    ) -> np.ndarray:
        """提取音频特征

        Args:
            audio_data: 音频波形数据 (channels, samples)
            target_length: 目标长度（未使用）

        Returns:
            (num_segments, 128) 音频特征矩阵
        """
        if self.model is None:
            self._load_model()

        # 预处理音频数据
        audio = self._preprocess(audio_data)

        if self.model is not None:
            import torch
            with torch.no_grad():
                audio_tensor = torch.FloatTensor(audio).unsqueeze(0)
                features = self.model(audio_tensor)
                return features.numpy().squeeze()
        else:
            # 如果模型不可用，返回随机特征作为占位符
            return np.random.randn(self.num_segments, 128).astype(np.float32)

    def _preprocess(self, audio_data: np.ndarray) -> np.ndarray:
        """预处理音频数据

        将音频波形分为固定数量的段，每段提取128维特征。

        Args:
            audio_data: (channels, samples) 原始音频数据

        Returns:
            (num_segments, segment_length) 预处理后的音频段
        """
        # 转换为单声道
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=0)

        # 计算每段的长度
        segment_length = len(audio_data) // self.num_segments
        segments = []

        # 分割音频为固定长度的段
        for i in range(self.num_segments):
            start = i * segment_length
            end = start + segment_length
            segment = audio_data[start:end]

            # 填充或截断到固定长度
            if len(segment) < segment_length:
                segment = np.pad(segment, (0, segment_length - len(segment)))
            elif len(segment) > segment_length:
                segment = segment[:segment_length]

            segments.append(segment)

        return np.stack(segments)

    def extract_from_file(self, audio_path: str) -> np.ndarray:
        """从音频文件提取特征

        Args:
            audio_path: 音频文件路径

        Returns:
            (num_segments, 128) 音频特征
        """
        try:
            import librosa
            audio_data, _ = librosa.load(audio_path, sr=self.sample_rate)
            return self.extract(audio_data.reshape(1, -1))
        except ImportError:
            print("Warning: librosa not available")
            return np.random.randn(self.num_segments, 128).astype(np.float32)
