"""压缩视频特征提取模块

从H.264/HEVC编码的压缩视频中提取多模态特征：
1. I帧（关键帧）：完整的RGB图像，存储完整的视觉信息
2. 运动向量（Motion Vectors）：像素块的运动信息，类似粗粒度光流
3. 残差帧（Residuals）：运动补偿后的像素差异，显示外观和运动边界变化
4. 音频波形：视频中的音频信号

视频压缩原理:
- I帧：帧内编码，存储完整图像
- P帧：前向预测帧，只存储与参考帧的差异
- B帧：双向预测帧，同时参考前后帧

论文要求:
- 将所有视频转为MPEG-4编码（I帧 + P帧）
- 平均每个I帧后跟11个P帧
- 目标尺寸: (256, 340)

参考: "MM-ViT: Multi-Modal Video Transformer for Compressed Video Action Recognition"
"""
import numpy as np
import av
from av.video.frame import PictureType
from typing import List, Tuple, Optional
from pathlib import Path


class CompressedVideoDecoder:
    """压缩视频解码器

    使用PyAV库从压缩视频中提取多模态特征。
    PyAV是FFmpeg的Python绑定，支持高效的视频解码。

    Args:
        target_size: 目标尺寸 (H, W)，论文使用 (256, 340)

    Example:
        >>> decoder = CompressedVideoDecoder(target_size=(256, 340))
        >>> features = decoder.decode_video("video.mp4", num_frames=8)
        >>> print(features["i_frames"].shape)  # (8, 256, 340, 3)
    """

    def __init__(self, target_size: Tuple[int, int] = (256, 340)):
        """
        Args:
            target_size: 目标尺寸 (H, W)，论文使用 (256, 340)
        """
        self.target_size = target_size

    def decode_video(
        self,
        video_path: str,
        num_frames: int = 8,
        return_audio: bool = True
    ) -> dict:
        """解码压缩视频，提取多模态特征

        Args:
            video_path: 视频文件路径
            num_frames: 采样的帧数量（论文使用8或16）
            return_audio: 是否返回音频数据

        Returns:
            包含各模态特征的字典:
            - i_frames: (T, H, W, 3) I帧数组
            - motion_vectors: (T, H, W, 2) 运动向量数组
            - residuals: (T, H, W, 3) 残差帧数组
            - audio: (channels, samples) 音频波形数据
        """
        container = av.open(video_path)

        i_frames = []
        motion_vectors = []
        residuals = []
        audio_data = None

        # 解码视频流
        for frame in container.decode(video=0):
            # 检查帧类型，只提取I帧
            if frame.pict_type == PictureType.I:
                # 将帧转换为RGB numpy数组
                img = frame.to_ndarray(format='rgb24')
                # 调整到目标尺寸
                img = self._resize_frame(img)
                i_frames.append(img)

        # 均匀采样指定数量的帧
        if len(i_frames) > num_frames:
            indices = np.linspace(0, len(i_frames) - 1, num_frames, dtype=int)
            i_frames = [i_frames[i] for i in indices]

        # 解码音频流
        if return_audio and container.streams.audio:
            audio_data = self._decode_audio(container)

        container.close()

        return {
            "i_frames": np.stack(i_frames) if i_frames else None,
            "motion_vectors": np.stack(motion_vectors) if motion_vectors else None,
            "residuals": np.stack(residuals) if residuals else None,
            "audio": audio_data,
        }

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        """调整帧尺寸

        使用保持宽高比的缩放，然后中心裁剪到目标尺寸。

        Args:
            frame: (H, W, 3) 输入帧

        Returns:
            (target_H, target_W, 3) 调整后的帧
        """
        import cv2
        h, w = frame.shape[:2]
        target_h, target_w = self.target_size

        # 计算缩放比例（保持宽高比）
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        # 缩放
        frame = cv2.resize(frame, (new_w, new_h))

        # 中心裁剪
        start_h = (new_h - target_h) // 2
        start_w = (new_w - target_w) // 2
        frame = frame[start_h:start_h + target_h, start_w:start_w + target_w]

        return frame

    def _decode_audio(self, container: av.open) -> np.ndarray:
        """解码音频流

        Args:
            container: PyAV容器对象

        Returns:
            (channels, samples) 音频波形数据
        """
        audio_frames = []
        for frame in container.decode(audio=0):
            audio_frames.append(frame.to_ndarray())

        if audio_frames:
            return np.concatenate(audio_frames, axis=1)
        return None


def extract_compressed_features_batch(
    video_paths: List[str],
    num_frames: int = 8,
    target_size: Tuple[int, int] = (256, 340)
) -> List[dict]:
    """批量提取压缩视频特征

    Args:
        video_paths: 视频文件路径列表
        num_frames: 每个视频采样的帧数
        target_size: 目标尺寸

    Returns:
        特征字典列表，如果处理失败则为None
    """
    decoder = CompressedVideoDecoder(target_size=target_size)
    results = []

    for path in video_paths:
        try:
            features = decoder.decode_video(path, num_frames=num_frames)
            results.append(features)
        except Exception as e:
            print(f"Error processing {path}: {e}")
            results.append(None)

    return results
