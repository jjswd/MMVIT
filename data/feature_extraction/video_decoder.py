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
import cv2
from av.video.frame import PictureType
from typing import List, Tuple, Any, Dict
import math
from data.vggish.get_audio_features import run_vggish_batch

class CompressedVideoDecoder:
    """压缩视频解码器

    使用PyAV库从压缩视频中提取多模态特征。
    PyAV是FFmpeg的Python绑定，支持高效的视频解码。

    运动向量提取:
    - 使用FFmpeg的-flags2 +export_mvs参数
    - 运动向量描述了P帧中每个宏块相对于参考帧的位移

    残差帧提取:
    - P帧的残差是预测帧与实际帧的差异
    - 通过解码P帧直接获取残差信息

    Args:
        target_size: 目标尺寸 (H, W)，论文使用 (256, 340)
        use_ffmpeg_mv: 是否使用FFmpeg提取运动向量（需要安装FFmpeg）

    Example:
        >>> decoder = CompressedVideoDecoder(target_size=(256, 340))
        >>> features = decoder.decode_video("video.mp4", num_frames=8)
        >>> print(features["i_frames"].shape)  # (8, 256, 340, 3)
        >>> print(features["motion_vectors"].shape)  # (8, 256, 340, 2)
    """

    def __init__(self, target_size: Tuple[int, int] = (256, 340), use_ffmpeg_mv: bool = True):
        self.target_size = target_size
        self.use_ffmpeg_mv = use_ffmpeg_mv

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
        stream = container.streams.video[0]
        # 启动运动矢量导出
        stream.codec_context.flags2 |= av.codec.context.Flags2.export_mvs

        ref_frame = None  # 按解码顺序缓存的参考帧
        key_frames = []
        motion_vectors = []
        residuals = []
        for packet in container.demux(stream):
            for frame in packet.decode():
                # 提取rgb三通道，并resize到target_size
                y_plane = self._resize_frame(frame.to_ndarray(format="rgb24"))  # 当前帧数据 H, W, C
                # y_plane = np.transpose(y_plane, (2, 0, 1))
                pict_type = frame.pict_type  # 'I', 'P'
                is_i = (pict_type == av.video.frame.PictureType.I)

                mvs = []
                if not is_i:
                    mvs = self._extract_motion_vectors(frame)
                else:
                    key_frames.append(y_plane.astype(np.float32))

                # 计算运动矢量和残差
                if not is_i:
                    pred_y, motion_vector = self._motion_compensate(ref_frame, mvs, y_plane.shape)
                    residual = y_plane.astype(np.float32) - pred_y
                    motion_vectors.append(motion_vector)
                    residuals.append(residual)

                # 更新参考帧缓冲区（I、P 帧可作为后续帧的参考）
                ref_frame = y_plane.copy()

        sampled_key_frames = self._uniform_sample_indices(key_frames, num_frames)  # T H W C
        sampled_motion_vectors = self._uniform_sample_indices(motion_vectors, num_frames)
        sampled_residuals = self._uniform_sample_indices(residuals, num_frames)
        # 解码音频流
        audio_data = None
        sample_rate = None
        if return_audio and container.streams.audio:
            audio_data, sample_rate = self._decode_audio(container, num_frames)

        container.close()

        return {
            "i_frames": sampled_key_frames,
            "motion_vectors": sampled_motion_vectors,
            "residuals": sampled_residuals,
            "audio": audio_data,
            "audio_sample_rate": sample_rate
        }

    def _motion_compensate(self, ref_y: np.ndarray | None, mvs: list, shape: tuple) -> Tuple[np.ndarray, np.ndarray]:
        """
        使用运动矢量列表从参考帧构建预测帧（仅处理 source == -1 的前向矢量）。
        """
        H_cur, W_cur, _ = shape
        if not ref_y:
            return np.zeros(shape, dtype=np.float32), np.zeros((H_cur, W_cur, 2), dtype=np.float32)
        pred = np.zeros(shape, dtype=np.float32)
        # 初始化为参考帧（处理 skip 块，默认运动矢量为 0）
        H_ref, W_ref, _ = ref_y.shape
        H_cur, W_cur, _ = shape
        motion_vector = np.zeros((H_cur, W_cur, 2), dtype=np.float32)
        # 直接复制参考帧，超出当前尺寸的部分会被裁剪
        pred[:min(H_ref, H_cur), :min(W_ref, W_cur)] = ref_y[:min(H_ref, H_cur), :min(W_ref, W_cur)]

        for mv in mvs:
            src_x, src_y = mv["src_x"], mv["src_y"]
            dst_x, dst_y = mv["dst_x"], mv["dst_y"]
            mx, my = (mv["motion_x"]), (mv["motion_y"])
            mw, mh = mv["w"], mv["h"]
            scale = float(mv["motion_scale"])
            if mv["source"] != -1:  # 仅支持前向参考 修改：有待商榷
                continue

            # 计算参考块浮点坐标（运动矢量单位：1/4 像素）
            # ref_x = src_x - mx / scale
            # ref_y_pos = src_y - my / scale
            # 提取插值块
            # block = extract_subpel_block(ref_y, ref_x, ref_y_pos, mw, mh)
            # 填入预测帧
            dst_y_start = max(dst_y - mh // 2, 0)
            dst_x_start = max(dst_x - mw // 2, 0)
            dst_y_end = min(dst_y + mh // 2, H_cur)
            dst_x_end = min(dst_x + mw // 2, W_cur)
            src_y_start = max(src_y - mh // 2, 0)
            src_x_start = max(src_x - mw // 2, 0)
            src_y_end = min(src_y + mh // 2, H_cur)
            src_x_end = min(src_x + mw // 2, W_cur)
            pred[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = ref_y[src_y_start:src_y_end, src_x_start:src_x_end]
            # 处理运动矢量
            motion_vector[dst_y_start:dst_y_end, dst_x_start:dst_x_end, 0] = mx / scale
            motion_vector[dst_y_start:dst_y_end, dst_x_start:dst_x_end, 1] = my / scale

        return pred, motion_vector

    def _uniform_sample_indices(self, obj: list, num_segments: int) -> np.ndarray:
        """
        均匀时间采样：将视频分为 N 段，每段取中间一帧
        若帧数不足，则循环重复
        """
        num_frames = len(obj)
        obj = np.asarray(obj)
        if num_frames <= 0 or num_segments <= 0:
            raise ValueError("帧数和片段数必须为正数")

        if num_frames >= num_segments:
            edges = np.linspace(0, num_frames, num_segments + 1, dtype=np.int64)
            idx = []
            for i in range(num_segments):
                s, e = int(edges[i]), int(edges[i + 1])
                if e <= s:
                    idx.append(min(s, num_frames - 1))
                else:
                    idx.append(int((s + e - 1) // 2))
            idx = np.asarray(idx, dtype=np.int64)
        else:
            # 帧数不足时重复采样
            reps = int(math.ceil(num_segments / num_frames))
            idx = np.tile(np.arange(num_frames, dtype=np.int64), reps)[:num_segments]

        return obj[idx]

    def _extract_motion_vectors(
        self,
        frame: av.VideoFrame,
    ) -> List[Dict[str, Any]]:
        """
            使用pyav的side_data提取mvs
        Args:
            frame: 视频某一帧

        Returns:
            运动向量列表，每个元素为 包含运动矢量信息的字典
        """
        mvs = []

        side_data = frame.side_data.get("MOTION_VECTORS")
        # print(side_data.shape)
        if side_data:
            for mv in side_data:
                # Motion vector src_x = dst_x + motion_x / motion_scale src_y = dst_y + motion_y / motion_scale.
                mvs.append({
                    "source": mv.source,  # 为负值代表参考过去，为正值代表参考未来
                    "src_x": mv.src_x,
                    "src_y": mv.src_y,
                    "dst_x": mv.dst_x,
                    "dst_y": mv.dst_y,
                    "motion_x": mv.motion_x,
                    "motion_y": mv.motion_y,
                    "motion_scale": mv.motion_scale,
                    "w": mv.w,
                    "h": mv.h
                })


        return mvs

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        """调整帧尺寸

        使用保持宽高比的缩放，然后中心裁剪到目标尺寸。

        Args:
            frame: (H, W, 3) 输入帧

        Returns:
            (target_H, target_W, 3) 调整后的帧
        """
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

    def _decode_audio(self, container, num_segments):
        """解码音频流

        Args:
            container: PyAV容器对象
            num_segments: 分段数
        Returns:
            (num_segments, VGGish_features: 128) 音频波形数据
        """
        audio_samples = []
        sample_rate = container.streams.audio[0].sample_rate
        for audio_frame in container.decode(audio=0):
            # frame.to_ndarray() 返回 shape=(声道数, 样本数)
            a_samples = audio_frame.to_ndarray()

            # 转置为 shape=(样本数, 声道数)
            # 添加到列表
            audio_samples.append(a_samples.T)

        # 合并所有帧
        audio_data = np.concatenate(audio_samples, axis=0)

        return audio_data, sample_rate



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

if __name__ == "__main__":
    decoder = CompressedVideoDecoder()
    result = decoder.decode_video("红旗.avi")
    print(result)