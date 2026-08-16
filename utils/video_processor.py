"""
视频处理工具 - utils/video_processor.py
=========================================
职责：
  封装视频读取、逐帧处理、FFmpeg 重编码的完整流程。
  业务逻辑（推理、关键点提取）由外部回调注入，本模块仅处理 I/O。

设计模式：
  使用回调函数（Callable）注入帧处理逻辑，
  使视频 I/O 与推理逻辑完全解耦，便于单独测试。

使用示例::

    def my_processor(frame_bgr, frame_idx):
        result = predictor.infer_frame(frame_bgr, ...)
        return result.annotated_frame_bgr, result

    vp = VideoProcessor()
    out_path, frame_results = vp.process(
        video_path="input.mp4",
        frame_callback=my_processor,
        output_path="output.mp4",
    )
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from typing import Callable, Optional, Any

import cv2

from config import FFMPEG_PATH

logger = logging.getLogger(__name__)

# 回调签名：(frame_bgr: np.ndarray, frame_index: int) -> (annotated_bgr, extra_data)
FrameCallback = Callable[[Any, int], tuple[Any, Any]]


class VideoProcessor:
    """视频逐帧处理器，优先使用 FFmpeg pipe 直接编码 H.264 以保证色彩准确。"""

    def process(
        self,
        video_path:        str,
        frame_callback:    FrameCallback,
        output_path:       str,
        every_n_frames:    int = 1,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> tuple[str, list[Any]]:
        """
        Process video frame-by-frame with callback-injected inference.

        Args:
            video_path:       absolute path to input video
            frame_callback:   (frame_bgr, frame_idx) -> (annotated_bgr, extra)
            output_path:      absolute output path (.mp4)
            every_n_frames:   call callback and collect extras every N frames
            progress_callback: optional callable(pct: float, message: str) for UI progress

        Returns:
            (output_path, extras_list)
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在：{video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise OSError(f"无法打开视频文件：{video_path}")

        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info("视频信息：%dx%d @ %.1f fps，共 %d 帧", width, height, fps, total)

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        use_ffmpeg = os.path.exists(FFMPEG_PATH)

        if use_ffmpeg:
            # ── 方案 A：FFmpeg pipe 直接写入 H.264（色彩无损） ──
            output_path, extras = self._process_ffmpeg_pipe(
                cap, video_path, output_path, width, height, fps,
                frame_callback, every_n_frames, total, progress_callback,
            )
        else:
            # ── 方案 B：cv2.VideoWriter mp4v 回退（可能有轻微色彩偏差） ──
            output_path, extras = self._process_cv2_fallback(
                cap, video_path, output_path, width, height, fps,
                frame_callback, every_n_frames, total, progress_callback,
            )

        return output_path, extras

    # ── 方案 A：FFmpeg pipe 直接写 H.264 ──────────────────────────────────────

    def _process_ffmpeg_pipe(
        self,
        cap, video_path, output_path,
        width, height, fps,
        frame_callback, every_n_frames, total,
        progress_callback=None,
    ) -> tuple[str, list[Any]]:
        """FFmpeg stdin pipe: rawvideo → libx264 encoding, color-accurate."""

        # 先输出到临时文件，完成后再混入音频
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tf:
            temp_video = tf.name

        cmd = [
            FFMPEG_PATH, "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps),
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-colorspace", "bt709",
            "-i", "pipe:0",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-color_range", "2",  # full/pc range — preserves 0-255 OpenCV BGR colors
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-colorspace", "bt709",
            "-movflags", "+faststart",
            temp_video,
        ]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        extras: list[Any] = []
        frame_idx = 0
        error_occurred = False

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % every_n_frames == 0:
                    annotated, extra = frame_callback(frame, frame_idx)
                    extras.append(extra)
                    out_frame = annotated if annotated is not None else frame
                else:
                    out_frame = frame

                try:
                    proc.stdin.write(out_frame.tobytes())
                except BrokenPipeError:
                    error_occurred = True
                    logger.error("FFmpeg pipe 断开（写入帧 %d）", frame_idx)
                    break

                frame_idx += 1
                if progress_callback and frame_idx % 10 == 0:
                    pct = frame_idx / max(total, 1)
                    try:
                        progress_callback(pct, f"Processing frame {frame_idx}/{total}")
                    except Exception:
                        pass

            cap.release()

            try:
                proc.stdin.close()
            except BrokenPipeError:
                error_occurred = True

            proc.wait()

            if proc.returncode != 0:
                stderr_out = proc.stderr.read().decode('utf-8', errors='replace') if proc.stderr else ''
                logger.error("FFmpeg 编码失败（exit %d）: %s", proc.returncode, stderr_out[-300:])
                error_occurred = True

            if error_occurred:
                # FFmpeg 失败时回退到 cv2 方案
                logger.warning("FFmpeg pipe 失败，回退到 cv2.VideoWriter")
                cap2 = cv2.VideoCapture(video_path)
                return self._process_cv2_fallback(
                    cap2, video_path, output_path,
                    width, height, fps,
                    frame_callback, every_n_frames, total,
                )

            logger.info("帧处理完成（共 %d 帧，采样 %d 帧）", frame_idx, len(extras))

            # 混入原始音频轨
            self._mux_audio(temp_video, video_path, output_path)

        finally:
            cap.release()
            if os.path.exists(temp_video):
                try:
                    os.remove(temp_video)
                except OSError:
                    pass

        return output_path, extras

    # ── 方案 B：cv2.VideoWriter mp4v 回退 ──────────────────────────────────────

    def _process_cv2_fallback(
        self,
        cap, video_path, output_path,
        width, height, fps,
        frame_callback, every_n_frames, total,
        progress_callback=None,
    ) -> tuple[str, list[Any]]:
        """cv2.VideoWriter mp4v fallback when FFmpeg is unavailable."""

        logger.warning("FFmpeg 未找到，使用 cv2.VideoWriter（色彩可能有轻微偏差）")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tf:
            raw_path = tf.name

        try:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(raw_path, fourcc, fps, (width, height))

            extras: list[Any] = []
            frame_idx = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % every_n_frames == 0:
                    annotated, extra = frame_callback(frame, frame_idx)
                    extras.append(extra)
                    if annotated is not None:
                        writer.write(annotated)
                    else:
                        writer.write(frame)
                else:
                    writer.write(frame)

                frame_idx += 1
                if progress_callback and frame_idx % 10 == 0:
                    pct = frame_idx / max(total, 1)
                    try:
                        progress_callback(pct, f"Processing frame {frame_idx}/{total}")
                    except Exception:
                        pass

            cap.release()
            writer.release()
            logger.info("帧处理完成（共 %d 帧，采样 %d 帧）", frame_idx, len(extras))

            # 尝试 FFmpeg 重编码（如果可用），否则直接复制
            self._reencode_fallback(raw_path, video_path, output_path)

        finally:
            cap.release()
            if os.path.exists(raw_path):
                try:
                    os.remove(raw_path)
                except OSError:
                    pass

        return output_path, extras

    # ── 音频混流 ──────────────────────────────────────────────────────────────

    @staticmethod
    def _mux_audio(video_only_path: str, original_path: str, output_path: str) -> None:
        """将原始视频的音频轨混入无音频的视频文件。"""
        cmd = [
            FFMPEG_PATH, "-y",
            "-i", video_only_path,
            "-i", original_path,
            "-c:v", "copy",
            "-c:a", "aac",
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-shortest",
            "-movflags", "+faststart",
            output_path,
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            logger.info("音频混流完成：%s", output_path)
        except subprocess.CalledProcessError as e:
            # 音频混流失败不影响视频，直接复制视频文件
            logger.warning("音频混流失败，仅输出视频：%s", str(e))
            shutil.copy2(video_only_path, output_path)

    # ── cv2 回退方案的重编码 ─────────────────────────────────────────────────

    @staticmethod
    def _reencode_fallback(raw_path: str, original_path: str, output_path: str) -> None:
        """cv2 mp4v 临时文件 → FFmpeg H.264 重编码 + 音频混流。"""
        if os.path.exists(FFMPEG_PATH):
            cmd = [
                FFMPEG_PATH, "-y",
                "-i", raw_path,
                "-i", original_path,
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                "-color_range", "2",  # full/pc range — prevents washed-out colors
                "-color_primaries", "bt709",
                "-color_trc", "bt709",
                "-colorspace", "bt709",
                "-movflags", "+faststart",
                "-c:a", "aac",
                "-map", "0:v:0",
                "-map", "1:a:0?",
                output_path,
            ]
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                logger.info("FFmpeg 重编码完成：%s", output_path)
            except subprocess.CalledProcessError as e:
                logger.error("FFmpeg 重编码失败：%s", str(e))
                shutil.copy2(raw_path, output_path)
        else:
            logger.warning("FFmpeg 未找到（%s），直接复制临时文件", FFMPEG_PATH)
            shutil.copy2(raw_path, output_path)
