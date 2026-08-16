"""
捕获线程 — 在独立 QThread 中持续读取摄像头/视频帧，避免阻塞主线程
消除卡顿：cap.read() 不再占用 Qt 事件循环
"""

import cv2
import time
import logging
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)


class CameraThread(QThread):
    """持续从 cv2.VideoCapture 读取帧的后台线程（支持摄像头和视频文件）"""
    frame_ready = pyqtSignal(np.ndarray)  # 发出 RGB 帧

    def __init__(self, camera_index=0, parent=None):
        super().__init__(parent)
        self.camera_index = camera_index
        self.cap = None
        self._running = False
        self.fps = 30.0
        self._frame_interval = 1.0 / self.fps
        self._is_video_file = False

    def open_camera(self, width=1280, height=720) -> bool:
        """打开摄像头"""
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            logger.error("Cannot open camera")
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cam_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = cam_fps if cam_fps > 0 else 30.0
        self._frame_interval = 1.0 / self.fps
        self._is_video_file = False
        return True

    def open_video(self, file_path: str) -> bool:
        """打开视频文件"""
        self.cap = cv2.VideoCapture(file_path)
        if not self.cap.isOpened():
            logger.error(f"Cannot open video: {file_path}")
            return False
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.fps <= 0:
            self.fps = 30.0
        self._frame_interval = 1.0 / self.fps
        self._is_video_file = True
        logger.info(f"Video opened: {file_path} @ {self.fps:.1f} fps")
        return True

    def run(self):
        self._running = True
        logger.info(f"Capture thread started (fps={self.fps:.1f}, video={self._is_video_file})")
        while self._running:
            if self.cap is None or not self.cap.isOpened():
                self.msleep(50)
                continue
            t0 = time.perf_counter()
            ret, frame_bgr = self.cap.read()
            if not ret or frame_bgr is None:
                if self._is_video_file:
                    # 视频文件播放完毕
                    logger.info("Video playback complete")
                    break
                self.msleep(10)
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            self.frame_ready.emit(frame_rgb)
            elapsed = time.perf_counter() - t0
            if elapsed < self._frame_interval:
                self.msleep(int((self._frame_interval - elapsed) * 1000))
        logger.info("Capture thread stopped")

    def stop(self):
        self._running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
