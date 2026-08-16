"""
推理线程 — 在独立 QThread 中运行 YOLO 模型推理
FP16 半精度加速（CUDA）、latest-frame 模式、智能显存管理
"""

import numpy as np
import logging
import torch
from PyQt5.QtCore import QThread, pyqtSignal, QMutex, QMutexLocker

from .config import DEFAULT_CONFIDENCE, MAX_DETECTION_BOXES

logger = logging.getLogger(__name__)


class InferenceThread(QThread):
    inference_finished = pyqtSignal(np.ndarray, object)

    def __init__(self, model, device, parent=None):
        super().__init__(parent)
        self.model = model
        self.device = device
        self.running = False
        self.mutex = QMutex()
        self.confidence_threshold = DEFAULT_CONFIDENCE
        self.iou_threshold = 0.45
        self.max_det = MAX_DETECTION_BOXES
        self.latest_frame = None
        self._frame_count = 0
        self._use_fp16 = (device == 'cuda')

    def run(self):
        logger.info(f"Inference thread started (FP16={self._use_fp16})")
        self.running = True
        while self.running:
            with QMutexLocker(self.mutex):
                frame = self.latest_frame
                self.latest_frame = None
            if frame is None:
                self.msleep(2)
                continue
            try:
                results = self.model(
                    frame,
                    device=self.device,
                    conf=self.confidence_threshold,
                    iou=self.iou_threshold,
                    max_det=self.max_det,
                    half=self._use_fp16,
                    verbose=False,
                )
                # 立即将 GPU tensor 移到 CPU，释放显存
                for r in results:
                    if hasattr(r, 'boxes') and r.boxes is not None:
                        _ = r.boxes.xyxy.cpu()
                        _ = r.boxes.conf.cpu()
                        _ = r.boxes.cls.cpu()
                    if hasattr(r, 'keypoints') and r.keypoints is not None:
                        _ = r.keypoints.data.cpu()
                    if hasattr(r, 'masks') and r.masks is not None:
                        _ = r.masks.data.cpu()
                self.inference_finished.emit(frame, results)
                del results
                self._frame_count += 1
                # 仅在显存紧张时清理（每 500 帧检查一次）
                if self.device == 'cuda' and self._frame_count % 500 == 0:
                    total = torch.cuda.get_device_properties(0).total_memory
                    used = torch.cuda.memory_allocated()
                    if used / total > 0.85:
                        torch.cuda.empty_cache()
                        logger.debug("CUDA cache cleared (memory > 85%)")
            except Exception as e:
                logger.error(f"Inference error: {e}")
        logger.info("Inference thread stopped")

    def update_frame(self, frame):
        with QMutexLocker(self.mutex):
            self.latest_frame = frame

    def stop(self):
        self.running = False

    def update_parameters(self, conf, iou, max_det):
        self.confidence_threshold = conf
        self.iou_threshold = iou
        self.max_det = max_det
