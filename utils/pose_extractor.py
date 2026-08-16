"""
姿态数据提取器 - utils/pose_extractor.py
==========================================
职责：
  将 InferenceResult 中的 PoseKeypoint 列表转化为
  可直接写入 Excel 的扁平 dict 记录。

  与 ExcelExporter 的分工：
    - PoseExtractor  负责"数据格式转换"
    - ExcelExporter  负责"文件写入与样式"

使用示例::

    extractor = PoseExtractor()
    # 图片模式
    records = extractor.extract_image(inference_result, image_name="frame_01")
    # 视频模式
    records = extractor.extract_video_frame(inference_result, frame_index=42, fps=30.0)
"""

from __future__ import annotations

import numpy as np

from config import COCO_KEYPOINT_NAMES
from inference.predictor import InferenceResult


class PoseExtractor:
    """从 InferenceResult 中提取姿态关键点的扁平记录。"""

    def extract_image(
        self,
        result:     InferenceResult,
        image_name: str = "image",
    ) -> list[dict]:
        """
        提取单图推理中所有人体的关键点，返回 dict 列表。

        每条 dict 包含：
          image_name, person_id,
          bbox_x1/y1/x2/y2, detection_confidence,
          kp_{name}_x / kp_{name}_y / kp_{name}_conf  × 17
        """
        records = []
        for person in result.pose_keypoints:
            row = self._base_row(person.bbox_xyxy, person.det_conf, person.person_id)
            row["image_name"] = image_name
            self._fill_keypoints(row, person.keypoints)
            records.append(row)
        return records

    def extract_video_frame(
        self,
        result:      InferenceResult,
        frame_index: int,
        fps:         float,
    ) -> list[dict]:
        """
        提取单视频帧中所有人体的关键点，附加帧号和时间戳。

        每条 dict 额外包含：frame_index, time_sec
        """
        records = []
        time_sec = round(frame_index / fps, 4) if fps > 0 else 0.0
        for person in result.pose_keypoints:
            row = self._base_row(person.bbox_xyxy, person.det_conf, person.person_id)
            row["frame_index"] = frame_index
            row["time_sec"]    = time_sec
            self._fill_keypoints(row, person.keypoints)
            records.append(row)
        return records

    # ── 私有工具 ──────────────────────────────────────────────────────────

    @staticmethod
    def _base_row(
        bbox_xyxy: np.ndarray,
        det_conf:  float,
        person_id: int,
    ) -> dict:
        """构建包含 BBox 和置信度的基础 dict。"""
        return {
            "person_id":            person_id,
            "bbox_x1":              float(bbox_xyxy[0]),
            "bbox_y1":              float(bbox_xyxy[1]),
            "bbox_x2":              float(bbox_xyxy[2]),
            "bbox_y2":              float(bbox_xyxy[3]),
            "detection_confidence": det_conf,
        }

    @staticmethod
    def _fill_keypoints(row: dict, keypoints: np.ndarray) -> None:
        """
        将 (17, 3) keypoints 数组写入 row dict。
        keypoints[:, 2] 为置信度；若缺失则填 0.0。
        """
        has_conf = keypoints.shape[1] >= 3
        for idx, kp_name in enumerate(COCO_KEYPOINT_NAMES):
            row[f"kp_{kp_name}_x"]    = float(keypoints[idx, 0])
            row[f"kp_{kp_name}_y"]    = float(keypoints[idx, 1])
            row[f"kp_{kp_name}_conf"] = float(keypoints[idx, 2]) if has_conf else 0.0
