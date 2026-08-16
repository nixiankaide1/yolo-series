"""
biomechanics.py — 运动学分析模块（科研核心）
基于 COCO 17 关键点骨架计算：关节角度 / 角速度 / 角加速度 / ROM / 质心(CoM)
适用于运动科学、康复评估等科研场景。

依赖: numpy, scipy (可选，用于卡尔曼平滑)
"""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque

logger = logging.getLogger(__name__)

# ======================== 数据类 ========================

@dataclass
class JointAngles:
    """单帧所有关节角度"""
    frame_id: int
    timestamp: float  # 秒
    person_id: int
    left_elbow: float = np.nan
    right_elbow: float = np.nan
    left_shoulder: float = np.nan
    right_shoulder: float = np.nan
    left_hip: float = np.nan
    right_hip: float = np.nan
    left_knee: float = np.nan   # PCL 康复最关注
    right_knee: float = np.nan

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "timestamp": round(self.timestamp, 3),
            "person_id": self.person_id,
            **{k: v for k, v in [
                ("left_elbow", self.left_elbow),
                ("right_elbow", self.right_elbow),
                ("left_shoulder", self.left_shoulder),
                ("right_shoulder", self.right_shoulder),
                ("left_hip", self.left_hip),
                ("right_hip", self.right_hip),
                ("left_knee", self.left_knee),
                ("right_knee", self.right_knee),
            ] if not np.isnan(v)},
        }


@dataclass
class BiomechanicsHistory:
    """多人的运动学历史数据"""
    # person_id -> deque of JointAngles
    histories: Dict[int, deque] = field(default_factory=dict)
    max_history: int = 300  # 默认保留最近 300 帧 (~10s @30fps)

    def add(self, person_id: int, angles: JointAngles):
        if person_id not in self.histories:
            self.histories[person_id] = deque(maxlen=self.max_history)
        self.histories[person_id].append(angles)

    def get_recent(self, person_id: int, n_frames: int = 10) -> List[JointAngles]:
        """获取最近 n 帧"""
        h = self.histories.get(person_id, [])
        return list(h)[-n_frames:]

    def clear(self):
        self.histories.clear()


# ======================== 角度计算 ========================

def calculate_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """
    计算三点形成的夹角（顶点为 p2），返回 [0, 180] 度。
    
    Args:
        p1, p2, p3: 各为 shape=(2,) 或 (3,) 的坐标 [x, y] 或 [x, y, conf]
        若 shape 为 (3,) 且 conf > 0 则认为有效点
    
    Returns:
        夹角（度），无效时返回 NaN
    """
    try:
        # 提取 x, y（忽略置信度）
        v1 = p1[:2] - p2[:2]
        v2 = p3[:2] - p2[:2]
        
        dot = float(np.dot(v1, v2))
        norm1 = float(np.linalg.norm(v1))
        norm2 = float(np.linalg.norm(v2))

        if norm1 < 1e-8 or norm2 < 1e-8:
            return np.nan
        
        cos_theta = max(-1.0, min(1.0, dot / (norm1 * norm2)))
        return round(float(np.degrees(np.arccos(cos_theta))), 2)
    except Exception as e:
        logger.warning(f"Angle calculation error: {e}")
        return np.nan


def calculate_all_joint_angles(
    keypoints: np.ndarray,
    conf_threshold: float = 0.5,
) -> JointAngles:
    """
    从 COCO 17 关键点计算所有关节角度。
    
    Args:
        keypoints: shape=(17, 3) 的数组 [[x, y, conf], ...]，或 (N, 17, 3) 单人
        conf_threshold: 关键点最低置信度
    
    Returns:
        JointAngles 对象（frame_id/person_id 需外部设置）
    """
    from src.config import JOINT_ANGLES  # 延迟导入避免循环

    if len(keypoints.shape) == 3 and keypoints.shape[0] == 1:
        keypoints = keypoints[0]

    angles = JointAngles(frame_id=0, timestamp=0.0, person_id=0)
    
    for joint_name, (i_p1, i_vertex, i_p2), _color in JOINT_ANGLES:
        pt1 = keypoints[i_p1]
        pt2 = keypoints[i_vertex]
        pt3 = keypoints[i_p2]

        if (pt1[2] >= conf_threshold 
            and pt2[2] >= conf_threshold 
            and pt3[2] >= conf_threshold):
            val = calculate_angle(pt1, pt2, pt3)
            setattr(angles, joint_name, val)

    return angles


# ======================== 运动学指标 ========================

def calculate_com(keypoints: np.ndarray, conf_threshold: float = 0.5) -> Optional[Tuple[float, float]]:
    """
    基于身体部位加权估算质心 (Center of Mass)。
    简化模型：用所有有效关键点的加权均值作为 CoM 近似。
    
    Returns:
        (com_x, com_y)，或 None（无有效点）
    """
    valid_mask = keypoints[:, 2] >= conf_threshold
    
    head_indices = [0, 1, 2, 3, 4]
    body_indices = list(range(5, min(17, len(keypoints))))
    
    total_weight = 0.0
    weighted_sum = np.zeros(2)
    
    for i in range(len(keypoints)):
        if valid_mask[i]:
            w = 1.5 if i in body_indices else 1.0  # 身体权重更高
            weighted_sum += keypoints[i, :2] * w
            total_weight += w

    if total_weight < 1e-6:
        return None
    
    com = weighted_sum / total_weight
    return (float(com[0]), float(com[1]))


def calculate_rom(angle_history: List[float]) -> Dict[str, float]:
    """
    计算关节角度序列的运动范围 (Range of Motion, ROM)。
    
    Returns:
        {"min": 最小值, "max": 最大值, "range": max-min}
    """
    valid = [a for a in angle_history if not np.isnan(a)]
    if len(valid) < 2:
        return {"min": np.nan, "max": np.nan, "range": np.nan}
    
    return {"min": round(min(valid), 2), 
            "max": round(max(valid), 2), 
            "range": round(max(valid) - min(valid), 2)}


def calculate_angular_velocity(
    angle_history: List[float],
    fps: float,
) -> Optional[List[float]]:
    """
    计算角速度序列 (deg/s)。使用中心差分。
    
    Returns:
        角速度列表，或 None（数据不足）
    """
    valid = [(i, a) for i, a in enumerate(angle_history) if not np.isnan(a)]
    if len(valid) < 3:
        return None
    
    values = [v[1] for v in valid]
    dt = 1.0 / fps
    velocities = []

    for j in range(len(values)):
        if j == 0:
            vel = (values[j+1] - values[j]) / dt
        elif j == len(values) - 1:
            vel = (values[j] - values[j-1]) / dt
        else:
            vel = (values[j+1] - values[j-1]) / (2 * dt)
        velocities.append(round(vel, 2))

    return velocities


# ======================== 可视化：角度标注绘制 ========================

def draw_angle_arc(
    img: np.ndarray,
    center: Tuple[int, int],
    arm1_dir: np.ndarray,
    arm2_dir: np.ndarray,
    radius: int = 25,
    angle_value: Optional[float] = None,
    color: Tuple[int, int, int] = (255, 255, 0),
) -> np.ndarray:
    """
    在图像上绘制关节角度弧线和数值标注。
    就地修改 img 并返回同一引用。
    """
    import cv2  # 延迟导入

    cx, cy = center
    angle1 = np.degrees(np.arctan2(-arm1_dir[1], arm1_dir[0]))
    angle2 = np.degrees(np.arctan2(-arm2_dir[1], arm2_dir[0]))

    if angle1 > angle2:
        angle1, angle2 = angle2, angle1

    if abs(angle2 - angle1) > 180:
        if angle1 < 0:
            angle1 += 360
        else:
            angle2 += 360

    cv2.arc(img, (cx, cy), radius,
             int(min(angle1, angle2)), int(max(angle1, angle2)),
             color=color, thickness=3, lineType=cv2.LINE_AA)

    if angle_value is not None:
        mid_angle_rad = np.radians((angle1 + angle2) / 2)
        text_offset_x = int(radius * 1.6 * np.cos(mid_angle_rad))
        text_offset_y = int(radius * 1.6 * np.sin(mid_angle_rad))
        text_pos = (cx + text_offset_x, cy - text_offset_y)
        label = f"{angle_value:.1f}°"
        
        font_scale = 0.55
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                               font_scale, thickness)
        cv2.rectangle(img,
                       (text_pos[0] - 2, text_pos[1] - th - 2),
                       (text_pos[0] + tw + 2, text_pos[1] + baseline + 2),
                       (0, 0, 0), -1)
        cv2.putText(img, label, text_pos,
                     cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness,
                     lineType=cv2.LINE_AA)
    return img


def draw_all_angles_on_frame(
    img: np.ndarray,
    keypoints: np.ndarray,
    angles: JointAngles,
    conf_threshold: float = 0.5,
) -> np.ndarray:
    """
    在图像上绘制所有人的关节角度标注（弧线 + 数值）。
    返回新副本。
    """
    import cv2
    from src.config import JOINT_ANGLES

    result = img.copy()
    for joint_name, (i_p1, i_vtx, i_p2), _color_bgr in JOINT_ANGLES:
        pt1 = keypoints[i_p1]
        pt_vtx = keypoints[i_vtx]
        pt3 = keypoints[i_p2]

        if (pt1[2] >= conf_threshold 
            and pt_vtx[2] >= conf_threshold 
            and pt3[2] >= conf_threshold):
            
            center = (int(pt_vtx[0]), int(pt_vtx[1]))
            arm1 = pt1[:2] - pt_vtx[:2]
            arm2 = pt3[:2] - pt_vtx[:2]
            value = getattr(angles, joint_name, None)
            color = tuple(_color_bgr) if isinstance(_color_bgr, (list, tuple)) else _color_bgr
            
            draw_angle_arc(result, center, arm1, arm2,
                          radius=25, angle_value=value, color=color)

    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    print("=== Biomechanics Module Self-test ===")
    
    kps = np.zeros((17, 3))
    kps[:, 2] = 1.0
    kps[11] = [100, 200, 1.0]
    kps[13] = [100, 280, 1.0]
    kps[15] = [160, 350, 1.0]
    
    angles = calculate_all_joint_angles(kps)
    print(f"Left knee angle: {angles.left_knee}°")
    print(f"All angles dict: {angles.to_dict()}")
