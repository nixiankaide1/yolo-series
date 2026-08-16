"""
YOLO26 1.0 - WebUI main entry point
UI assembly only — all logic delegated to submodules.
"""

from __future__ import annotations

import os
import sys
import logging
from typing import Optional

# ── 环境变量须在 Gradio import 之前设置 ────────────────────────────────────
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

# 将项目根目录加入 sys.path（若从其他目录启动时确保 import 正常）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# ── 日志配置（先于其他 import，确保模块加载日志可见） ─────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

logger.info("正在加载 Gradio ...")
import gradio as gr
import cv2
import numpy as np
from datetime import datetime

logger.info("正在加载项目模块 ...")
from config import (
    EXPORTS_DIR, TASK_FOLDERS, SERVER_HOST, SERVER_PORT, SHARE,
    DEFAULT_CONF, DEFAULT_IOU, DEFAULT_IMGSZ, DEFAULT_MAX_DET,
    TRAIN_DEFAULTS, SMOOTHING_DEFAULT_ENABLED, SMOOTHING_DEFAULT_CUTOFF,
    SMOOTHING_MIN_FRAMES,
)
from inference.model_manager import ModelManager
from inference.predictor import Predictor, select_primary_subject, _extract_keypoints_data
from training.trainer import Trainer
from training.dataset_utils import DatasetUtils
from utils.excel_exporter import ExcelExporter
from utils.pose_extractor import PoseExtractor
from utils.video_processor import VideoProcessor

# New biomechanics + visualization + export modules
from biomechanics.angles import compute_all_angles
from biomechanics.com import compute_center_of_mass
from biomechanics.kinematics import compute_joint_angular_kinematics, compute_com_kinematics
from biomechanics.smoothing import smooth_keypoints
from visualization.skeleton_viz import draw_biomechanics_overlay
from visualization.time_series import (
    generate_angle_time_series, generate_com_trajectory, generate_statistics_table,
)
from export.excel_writer import write_biomechanics_excel
from export.csv_writer import write_biomechanics_csv


# ═══════════════════════════════════════════════════════════════════════════
#  自定义主题：白底简洁科技风
# ═══════════════════════════════════════════════════════════════════════════

class YOLO26Theme(gr.themes.Base):
    """白底简洁科技风主题 — 灵感源自 Google AI Studio / Ultralytics HUB"""

    def __init__(self):
        super().__init__(
            primary_hue=gr.themes.colors.blue,
            secondary_hue=gr.themes.colors.blue,
            neutral_hue=gr.themes.colors.zinc,
            font=[
                gr.themes.GoogleFont("Source Sans 3"),
                gr.themes.GoogleFont("JetBrains Mono"),
                "system-ui", "sans-serif",
            ],
            font_mono=[
                gr.themes.GoogleFont("JetBrains Mono"),
                "Consolas", "monospace",
            ],
        )
        # ── 主色调覆盖（仅保留 Gradio 5.50 .set() 支持的参数） ──
        # 注意：primary_50~primary_950 由 primary_hue 自动生成，不可手动设置
        #       radius_*/spacing_*/label_text_size 在 5.x 中已移除，改用 CSS 控制
        self.set(
            # 基础色
            body_background_fill="#FFFFFF",
            body_background_fill_dark="#1A1A2E",
            background_fill_primary="#FFFFFF",
            background_fill_secondary="#F7F9FC",

            # 文字色
            body_text_color="#1A1A2E",
            body_text_color_subdued="#5F6368",
            body_text_color_dark="#E8EAED",

            # 边框
            border_color_primary="#E0E4EA",

            # 主色调（科技蓝）
            color_accent="#1A73E8",
            color_accent_soft="#E8F0FE",

            # 按钮
            button_primary_background_fill="#1A73E8",
            button_primary_background_fill_hover="#1557B0",
            button_primary_text_color="#FFFFFF",
            button_secondary_background_fill="#F7F9FC",
            button_secondary_background_fill_hover="#EEF1F6",
            button_cancel_background_fill="#FF6B6B",
            button_cancel_background_fill_hover="#E05555",

            # 输入框
            input_background_fill="#FFFFFF",
            input_border_color="#E0E4EA",
            input_border_color_focus="#1A73E8",

            # 字号
            body_text_size="14px",
        )


# ═══════════════════════════════════════════════════════════════════════════
#  自定义 CSS：过渡动画 + 进度条 + 卡片阴影
# ═══════════════════════════════════════════════════════════════════════════

CUSTOM_CSS = """
/* ════════════════════════════════════════════════════════════════════
   YOLO26 1.0  —  16:10 横屏优化布局
   目标分辨率：1920×1200 / 2560×1600 / 1440×900
   ════════════════════════════════════════════════════════════════════ */

/* ── 全局容器：充分利用宽屏水平空间 ─────────────────────────────── */
.gradio-container {
    max-width: 1600px !important;
    width: 96vw !important;
    margin: 0 auto !important;
    padding: 16px 24px !important;
    font-family: 'Source Sans 3', system-ui, sans-serif !important;
    box-sizing: border-box !important;
}

/* ── 标题区 ──────────────────────────────────────────────────────── */
.yolo-title {
    text-align: center;
    padding: 14px 0 8px 0 !important;
    margin-bottom: 4px !important;
}
.yolo-title h1 {
    font-size: 30px !important;
    font-weight: 700 !important;
    background: linear-gradient(135deg, #1A73E8 0%, #4285F4 50%, #00C9A7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 3px 0 !important;
    letter-spacing: -0.5px;
}
.yolo-title p {
    font-size: 14px !important;
    color: #5F6368 !important;
    margin: 0 !important;
    font-weight: 400 !important;
}

/* ── Row/Column 间距优化 ─────────────────────────────────────────── */
.gr-row {
    gap: 16px !important;
}
.gr-column {
    min-width: 0 !important;
}

/* ── 视频/图片组件：16:10 屏自适应高度 ─────────────────────────── */
/* 输入/输出视频区域：视口高度的 42%，兼顾标题+tabs后剩余空间 */
video, .gr-video video {
    max-height: 42vh !important;
    object-fit: contain !important;
}

/* ── 按钮过渡动画 ──────────────────────────────────────────────── */
.gr-button {
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    letter-spacing: 0.2px;
}
.gr-button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(26, 115, 232, 0.28) !important;
}
.gr-button:active {
    transform: translateY(0px) !important;
    box-shadow: 0 1px 4px rgba(26, 115, 232, 0.18) !important;
}

/* ── 卡片阴影 ─────────────────────────────────────────────────── */
.gr-box, .gr-panel, .gr-form, .gr-accordion {
    border-radius: 10px !important;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04) !important;
    border: 1px solid #E0E4EA !important;
    transition: box-shadow 0.2s ease !important;
}
.gr-box:hover, .gr-panel:hover {
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.07) !important;
}

/* ── Tab 标签 ─────────────────────────────────────────────────── */
.gr-tab-nav button {
    transition: all 0.2s ease !important;
    font-weight: 500 !important;
}
.gr-tab-nav button:hover {
    background-color: #F7F9FC !important;
}

/* ── Accordion ───────────────────────────────────────────────── */
.gr-accordion {
    transition: all 0.25s ease-out !important;
}

/* ── 输入框聚焦 ──────────────────────────────────────────────── */
.gr-input:focus, .gr-text-input:focus, .gr-textbox textarea:focus {
    box-shadow: 0 0 0 3px rgba(26, 115, 232, 0.12) !important;
}

/* ── 进度条组件 ──────────────────────────────────────────────── */
.yolo-progress-wrapper {
    padding: 12px 16px;
    background: #FFFFFF;
    border: 1px solid #E0E4EA;
    border-radius: 10px;
    margin: 6px 0;
}
.yolo-progress {
    height: 6px;
    background: #EEF1F6;
    border-radius: 3px;
    overflow: hidden;
    margin-bottom: 7px;
}
.yolo-progress-bar {
    height: 100%;
    border-radius: 3px;
    background: linear-gradient(90deg, #1A73E8, #4285F4, #669DF6);
    background-size: 200% 100%;
    animation: yolo-progress-flow 1.5s ease-in-out infinite;
    transition: width 0.4s ease;
}
.yolo-progress-bar.done {
    background: linear-gradient(90deg, #00C9A7, #00E5BE);
    animation: none;
    width: 100% !important;
}
@keyframes yolo-progress-flow {
    0%   { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}
.yolo-progress-text {
    font-size: 13px;
    color: #5F6368;
    display: block;
}
.yolo-progress-text.success { color: #00A882; font-weight: 500; }
.yolo-progress-text.error   { color: #FF6B6B; font-weight: 500; }

/* ── 状态文字 ─────────────────────────────────────────────────── */
.status-success { color: #00A882 !important; }
.status-error   { color: #FF6B6B !important; }
.status-warning { color: #FFB347 !important; }
.status-info    { color: #1A73E8 !important; }

/* ── 文件上传区域 ─────────────────────────────────────────────── */
.gr-file, .gr-image-upload {
    border: 2px dashed #D2E3FC !important;
    border-radius: 10px !important;
    transition: border-color 0.2s ease !important;
}
.gr-file:hover, .gr-image-upload:hover {
    border-color: #4285F4 !important;
}

/* ── 主操作按钮 ──────────────────────────────────────────────── */
.yolo-primary-btn {
    min-width: 160px !important;
    height: 42px !important;
    font-size: 15px !important;
}

/* ── 隐藏 Footer ────────────────────────────────────────────── */
footer { display: none !important; }

/* ── 响应式断点 ──────────────────────────────────────────────── */
@media (min-width: 1920px) {
    /* 超宽屏（2K/4K）：进一步放开容器 */
    .gradio-container { max-width: 1800px !important; }
    .yolo-title h1 { font-size: 34px !important; }
}
@media (max-width: 1280px) {
    /* 13"/14" 笔记本：收紧内边距 */
    .gradio-container { padding: 12px 16px !important; }
    video, .gr-video video { max-height: 38vh !important; }
}
@media (max-width: 768px) {
    .yolo-title h1 { font-size: 22px !important; }
    .gradio-container { padding: 8px !important; width: 100vw !important; }
}
"""


# ═══════════════════════════════════════════════════════════════════════════
#  进度条 HTML 生成器
# ═══════════════════════════════════════════════════════════════════════════

def _progress_loading(text: str = "处理中...") -> str:
    """生成带动画的进度条 HTML。"""
    return (
        f'<div class="yolo-progress-wrapper">'
        f'<div class="yolo-progress"><div class="yolo-progress-bar" style="width:60%"></div></div>'
        f'<span class="yolo-progress-text">{text}</span>'
        f'</div>'
    )


def _progress_success(text: str = "处理完成") -> str:
    """生成完成态进度条 HTML。"""
    return (
        f'<div class="yolo-progress-wrapper">'
        f'<div class="yolo-progress"><div class="yolo-progress-bar done" style="width:100%"></div></div>'
        f'<span class="yolo-progress-text success">{text}</span>'
        f'</div>'
    )


def _progress_error(text: str = "处理失败") -> str:
    """生成错误态进度条 HTML。"""
    return (
        f'<div class="yolo-progress-wrapper">'
        f'<div class="yolo-progress"><div class="yolo-progress-bar" style="width:30%;background:linear-gradient(90deg,#FF6B6B,#FF8A8A)"></div></div>'
        f'<span class="yolo-progress-text error">{text}</span>'
        f'</div>'
    )


def _status_success(msg: str) -> str:
    """成功状态文本。"""
    return f'<span class="status-success">{msg}</span>'


def _status_error(msg: str) -> str:
    """错误状态文本。"""
    return f'<span class="status-error">{msg}</span>'


def _status_warning(msg: str) -> str:
    """警告状态文本。"""
    return f'<span class="status-warning">{msg}</span>'


# ═══════════════════════════════════════════════════════════════════════════
#  全局单例（延迟初始化）
# ═══════════════════════════════════════════════════════════════════════════

mgr: Optional[ModelManager] = None
predictor:  Optional[Predictor]     = None
trainer:    Optional[Trainer]       = None
ds_utils:   Optional[DatasetUtils]  = None
exporter:   Optional[ExcelExporter] = None
extractor:  Optional[PoseExtractor] = None
vp:         Optional[VideoProcessor]= None

# Module-level cache for large export data — avoids Gradio state JSON serialization
_export_cache: dict = {}


def _build_biomech_rows(kp_data_list: list, fps: float):
    """Build all export data rows from keypoint data + biomechanics analysis."""
    keypoint_rows = []
    angle_rows = []
    com_rows = []
    kinematics_rows = []
    all_angles = []

    angle_order = [
        "left_elbow", "right_elbow", "left_shoulder", "right_shoulder",
        "left_hip", "right_hip", "left_knee", "right_knee",
        "left_ankle", "right_ankle", "trunk_inclination", "neck_angle",
    ]

    for frame_data in kp_data_list:
        if frame_data is None:
            continue

        kp_xy = frame_data["keypoints_xy"]
        kp_conf = frame_data["keypoints_conf"]
        boxes_xyxy = frame_data.get("boxes_xyxy")
        boxes_conf = frame_data.get("boxes_conf")
        frame_idx = frame_data.get("frame_idx", 0)
        img_name = frame_data.get("image_name", f"frame_{frame_idx:06d}")
        time_sec = round(frame_idx / fps, 4) if fps > 0 else 0.0

        best = frame_data.get("best_idx", 0) if "best_idx" in frame_data else select_primary_subject(kp_conf, boxes_xyxy)
        best_kp_xy = kp_xy[best]
        best_kp_conf = kp_conf[best]
        x1, y1, x2, y2 = boxes_xyxy[best].tolist()
        det_conf = float(boxes_conf[best])

        # Keypoint row
        kp_row = [img_name, frame_idx, time_sec, best + 1, x1, y1, x2, y2, det_conf]
        for k in range(17):
            if k < len(best_kp_xy):
                kp_row.extend([float(best_kp_xy[k][0]), float(best_kp_xy[k][1]),
                               float(best_kp_conf[k]) if k < len(best_kp_conf) else 0.0])
            else:
                kp_row.extend([0.0, 0.0, 0.0])
        keypoint_rows.append(kp_row)

        # Biomechanics
        angles_data = compute_all_angles(best_kp_xy, best_kp_conf)
        all_angles.append(angles_data)
        com_data = compute_center_of_mass(best_kp_xy)
        com = com_data.get("com")

        # Angle row
        a_row = [img_name, frame_idx, time_sec, best + 1]
        for jn in angle_order:
            info = angles_data["joint_angles"].get(jn, {})
            v = info.get("value")
            a_row.append(round(v, 1) if v is not None else None)
        angle_rows.append(a_row)

        # COM row
        if com is not None:
            com_rows.append([img_name, frame_idx, time_sec, float(com[0]), float(com[1]),
                             None, None, None, None, None])
        else:
            com_rows.append([img_name, frame_idx, time_sec, None, None, None, None, None, None, None])

    # Kinematics
    ang_kin = {}
    if fps > 0 and len(all_angles) > 1:
        ang_kin = compute_joint_angular_kinematics(all_angles, fps)
        com_list = [(float(r[3]), float(r[4])) if r[3] is not None else None for r in com_rows]
        com_kin = compute_com_kinematics(com_list, fps)
        if com_kin:
            for i, cr in enumerate(com_rows):
                if i < len(com_kin.get("com_vx", [])):
                    cr[5] = com_kin["com_vx"][i]
                    cr[6] = com_kin["com_vy"][i]
                    cr[7] = com_kin["com_speed"][i]
                    cr[8] = com_kin["com_ax"][i]
                    cr[9] = com_kin["com_ay"][i]

        for frame_i, frame_data in enumerate(kp_data_list):
            if frame_data is None:
                continue
            frame_idx = frame_data.get("frame_idx", 0)
            img_name = frame_data.get("image_name", f"frame_{frame_idx:06d}")
            time_sec = round(frame_idx / fps, 4) if fps > 0 else 0.0
            for jn in angle_order:
                if jn in ang_kin:
                    info = ang_kin[jn]
                    ang = info["angles"][frame_i] if frame_i < len(info["angles"]) else None
                    vel = info["angular_velocity"][frame_i] if frame_i < len(info["angular_velocity"]) else None
                    acc = info["angular_acceleration"][frame_i] if frame_i < len(info["angular_acceleration"]) else None
                    kinematics_rows.append([
                        img_name, frame_idx, time_sec, jn, info["cn_name"],
                        round(ang, 2) if ang is not None else None,
                        round(vel, 2) if vel is not None else None,
                        round(acc, 2) if acc is not None else None,
                    ])

    stats_rows = generate_statistics_table(all_angles, fps) if all_angles else []
    return keypoint_rows, angle_rows, com_rows, kinematics_rows, stats_rows, all_angles, ang_kin


def _init_globals() -> None:
    """初始化所有全局单例（仅在 __main__ 中调用一次）。"""
    global mgr, predictor, trainer, ds_utils, exporter, extractor, vp
    logger.info("初始化模型管理器 ...")
    mgr       = ModelManager.instance()
    predictor = Predictor()
    trainer   = Trainer()
    ds_utils  = DatasetUtils()
    exporter  = ExcelExporter()
    extractor = PoseExtractor()
    vp        = VideoProcessor()
    logger.info("全局模块初始化完毕")


# ═══════════════════════════════════════════════════════════════════════════
#  辅助函数
# ═══════════════════════════════════════════════════════════════════════════

def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_stem(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


def _ensure_exports() -> str:
    os.makedirs(EXPORTS_DIR, exist_ok=True)
    return EXPORTS_DIR


def _parse_classes(classes_str: str):
    """将逗号分隔的类别索引字符串解析为 int 列表，空串返回 None。"""
    if not classes_str.strip():
        return None
    try:
        return [int(c.strip()) for c in classes_str.split(",") if c.strip()]
    except ValueError:
        return None


def _unpack_image(image):
    """Gradio 5.x Image 兼容：解包返回值。"""
    if image is None:
        return None
    # Gradio 5.x 返回 dict {"path": ..., "data": numpy array} 或直接 numpy
    if isinstance(image, dict):
        return image.get("data") or image.get("image") or image.get("path")
    return image


# ═══════════════════════════════════════════════════════════════════════════
#  Tab 业务函数
# ═══════════════════════════════════════════════════════════════════════════

# ─── 预测 Tab ───────────────────────────────────────────────────────────────

def predict_image(
    image, task, model_name, device, conf, iou, max_det,
    classes_str, agnostic_nms, augment, fp16,
):
    image = _unpack_image(image)
    if image is None:
        return None, _status_warning("请先上传图像"), None
    if not model_name:
        return None, _status_warning("请选择模型"), None

    classes = _parse_classes(classes_str)
    try:
        result = predictor.infer_image(
            image, task, model_name, device,
            conf, iou, max_det, classes, agnostic_nms, augment, fp16=fp16,
        )
    except Exception as e:
        logger.error("图片推理失败：%s", e, exc_info=True)
        return None, _status_error(str(e)), None

    if task == "分类":
        return None, _status_success("分类完成"), result.classification
    return (
        result.annotated_frame_rgb,
        _status_success("预测完成"),
        None,
    )


# ─── 视频推理 Tab ────────────────────────────────────────────────────────────

def predict_video(
    video_path, task, model_name, device, conf, iou, max_det,
    classes_str, agnostic_nms, augment, fp16, pose_export,
):
    if video_path is None:
        return None, _status_warning("请上传视频"), None
    if not model_name:
        return None, _status_warning("请选择模型"), None

    # Gradio 5.x Video returns dict or string path
    if isinstance(video_path, dict):
        vpath = video_path.get("name", video_path)
    else:
        vpath = video_path

    classes = _parse_classes(classes_str)

    all_extras = []
    out_path = os.path.join(
        _ensure_exports(),
        f"video_{task}_{_timestamp()}.mp4",
    )

    def _callback(frame_bgr, frame_idx):
        r = predictor.infer_frame(
            frame_bgr, task, model_name, device,
            conf, iou, max_det, classes, agnostic_nms, fp16=fp16,
        )
        return r.annotated_frame_bgr, r

    try:
        out_path, extras = vp.process(vpath, _callback, out_path)
    except Exception as e:
        logger.error("视频推理失败：%s", e, exc_info=True)
        return None, _status_error(str(e)), None

    # 姿态数据导出
    excel_path = None
    if pose_export and task == "姿态":
        records = []
        cap = cv2.VideoCapture(vpath)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
        for frame_idx, r in enumerate(extras):
            records += extractor.extract_video_frame(r, frame_idx, fps)

        if records:
            xlsx_path = os.path.join(_ensure_exports(), f"video_pose_{_timestamp()}.xlsx")
            exporter.export_video(records, xlsx_path)
            excel_path = xlsx_path

    n_frames = len(extras)
    status_msg = f"处理完成（共 {n_frames} 帧）"
    if excel_path:
        status_msg += f" | Excel 已导出"
    return out_path, _progress_success(status_msg), excel_path


# ─── 训练 Tab ────────────────────────────────────────────────────────────────

def run_train(
    data_path, epochs, task, model_name, device, include_test,
    test_size, val_size, batch_size, imgsz, patience, optimizer,
    lr0, lrf, momentum, weight_decay, warmup_epochs, warmup_momentum,
    warmup_bias_lr, box, cls, dfl, pose, kobj, label_smoothing,
    nbs, overlap_mask, mask_ratio, dropout,
    augment, mixup, copy_paste, mosaic, amp,
):
    if not model_name:
        return _status_warning("请选择模型")
    return trainer.train(
        data_path=data_path,
        task=task,
        model_name=model_name,
        device=device,
        include_test=include_test,
        test_size=float(test_size),
        val_size=float(val_size),
        epochs=int(epochs),
        batch=int(batch_size),
        imgsz=int(imgsz),
        patience=int(patience),
        optimizer=optimizer,
        lr0=float(lr0),
        lrf=float(lrf),
        momentum=float(momentum),
        weight_decay=float(weight_decay),
        warmup_epochs=float(warmup_epochs),
        warmup_momentum=float(warmup_momentum),
        warmup_bias_lr=float(warmup_bias_lr),
        box=float(box),
        cls=float(cls),
        dfl=float(dfl),
        pose=float(pose),
        kobj=float(kobj),
        label_smoothing=float(label_smoothing),
        nbs=int(nbs),
        overlap_mask=bool(overlap_mask),
        mask_ratio=int(mask_ratio),
        dropout=float(dropout),
        augment=bool(augment),
        mixup=float(mixup),
        copy_paste=float(copy_paste),
        mosaic=float(mosaic),
        amp=bool(amp),
    )


# ─── 验证 Tab ────────────────────────────────────────────────────────────────

def run_validate(
    data_path, task, model_name, device, batch_size, imgsz,
    conf, iou, max_det, half, plots,
):
    if not model_name:
        return _status_warning("请选择模型")
    return trainer.validate(
        data_path=data_path,
        task=task,
        model_name=model_name,
        device=device,
        batch=int(batch_size),
        imgsz=int(imgsz),
        conf=float(conf),
        iou=float(iou),
        max_det=int(max_det),
        half=bool(half),
        plots=bool(plots),
    )


# ─── 模型导出 Tab ────────────────────────────────────────────────────────────

def run_export(
    format_str, task, model_name, device,
    imgsz, batch, half, int8, dynamic, simplify, opset,
):
    if not model_name:
        return _status_warning("请选择模型")
    try:
        model = mgr.get(task, model_name, device)
        success = model.export(
            format=format_str, imgsz=int(imgsz), batch=int(batch),
            half=bool(half), int8=bool(int8), dynamic=bool(dynamic),
            simplify=bool(simplify), opset=int(opset),
        )
        return _progress_success(f"模型导出{'成功' if success else '失败'}")
    except Exception as e:
        logger.error("模型导出异常：%s", e, exc_info=True)
        return _status_error(str(e))


# ═══════════════════════════════════════════════════════════════════════════
#  UI 辅助
# ═══════════════════════════════════════════════════════════════════════════

def update_model_dropdown(task):
    choices = mgr.get_available_models(task)
    return gr.Dropdown(choices=choices, value=choices[0] if choices else None)


# ═══════════════════════════════════════════════════════════════════════════
#  Gradio 界面构建（延迟到 __main__ 后调用）
# ═══════════════════════════════════════════════════════════════════════════

def build_demo():
    """构建并返回 Gradio Blocks demo。仅在 __main__ 中调用。"""

    device_options = ["cuda", "cpu"] if mgr.cuda_available else ["cpu"]
    default_device = "cuda" if mgr.cuda_available else "cpu"

    with gr.Blocks(title="YOLO26 1.0 WebUI") as demo:

        # ── 顶部标题 ──────────────────────────────────────────────────────
        gr.HTML(
            '<div class="yolo-title">'
            '<h1>YOLO26 1.0</h1>'
            '<p>视觉识别工作台 &mdash; 检测 &middot; 分割 &middot; 姿态 &middot; 分类 &middot; OBB</p>'
            '</div>'
        )

        # ── 全局设备选择 ──────────────────────────────────────────────────
        device_input = gr.Radio(
            device_options, label="推理 / 训练设备",
            value=default_device, show_label=True,
        )

        # ══════════════════════════════════════════════════════════════════════
        #  Tab 1：预测
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("预测"):
            with gr.Row():
                with gr.Column(scale=1):
                    pred_task   = gr.Dropdown(list(TASK_FOLDERS.keys()), label="任务类型", value="检测")
                    pred_model  = gr.Dropdown(
                        choices=mgr.get_available_models("检测"),
                        label="选择模型",
                        value=None,
                    )
                    pred_image  = gr.Image(type="numpy", label="输入图像")
                    with gr.Accordion("高级参数", open=False):
                        pred_conf     = gr.Slider(0.05, 1.0, DEFAULT_CONF, step=0.05, label="置信度")
                        pred_iou      = gr.Slider(0.1,  1.0, DEFAULT_IOU,  step=0.05, label="IOU")
                        pred_max_det  = gr.Number(DEFAULT_MAX_DET, label="最大检测数", precision=0)
                        pred_classes  = gr.Textbox("", label="类别过滤（逗号分隔索引）")
                        pred_agnostic = gr.Checkbox(False, label="类别无关 NMS")
                        pred_augment  = gr.Checkbox(False, label="TTA 增强")
                        pred_fp16     = gr.Checkbox(False, label="FP16 半精度 (GPU)")
                    pred_btn = gr.Button("开始预测", variant="primary")

                with gr.Column(scale=1):
                    pred_out_img = gr.Image(type="numpy", label="预测结果")
                    pred_status  = gr.HTML(label="状态")
                    pred_json    = gr.JSON(label="分类概率")

            pred_task.change(update_model_dropdown, pred_task, pred_model)
            pred_btn.click(
                predict_image,
                [pred_image, pred_task, pred_model, device_input,
                 pred_conf, pred_iou, pred_max_det, pred_classes, pred_agnostic, pred_augment, pred_fp16],
                [pred_out_img, pred_status, pred_json],
            )

        # ══════════════════════════════════════════════════════════════════════
        #  Tab 2：视频推理
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("视频推理"):
            with gr.Row():
                with gr.Column(scale=1):
                    vt_task  = gr.Dropdown(list(TASK_FOLDERS.keys()), label="任务类型", value="检测")
                    vt_model = gr.Dropdown(
                        choices=mgr.get_available_models("检测"),
                        label="选择模型",
                        value=None,
                    )
                    vt_video = gr.Video(label="输入视频")
                    with gr.Accordion("高级参数", open=False):
                        vt_conf        = gr.Slider(0.05, 1.0, DEFAULT_CONF, step=0.05, label="置信度")
                        vt_iou         = gr.Slider(0.1,  1.0, DEFAULT_IOU,  step=0.05, label="IOU")
                        vt_max_det     = gr.Number(DEFAULT_MAX_DET, label="最大检测数", precision=0)
                        vt_classes     = gr.Textbox("", label="类别过滤")
                        vt_agnostic    = gr.Checkbox(False, label="类别无关 NMS")
                        vt_augment     = gr.Checkbox(False, label="TTA 增强")
                        vt_fp16        = gr.Checkbox(False, label="FP16 半精度 (GPU)")
                        vt_pose_export = gr.Checkbox(False, label="同步导出姿态 Excel（仅姿态任务）")
                    vt_btn = gr.Button("开始视频推理", variant="primary")

                with gr.Column(scale=1):
                    vt_out    = gr.Video(label="推理结果")
                    vt_status = gr.HTML(label="状态")
                    vt_excel  = gr.File(label="姿态 Excel", visible=False)

            vt_task.change(update_model_dropdown, vt_task, vt_model)
            vt_btn.click(
                predict_video,
                [vt_video, vt_task, vt_model, device_input,
                 vt_conf, vt_iou, vt_max_det, vt_classes,
                 vt_agnostic, vt_augment, vt_fp16, vt_pose_export],
                [vt_out, vt_status, vt_excel],
            )

        # ══════════════════════════════════════════════════════════════════════
        #  Tab 3：姿态分析（生物力学）
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("姿态分析"):
            gr.Markdown(
                "基于 YOLO26 姿态估计的运动生物力学分析："
                "关节角度 · 质心轨迹 · 运动学参数"
            )

            _pose_models = mgr.get_available_models("姿态")

            # ── 子 Tab：单帧分析 ─────────────────────────────────────────
            with gr.Tab("单帧分析"):
                with gr.Row():
                    with gr.Column(scale=1):
                        sf_model = gr.Dropdown(
                            choices=_pose_models, label="姿态模型", value=None
                        )
                        sf_image = gr.Image(type="numpy", label="上传运动图像")
                        sf_target = gr.Number(0, label="分析目标编号 (0=自动选择)", precision=0)
                        with gr.Row():
                            sf_show_angles = gr.Checkbox(True, label="显示角度标注")
                            sf_show_com = gr.Checkbox(True, label="显示质心")
                        sf_btn = gr.Button("开始分析", variant="primary")

                    with gr.Column(scale=1):
                        sf_overlay = gr.Image(type="numpy", label="生物力学分析图")
                        sf_angle_table = gr.DataFrame(
                            headers=["关节名称", "角度 (°)", "状态"],
                            label="关节角度表",
                        )
                        sf_com_info = gr.Textbox(label="质心信息", lines=2)

                def on_single_frame(image, model_name, device, target, show_angles, show_com):
                    if image is None:
                        return None, None, "请上传图像"
                    image = _unpack_image(image)
                    result = predictor.infer_image(
                        image, "姿态", model_name, device, conf=0.25, iou=0.7, max_det=300,
                    )
                    if not result.pose_keypoints:
                        return None, None, "未检测到人体"

                    kp_xy = np.array([p.keypoints[:, :2] for p in result.pose_keypoints])
                    kp_conf = np.array([p.keypoints[:, 2] for p in result.pose_keypoints])
                    boxes = np.array([p.bbox_xyxy for p in result.pose_keypoints])

                    if target and target > 0:
                        best = min(int(target) - 1, len(kp_xy) - 1)
                    else:
                        best = select_primary_subject(kp_conf, boxes)
                    best_kp_xy, best_kp_conf = kp_xy[best], kp_conf[best]

                    angles_data = compute_all_angles(best_kp_xy, best_kp_conf)
                    com_data = compute_center_of_mass(best_kp_xy)

                    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.shape[-1] == 3 else image
                    overlay = draw_biomechanics_overlay(bgr, best_kp_xy, best_kp_conf, show_angles, show_com)
                    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

                    table = []
                    for jn, info in angles_data["joint_angles"].items():
                        v = info["value"]
                        table.append([
                            info["cn_name"],
                            f"{v:.1f}" if v is not None else "N/A",
                            info["status"],
                        ])

                    com = com_data.get("com")
                    com_str = f"COM: ({com[0]:.1f}, {com[1]:.1f}) px | 有效质量比例: {com_data.get('valid_mass_fraction', 0):.1%}" if com else "COM: 无法计算"
                    return overlay_rgb, table, com_str

                sf_btn.click(
                    on_single_frame,
                    [sf_image, sf_model, device_input, sf_target, sf_show_angles, sf_show_com],
                    [sf_overlay, sf_angle_table, sf_com_info],
                )

            # ── 子 Tab：批量分析 ─────────────────────────────────────────
            with gr.Tab("批量分析"):
                with gr.Row():
                    with gr.Column(scale=1):
                        batch_model = gr.Dropdown(
                            choices=_pose_models, label="姿态模型", value=None
                        )
                        batch_files = gr.File(
                            label="上传多张运动图像", file_count="multiple",
                            file_types=[".jpg", ".jpeg", ".png"],
                        )
                        batch_target = gr.Number(0, label="分析目标编号 (0=自动选择)", precision=0)
                        batch_btn = gr.Button("开始批量分析", variant="primary")

                    with gr.Column(scale=1):
                        batch_gallery = gr.Gallery(label="生物力学分析结果", columns=2, height="500px")
                        batch_table = gr.DataFrame(
                            headers=["图片名称", "左肘", "右肘", "左肩", "右肩", "左髋", "右髋", "左膝", "右膝", "左踝", "右踝", "躯干倾角", "颈部角度"],
                            label="关节角度对照表 (°)",
                        )
                        batch_download = gr.File(label="批量导出Excel", visible=False)

                def on_batch_analyze(files, model_name, device, target):
                    if not files:
                        return None, [], gr.update(visible=False)
                    gallery_imgs = []
                    all_angle_data = {}
                    kp_list_all = []
                    angle_order = [
                        "left_elbow", "right_elbow", "left_shoulder", "right_shoulder",
                        "left_hip", "right_hip", "left_knee", "right_knee",
                        "left_ankle", "right_ankle", "trunk_inclination", "neck_angle",
                    ]
                    cn_names = ["左肘", "右肘", "左肩", "右肩", "左髋", "右髋", "左膝", "右膝", "左踝", "右踝", "躯干倾角", "颈部角度"]

                    for f in files:
                        fpath = f if isinstance(f, str) else (f.name if hasattr(f, 'name') else str(f))
                        fname = os.path.basename(fpath)
                        img = cv2.imread(fpath)
                        if img is None:
                            continue
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        result = predictor.infer_image(
                            img_rgb, "姿态", model_name, device, conf=0.25, iou=0.7, max_det=300,
                        )
                        if not result.pose_keypoints:
                            continue

                        kp_xy = np.array([p.keypoints[:, :2] for p in result.pose_keypoints])
                        kp_conf = np.array([p.keypoints[:, 2] for p in result.pose_keypoints])
                        boxes = np.array([p.bbox_xyxy for p in result.pose_keypoints])
                        if target and target > 0:
                            best = min(int(target) - 1, len(kp_xy) - 1)
                        else:
                            best = select_primary_subject(kp_conf, boxes)
                        best_kp_xy, best_kp_conf = kp_xy[best], kp_conf[best]

                        angles_data = compute_all_angles(best_kp_xy, best_kp_conf)
                        overlay = draw_biomechanics_overlay(img, best_kp_xy, best_kp_conf, True, True)
                        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
                        gallery_imgs.append((overlay_rgb, fname))

                        row_angles = []
                        for jn in angle_order:
                            info = angles_data["joint_angles"].get(jn, {})
                            v = info.get("value")
                            row_angles.append(f"{v:.1f}" if v is not None else "N/A")
                        all_angle_data[fname] = row_angles

                        kp_list_all.append({
                            "keypoints_xy": kp_xy, "keypoints_conf": kp_conf,
                            "boxes_xyxy": boxes, "boxes_conf": np.array([p.det_conf for p in result.pose_keypoints]),
                            "best_idx": best, "image_name": fname, "frame_idx": 0,
                        })

                    tbl = [[name] + vals for name, vals in all_angle_data.items()]
                    excel_path = None
                    if kp_list_all:
                        from export.excel_writer import write_biomechanics_excel
                        kp_rows, a_rows, c_rows, k_rows, s_rows, _, _ = _build_biomech_rows(kp_list_all, fps=0)
                        excel_path = write_biomechanics_excel(kp_rows, a_rows, c_rows, k_rows, s_rows, "batch")

                    return (
                        gallery_imgs if gallery_imgs else None,
                        tbl if tbl else [],
                        gr.update(visible=True, value=excel_path) if excel_path else gr.update(visible=False),
                    )

                batch_btn.click(
                    on_batch_analyze,
                    [batch_files, batch_model, device_input, batch_target],
                    [batch_gallery, batch_table, batch_download],
                )

            # ── 子 Tab：视频分析 ─────────────────────────────────────────
            with gr.Tab("视频分析"):
                gr.Markdown("上传运动视频 → 逐帧推理 → 角度时序图 + COM轨迹 + 统计摘要 → 导出")
                with gr.Row():
                    with gr.Column(scale=1):
                        ve_video = gr.Video(label="上传运动视频")
                        ve_model = gr.Dropdown(
                            choices=_pose_models, label="姿态模型", value=None
                        )
                        ve_target = gr.Number(0, label="分析目标编号 (0=自动选择)", precision=0)
                        ve_sample = gr.Number(1, label="帧采样间隔 (1=全部分析)", precision=0)
                        with gr.Row():
                            ve_smooth_enable = gr.Checkbox(SMOOTHING_DEFAULT_ENABLED, label="启用关键点平滑")
                            ve_smooth_cutoff = gr.Slider(1, 20, SMOOTHING_DEFAULT_CUTOFF, step=0.5, label="滤波截止频率 (Hz)")
                        ve_format = gr.Radio(["Excel (.xlsx)", "CSV (.zip)"], label="导出格式", value="Excel (.xlsx)")
                        ve_btn = gr.Button("开始分析", variant="primary")

                    with gr.Column(scale=1):
                        ve_status = gr.Textbox(label="分析状态")
                        with gr.Tabs():
                            with gr.Tab("上肢角度"):
                                ve_upper_plot = gr.Plot(label="上肢关节角度")
                            with gr.Tab("下肢角度"):
                                ve_lower_plot = gr.Plot(label="下肢关节角度")
                            with gr.Tab("躯干与颈部"):
                                ve_trunk_plot = gr.Plot(label="躯干与颈部角度")
                        ve_com_plot = gr.Plot(label="质心轨迹")
                        ve_stats = gr.DataFrame(
                            headers=["关节名称", "平均值 (°)", "最大值 (°)", "最小值 (°)", "活动范围 ROM (°)", "标准差 (°)", "有效帧数"],
                            label="统计摘要",
                        )
                        with gr.Row():
                            ve_export_btn = gr.Button("重新导出数据文件")
                            ve_download = gr.File(label="下载文件", visible=True)

                ve_state = gr.State({})

                def on_video_analyze(video, model_name, device, target, sample_interval,
                                     smooth_enable, smooth_cutoff, exp_fmt):
                    if video is None:
                        return [None]*5 + [gr.update(value={})] + ["请上传视频"] + [gr.update(value=None)]

                    if isinstance(video, dict):
                        vpath = video.get('name', video)
                    else:
                        vpath = video

                    all_records = []
                    out_path = os.path.join(_ensure_exports(), f"pose_video_{_timestamp()}.mp4")

                    def _callback(frame_bgr, frame_idx):
                        r = predictor.infer_frame(frame_bgr, "姿态", model_name, device, conf=0.25, iou=0.7, max_det=300)
                        if r.pose_keypoints:
                            kp_xy = np.array([p.keypoints[:, :2] for p in r.pose_keypoints])
                            kp_conf = np.array([p.keypoints[:, 2] for p in r.pose_keypoints])
                            boxes = np.array([p.bbox_xyxy for p in r.pose_keypoints])
                            all_records.append({
                                "keypoints_xy": kp_xy, "keypoints_conf": kp_conf,
                                "boxes_xyxy": boxes, "boxes_conf": np.array([p.det_conf for p in r.pose_keypoints]),
                                "frame_idx": frame_idx,
                            })
                        return r.annotated_frame_bgr, len(r.pose_keypoints)

                    try:
                        out_path, _ = vp.process(vpath, _callback, out_path,
                                                  every_n_frames=max(1, int(sample_interval)),
                                                  progress_callback=lambda pct, msg: None)
                    except Exception as e:
                        logger.error("视频分析失败：%s", e, exc_info=True)
                        return [None]*5 + [gr.update(value={})] + [f"处理失败: {e}"] + [gr.update(value=None)]

                    if not all_records:
                        return [None]*5 + [gr.update(value={})] + ["无检测结果"] + [gr.update(value=None)]

                    cap = cv2.VideoCapture(vpath)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    cap.release()

                    # Select primary subject per frame
                    for fd in all_records:
                        best = select_primary_subject(fd["keypoints_conf"], fd["boxes_xyxy"])
                        fd["best_idx"] = best
                        fd["image_name"] = f"frame_{fd['frame_idx']:06d}"

                    # Smoothing
                    if smooth_enable and fps > 1 and len(all_records) >= SMOOTHING_MIN_FRAMES:
                        smooth_keypoints(all_records, fps, cutoff=smooth_cutoff)

                    # Build export rows + biomechanics
                    kp_rows, a_rows, c_rows, k_rows, s_rows, all_angles, ang_kin = _build_biomech_rows(all_records, fps)

                    com_positions = [(r[3], r[4]) if len(r) >= 5 and r[3] is not None else None for r in c_rows]
                    upper_fig = generate_angle_time_series(ang_kin, fps, "upper")
                    lower_fig = generate_angle_time_series(ang_kin, fps, "lower")
                    trunk_fig = generate_angle_time_series(ang_kin, fps, "trunk")
                    com_fig = generate_com_trajectory(com_positions)
                    # Convert dict rows to list[list] for Gradio 6.x DataFrame
                    _stat_headers = ["关节名称", "平均值 (°)", "最大值 (°)", "最小值 (°)", "活动范围 ROM (°)", "标准差 (°)", "有效帧数"]
                    stats_list = [[r.get(h, "N/A") for h in _stat_headers] for r in s_rows]

                    # Export
                    prefix = "video"
                    if exp_fmt == "Excel (.xlsx)":
                        file_path = write_biomechanics_excel(kp_rows, a_rows, c_rows, k_rows, s_rows, prefix)
                    else:
                        file_path = write_biomechanics_csv(kp_rows, a_rows, c_rows, k_rows, s_rows, prefix)

                    import uuid
                    cache_key = str(uuid.uuid4())
                    _export_cache[cache_key] = {
                        "kp_rows": kp_rows, "a_rows": a_rows, "c_rows": c_rows,
                        "k_rows": k_rows, "s_rows": s_rows,
                        "exp_fmt": exp_fmt, "prefix": prefix,
                    }
                    state = {"cache_key": cache_key, "file_path": file_path}

                    return (
                        upper_fig, lower_fig, trunk_fig, com_fig, stats_list,
                        gr.update(value=state),
                        f"分析完成: {len(all_records)} 帧有检测 | 已导出: {file_path}",
                        gr.update(value=file_path),
                    )

                ve_btn.click(
                    on_video_analyze,
                    [ve_video, ve_model, device_input, ve_target, ve_sample,
                     ve_smooth_enable, ve_smooth_cutoff, ve_format],
                    [ve_upper_plot, ve_lower_plot, ve_trunk_plot, ve_com_plot, ve_stats, ve_state, ve_status, ve_download],
                )

                def on_re_export(state):
                    if not state:
                        return gr.update(value=None)
                    cache_key = state.get("cache_key")
                    data = _export_cache.pop(cache_key, {}) if cache_key else {}
                    if not data:
                        return gr.update(value=None)
                    if data.get("exp_fmt") == "Excel (.xlsx)":
                        path = write_biomechanics_excel(
                            data["kp_rows"], data["a_rows"], data["c_rows"],
                            data["k_rows"], data["s_rows"], data["prefix"],
                        )
                    else:
                        path = write_biomechanics_csv(
                            data["kp_rows"], data["a_rows"], data["c_rows"],
                            data["k_rows"], data["s_rows"], data["prefix"],
                        )
                    return gr.update(value=path)

                ve_export_btn.click(on_re_export, [ve_state], [ve_download])

        # ══════════════════════════════════════════════════════════════════════
        #  Tab 4：训练
        # ══════════════════════════════════════════════════════════════════════
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("训练"):
            with gr.Row():
                # ── 左列：基础参数 ──
                with gr.Column(scale=1):
                    gr.Markdown("### 基础参数")
                    with gr.Row():
                        tr_task   = gr.Dropdown(list(TASK_FOLDERS.keys()), label="任务类型")
                        tr_model  = gr.Dropdown(choices=[], label="选择模型")
                    with gr.Row():
                        tr_data   = gr.Textbox("my_dataset", label="数据集根目录路径")
                        tr_imgsz  = gr.Number(TRAIN_DEFAULTS["imgsz"], label="图像尺寸", precision=0)
                    with gr.Row():
                        tr_epochs = gr.Number(TRAIN_DEFAULTS["epochs"], label="训练轮数", precision=0)
                        tr_batch  = gr.Number(TRAIN_DEFAULTS["batch"], label="批量大小", precision=0)
                    with gr.Row():
                        tr_inctest = gr.Checkbox(True, label="包含测试集")
                        tr_tsize   = gr.Slider(0.05, 0.5, 0.2, label="测试集比例")
                        tr_vsize   = gr.Slider(0.05, 0.5, 0.2, label="验证集比例")

                # ── 右列：高级参数 ──
                with gr.Column(scale=1):
                    with gr.Accordion("高级训练参数", open=False):
                        with gr.Row():
                            tr_patience  = gr.Number(TRAIN_DEFAULTS["patience"],       label="早停耐心", precision=0)
                            tr_optimizer = gr.Dropdown(
                                ["SGD", "Adam", "AdamW", "RMSProp"],
                                label="优化器", value=TRAIN_DEFAULTS["optimizer"],
                            )
                        with gr.Row():
                            tr_lr0       = gr.Number(TRAIN_DEFAULTS["lr0"],            label="初始学习率")
                            tr_lrf       = gr.Number(TRAIN_DEFAULTS["lrf"],            label="最终学习率因子")
                            tr_momentum  = gr.Number(TRAIN_DEFAULTS["momentum"],       label="动量")
                        with gr.Row():
                            tr_wd        = gr.Number(TRAIN_DEFAULTS["weight_decay"],   label="权重衰减")
                            tr_we        = gr.Number(TRAIN_DEFAULTS["warmup_epochs"],  label="预热轮数")
                            tr_wm        = gr.Number(TRAIN_DEFAULTS["warmup_momentum"],label="预热动量")
                        with gr.Row():
                            tr_wblr      = gr.Number(TRAIN_DEFAULTS["warmup_bias_lr"], label="预热偏置 LR")
                            tr_box       = gr.Number(TRAIN_DEFAULTS["box"],            label="框损失增益")
                            tr_cls       = gr.Number(TRAIN_DEFAULTS["cls"],            label="类别损失增益")
                        with gr.Row():
                            tr_dfl       = gr.Number(TRAIN_DEFAULTS["dfl"],            label="DFL 损失增益")
                            tr_pose      = gr.Number(TRAIN_DEFAULTS["pose"],           label="姿态损失增益")
                            tr_kobj      = gr.Number(TRAIN_DEFAULTS["kobj"],           label="关键点目标损失增益")
                        with gr.Row():
                            tr_ls        = gr.Number(TRAIN_DEFAULTS["label_smoothing"],label="标签平滑")
                            tr_nbs       = gr.Number(TRAIN_DEFAULTS["nbs"],            label="标称批量大小", precision=0)
                            tr_maskratio = gr.Number(TRAIN_DEFAULTS["mask_ratio"],     label="遮罩比例", precision=0)
                        with gr.Row():
                            tr_overlap   = gr.Checkbox(TRAIN_DEFAULTS["overlap_mask"], label="重叠遮罩")
                            tr_dropout   = gr.Number(TRAIN_DEFAULTS["dropout"],        label="Dropout")
                            tr_augment   = gr.Checkbox(TRAIN_DEFAULTS["augment"],      label="数据增强")
                        with gr.Row():
                            tr_mixup     = gr.Slider(0, 1, TRAIN_DEFAULTS["mixup"],    label="Mixup 强度")
                            tr_copypaste = gr.Slider(0, 1, TRAIN_DEFAULTS["copy_paste"],label="Copy-Paste 强度")
                            tr_mosaic    = gr.Slider(0, 1, TRAIN_DEFAULTS["mosaic"],   label="Mosaic 强度")
                            tr_amp       = gr.Checkbox(TRAIN_DEFAULTS["amp"],          label="AMP 混合精度")

            tr_btn    = gr.Button("开始训练", variant="primary")
            tr_output = gr.HTML(label="训练结果")

            tr_task.change(update_model_dropdown, tr_task, tr_model)
            tr_btn.click(
                run_train,
                [tr_data, tr_epochs, tr_task, tr_model, device_input,
                 tr_inctest, tr_tsize, tr_vsize, tr_batch, tr_imgsz,
                 tr_patience, tr_optimizer, tr_lr0, tr_lrf, tr_momentum,
                 tr_wd, tr_we, tr_wm, tr_wblr, tr_box, tr_cls, tr_dfl,
                 tr_pose, tr_kobj, tr_ls, tr_nbs, tr_overlap, tr_maskratio,
                 tr_dropout, tr_augment, tr_mixup, tr_copypaste, tr_mosaic, tr_amp],
                tr_output,
            )

        # ══════════════════════════════════════════════════════════════════════
        #  Tab 5：验证
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("验证"):
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Row():
                        vl_task  = gr.Dropdown(list(TASK_FOLDERS.keys()), label="任务类型")
                        vl_model = gr.Dropdown(choices=[], label="选择模型")
                    with gr.Row():
                        vl_data  = gr.Textbox("", label="dataset.yaml 路径")
                        vl_batch = gr.Number(32,  label="批量大小", precision=0)
                        vl_imgsz = gr.Number(640, label="图像尺寸", precision=0)
                    with gr.Row():
                        vl_conf   = gr.Slider(0.05, 1.0, 0.25, step=0.05, label="置信度")
                        vl_iou    = gr.Slider(0.1,  1.0, 0.7,  step=0.05, label="IOU")
                        vl_maxdet = gr.Number(300, label="最大检测数", precision=0)
                    with gr.Row():
                        vl_half   = gr.Checkbox(False, label="半精度 (FP16)")
                        vl_plots  = gr.Checkbox(True,  label="生成图表")

                with gr.Column(scale=1):
                    vl_btn    = gr.Button("开始验证", variant="primary")
                    vl_output = gr.HTML(label="验证结果")

            vl_task.change(update_model_dropdown, vl_task, vl_model)
            vl_btn.click(
                run_validate,
                [vl_data, vl_task, vl_model, device_input,
                 vl_batch, vl_imgsz, vl_conf, vl_iou, vl_maxdet, vl_half, vl_plots],
                vl_output,
            )

        # ══════════════════════════════════════════════════════════════════════
        #  Tab 6：模型导出
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("模型导出"):
            ex_task   = gr.Dropdown(list(TASK_FOLDERS.keys()), label="任务类型")
            ex_model  = gr.Dropdown(choices=[], label="选择模型")
            ex_format = gr.Dropdown(
                ["onnx", "openvino", "engine", "coreml",
                 "saved_model", "pb", "tflite", "edgetpu", "tfjs"],
                label="导出格式", value="onnx",
            )
            with gr.Accordion("高级参数", open=False):
                ex_imgsz    = gr.Number(640,  label="图像尺寸", precision=0)
                ex_batch    = gr.Number(1,    label="批量大小", precision=0)
                ex_half     = gr.Checkbox(False, label="半精度 (FP16)")
                ex_int8     = gr.Checkbox(False, label="INT8 量化")
                ex_dynamic  = gr.Checkbox(False, label="动态轴")
                ex_simplify = gr.Checkbox(True,  label="简化模型")
                ex_opset    = gr.Number(17,   label="ONNX OpSet", precision=0)
            ex_btn    = gr.Button("导出模型", variant="primary")
            ex_output = gr.HTML(label="导出结果")

            ex_task.change(update_model_dropdown, ex_task, ex_model)
            ex_btn.click(
                run_export,
                [ex_format, ex_task, ex_model, device_input,
                 ex_imgsz, ex_batch, ex_half, ex_int8, ex_dynamic, ex_simplify, ex_opset],
                ex_output,
            )

    return demo


# ═══════════════════════════════════════════════════════════════════════════
#  启动
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 1. 先初始化所有单例（torch / ultralytics 在各单例 __init__ 中延迟导入）
    logger.info("=" * 60)
    logger.info("YOLO26 1.0 启动中（不要关闭此窗口）...")
    logger.info("=" * 60)
    _init_globals()

    # 2. 再构建 UI（此时 mgr 已就绪）
    demo = build_demo()

    # 3. 启动 WebUI
    logger.info(
        "YOLO26 1.0 WebUI 启动完毕！请手动打开浏览器访问："
        "http://%s:%d",
        SERVER_HOST, SERVER_PORT,
    )
    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.blue,
    )
    demo.queue(default_concurrency_limit=3)
    demo.launch(
        server_name=SERVER_HOST,
        server_port=SERVER_PORT,
        inbrowser=False,
        share=SHARE,
        show_error=True,
        theme=theme,
    )
