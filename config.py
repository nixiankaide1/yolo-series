"""
YOLO26 1.0 - 全局配置模块
================================
所有超参数、路径、模型定义集中在此管理。
修改配置时，只需改动本文件，其余模块自动生效。

工程规范：
  - 所有路径使用 BASE_DIR 作为锚点，不依赖工作目录
  - 枚举值使用字典常量，避免魔法字符串散落各处
  - 新增模型类型时，只需在 TASK_FOLDERS 和 ONLINE_MODELS 中追加一行
"""

import os

# ── 项目根目录（以本文件为锚点） ──────────────────────────────────────────
BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))

# ── 衍生路径 ─────────────────────────────────────────────────────────────
MODELS_DIR:  str = os.path.join(BASE_DIR, "models")
EXPORTS_DIR: str = os.path.join(BASE_DIR, "exports")
RUNS_DIR:    str = os.path.join(BASE_DIR, "runs")
DATASET_DIR: str = os.path.join(BASE_DIR, "my_dataset")
FFMPEG_PATH: str = os.path.join(BASE_DIR, "FFmpeg", "bin", "ffmpeg.exe")

# ── 共享模型目录（多项目共用权重，可按需修改） ─────────────────────────
SHARED_MODELS_DIR: str = "E:/YOLO26model/models"

# ── 任务类型 → 模型子目录映射 ──────────────────────────────────────────────
TASK_FOLDERS: dict[str, str] = {
    "检测":  "detection",
    "分割":  "segmentation",
    "姿态":  "pose",
    "分类":  "classification",
    "OBB":   "obb",
}

# ── 在线可下载模型（未在本地 models/ 中找到时自动触发下载） ─────────────────
ONLINE_MODELS: dict[str, list[str]] = {
    "检测": [
        "yolo26n.pt", "yolo26s.pt", "yolo26m.pt", "yolo26l.pt", "yolo26x.pt",
    ],
    "分割": [
        "yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt",
        "yolo26l-seg.pt", "yolo26x-seg.pt",
    ],
    "姿态": [
        "yolo26n-pose.pt", "yolo26s-pose.pt", "yolo26m-pose.pt",
        "yolo26l-pose.pt", "yolo26x-pose.pt",
    ],
    "分类": [
        "yolo26n-cls.pt", "yolo26s-cls.pt", "yolo26m-cls.pt",
        "yolo26l-cls.pt", "yolo26x-cls.pt",
    ],
    "OBB": [
        "yolo26n-obb.pt", "yolo26s-obb.pt", "yolo26m-obb.pt",
        "yolo26l-obb.pt", "yolo26x-obb.pt",
    ],
}

# ── 默认推理参数（RTX 4060 Laptop 调优值） ────────────────────────────────
DEFAULT_CONF:    float = 0.25   # 置信度阈值
DEFAULT_IOU:     float = 0.70   # NMS IOU 阈值
DEFAULT_IMGSZ:   int   = 640    # 推理分辨率（模型输入边长）
DEFAULT_MAX_DET: int   = 300    # 单帧最大检测目标数
DEFAULT_HALF:    bool  = False  # FP16（导出 / 批量推理时可开启）

# ── 默认训练参数 ──────────────────────────────────────────────────────────
TRAIN_DEFAULTS: dict = {
    "epochs":          100,
    "batch":           16,
    "imgsz":           640,
    "patience":        50,
    "optimizer":       "SGD",
    "lr0":             0.01,
    "lrf":             0.01,
    "momentum":        0.937,
    "weight_decay":    0.0005,
    "warmup_epochs":   3.0,
    "warmup_momentum": 0.8,
    "warmup_bias_lr":  0.1,
    "box":             7.5,
    "cls":             0.5,
    "dfl":             1.5,
    "pose":            12.0,
    "kobj":            2.0,
    "label_smoothing": 0.0,
    "nbs":             64,
    "overlap_mask":    True,
    "mask_ratio":      4,
    "dropout":         0.0,
    "amp":             True,
    "augment":         True,
    "mixup":           0.1,
    "copy_paste":      0.1,
    "mosaic":          1.0,
    "cache":           False,
}

# ── COCO-17 关键点标准定义（姿态任务） ──────────────────────────────────────
COCO_KEYPOINT_NAMES: list[str] = [
    "nose",           # 0  鼻子
    "left_eye",       # 1  左眼
    "right_eye",      # 2  右眼
    "left_ear",       # 3  左耳
    "right_ear",      # 4  右耳
    "left_shoulder",  # 5  左肩
    "right_shoulder", # 6  右肩
    "left_elbow",     # 7  左肘
    "right_elbow",    # 8  右肘
    "left_wrist",     # 9  左腕
    "right_wrist",    # 10 右腕
    "left_hip",       # 11 左髋
    "right_hip",      # 12 右髋
    "left_knee",      # 13 左膝
    "right_knee",     # 14 右膝
    "left_ankle",     # 15 左踝
    "right_ankle",    # 16 右踝
]

# COCO 骨骼连接对（用于可视化时绘制骨骼线）
SKELETON_CONNECTIONS: list[tuple[int, int]] = [
    # 左腿
    (15, 13), (13, 11),
    # 右腿
    (16, 14), (14, 12),
    # 髋部交叉
    (11, 12),
    # 躯干两侧
    (5, 11), (6, 12),
    # 肩部交叉
    (5, 6),
    # 左臂
    (5, 7), (7, 9),
    # 右臂
    (6, 8), (8, 10),
    # 面部
    (1, 2), (0, 1), (0, 2),
    (1, 3), (2, 4),
    (3, 5), (4, 6),
]

# 骨骼连接颜色分组（用于 biomechanics 可视化）
SKELETON_CONNECTION_COLORS: dict[str, tuple[int, int, int]] = {
    "left_leg":   (255, 107, 53),
    "right_leg":  (78, 205, 196),
    "left_arm":   (255, 107, 53),
    "right_arm":  (78, 205, 196),
    "trunk":      (149, 165, 166),
    "face":       (247, 220, 111),
}

# COCO-17 关键点中文名称映射
COCO_KEYPOINT_NAMES_CN: dict[str, str] = {
    "nose": "鼻子", "left_eye": "左眼", "right_eye": "右眼",
    "left_ear": "左耳", "right_ear": "右耳",
    "left_shoulder": "左肩", "right_shoulder": "右肩",
    "left_elbow": "左肘", "right_elbow": "右肘",
    "left_wrist": "左腕", "right_wrist": "右腕",
    "left_hip": "左髋", "right_hip": "右髋",
    "left_knee": "左膝", "right_knee": "右膝",
    "left_ankle": "左踝", "right_ankle": "右踝",
}

# ── 时序平滑滤波参数 ────────────────────────────────────────────────────
SMOOTHING_DEFAULT_ENABLED: bool = True
SMOOTHING_DEFAULT_CUTOFF: float = 10.0   # Butterworth 截止频率 (Hz)
SMOOTHING_ORDER:         int   = 4
SMOOTHING_MIN_FRAMES:    int   = 16       # > filtfilt padlen (3 * order = 15)

# 关键点置信度阈值（用于判断角度质量）
CONFIDENCE_THRESHOLD: float = 0.3

# ── 标签中英文翻译表 ─────────────────────────────────────────────────────
LABEL_TRANSLATIONS: dict[str, str] = {
    "person": "人", "bicycle": "自行车", "car": "汽车",
    "motorcycle": "摩托车", "airplane": "飞机", "bus": "公交车",
    "train": "火车", "truck": "卡车", "boat": "船",
    "traffic light": "交通灯", "fire hydrant": "消防栓",
    "stop sign": "停止标志", "bench": "长凳", "bird": "鸟",
    "cat": "猫", "dog": "狗", "horse": "马", "cow": "牛",
    "elephant": "大象", "bear": "熊", "backpack": "背包",
    "umbrella": "雨伞", "handbag": "手提包", "tie": "领带",
    "suitcase": "行李箱", "sports ball": "运动球",
    "skateboard": "滑板", "bottle": "瓶子", "cup": "杯子",
    "chair": "椅子", "couch": "沙发", "bed": "床",
    "tv": "电视", "laptop": "笔记本电脑", "mouse": "鼠标",
    "keyboard": "键盘", "cell phone": "手机", "book": "书",
    "clock": "时钟", "scissors": "剪刀",
}

# ── Gradio 服务器配置 ──────────────────────────────────────────────────────
SERVER_HOST: str = "127.0.0.1"
SERVER_PORT: int = 7861          # 与 YOLO11 3.0 (7860) 区分，可同时运行
SHARE:       bool = False

# Gradio 版本要求：>= 5.0.0（5.x 移除了 gr.update()，采用直接返回值模式）
GRADIO_VERSION: str = ">=5.0.0,<6.0.0"
