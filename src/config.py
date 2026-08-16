"""
config.py — 集中管理 YOLOv11 实时识别项目所有常量、默认参数和路径
替换原 app.py 中的散落常量定义（原 L207-212）
"""
from pathlib import Path

# ======================== 推理参数默认值 ========================
DEFAULT_CONFIDENCE = 0.25       # 默认置信度阈值
DISPLAY_FPS_MS     = 33           # 显示刷新间隔 (ms)，约 30 FPS
MAX_DETECTION_BOXES = 300        # 模型最大检测框数
KEYPOINT_CONF_THRESHOLD = 0.5    # 关键点置信度阈值
COUNT_LINE_MATCH_DIST   = 50       # 计数线匹配距离阈值 (像素)

# ======================== 推理线程 / 队列 ========================
FRAME_QUEUE_MAXLEN = 3            # 推理帧队列最大长度（原1→3，减少高FPS丢帧）
DISPLAY_TIMER_MS   = 33           # 显示定时器间隔 (ms)，与 DISPLAY_FPS_MS 同步

# ======================== 模型下载 ========================
MODEL_DOWNLOAD_BASE = "https://github.com/ultralytics/assets/releases/download/v8.3.30/"

# ======================== 路径 ========================
PROJECT_ROOT   = Path(__file__).resolve().parent.parent
MODELS_DIR     = PROJECT_ROOT / "models"
DETECTION_RESULTS_DIR = PROJECT_ROOT / "detection_results"

for _d in (MODELS_DIR, DETECTION_RESULTS_DIR):
    _d.mkdir(exist_ok=True, parents=True)

# ======================== 姿态估计：COCO 17 关键点索引 ========================
# 0:nose 1:left_eye 2:right_eye 3:left_ear 4:right_ear
# 5:left_shoulder 6:right_shoulder 7:left_elbow 8:right_elbow
# 9:left_wrist 10:right_wrist 11:left_hip 12:right_hip
# 13:left_knee 14:right_knee 15:left_ankle 16:right_ankle
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# ======================== 运动学分析：关节角度定义 ========================
# 每个条目：(关节名, (p1_idx, vertex_idx, p2_idx), 显示颜色BGR)
JOINT_ANGLES = [
    ("left_elbow",  (5, 7, 9),   (0, 0, 255)),    # 左肘（肩-肘-腕）：BGR 红色
    ("right_elbow", (6, 8, 10), (0, 255, 0)),    # 右肘：BGR 绿色
    ("left_shoulder", (11, 5, 7), (255, 0, 0)),  # 左肩（髋-肩-肘）：BGR 蓝色
    ("right_shoulder", (12, 6, 8), (255, 255, 0)), # 右肩：BGR 青色
    ("left_hip", (5, 11, 13),  (255, 0, 255)), # 左髋（肩-髋-膝）：BGR 品红
    ("right_hip", (6, 12, 14), (0, 255, 255)), # 右髋：BGR 黄色
    ("left_knee", (11, 13, 15), (128, 0, 128)), # 左膝（髋-膝-踝）：BGR 深品红
    ("right_knee", (12, 14, 16), (0, 128, 128)), # 右膝（对 PCL 康复最关键）：BGR 深黄
]

# ======================== 姿态骨架连接（COCO 17） ========================
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),              # 头部
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),   # 上肢
    (5, 11), (6, 12), (11, 12),                # 躯干
    (11, 13), (13, 15), (12, 14), (14, 16),     # 下肢
]

# ======================== 颜色 ========================
# 默认类别颜色由 ultralytics 内部处理；此处仅定义统计面板配色
STATS_BG_COLOR  = (0, 0, 0, 120)   # 统计面板背景：半透明黑
ANGLE_TEXT_COLOR = (0, 255, 255)  # 角度文字颜色：黄色

# ======================== 窗口捕获 ========================
# 需要特殊捕获处理的进程（PrintWindow 代替 BitBlt）
SPECIAL_CAPTURE_PROCESSES = ['msedge.exe', 'chrome.exe', 'firefox.exe', 'bilibili.exe']

# ======================== 版本 ========================
APP_VERSION = "2.2.0"   # 升级版本号（含科研功能）
