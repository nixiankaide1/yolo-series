import sys
import cv2
import numpy as np
from ultralytics import YOLO
import os
from datetime import datetime
import torch
import time
from collections import deque, defaultdict
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QGridLayout, QHBoxLayout, 
                             QPushButton, QLabel, QFileDialog, QComboBox, QMessageBox, 
                             QCheckBox, QRubberBand, QDesktopWidget, QMenu, QAction, 
                             QSlider, QDialog, QProgressDialog, QSizeGrip, QSpinBox, QSizePolicy)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QMutex, QRect, QPoint, QSize, QMutexLocker
from PyQt5.QtGui import QImage, QPixmap, QScreen, QPainter, QPen, QColor, QFont
from PIL import Image
import importlib
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from requests.exceptions import RequestException
import colorsys
import threading
import logging
import subprocess
from moviepy.editor import VideoFileClip, AudioFileClip, CompositeVideoClip
import pandas as pd
import torch.nn.functional as F

# 将当前目录添加到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# 现在可以导入src模块了
from src.tracker import ObjectTracker
from src.window_capture_manager import WindowCaptureThread

# 科研增强模块
from src.config import (DEFAULT_CONFIDENCE, DISPLAY_FPS_MS, MAX_DETECTION_BOXES,
                      KEYPOINT_CONF_THRESHOLD, COUNT_LINE_MATCH_DIST, APP_VERSION,
                      JOINT_ANGLES, SKELETON)
from src.biomechanics import (JointAngles, BiomechanicsHistory,
                              calculate_all_joint_angles, draw_all_angles_on_frame,
                              calculate_com)
from src.data_exporter import export_all

# 设置日志记录
logging.basicConfig(filename='app.log', level=logging.DEBUG, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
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
        # 只保留最新一帧，避免处理旧帧导致延迟
        self.latest_frame = None
        self._frame_count = 0  # 用于定期清理缓存

    def run(self):
        logger.info("Inference thread started (optimized: latest-frame mode)")
        self.running = True
        while self.running:
            with QMutexLocker(self.mutex):
                frame = self.latest_frame
                self.latest_frame = None  # 取走后清空，避免重复处理
            if frame is None:
                # 队列为空时短暂休眠，不空转浪费 CPU
                self.msleep(2)
                continue
            try:
                results = self.model(frame, device=self.device, conf=self.confidence_threshold,
                                     iou=self.iou_threshold, max_det=self.max_det)
                # 提取数据到 CPU 后立即释放 GPU 引用（防止显存泄漏）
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
                del results  # 显式释放 results 对象
                # 定期清理缓存（每100帧一次，而非每帧）
                self._frame_count += 1
                if self.device == 'cuda' and self._frame_count % 100 == 0:
                    torch.cuda.empty_cache()
            except Exception as e:
                logger.error(f"Error during inference: {str(e)}")
        logger.info("Inference thread stopped")

    def update_frame(self, frame):
        """始终只保留最新帧，旧帧自动丢弃"""
        with QMutexLocker(self.mutex):
            self.latest_frame = frame

    def stop(self):
        self.running = False

    def update_parameters(self, conf, iou, max_det):
        self.confidence_threshold = conf
        self.iou_threshold = iou
        self.max_det = max_det
        if hasattr(self.model, 'conf'):
            self.model.conf = conf
        if hasattr(self.model, 'iou'):
            self.model.iou = iou
        if hasattr(self.model, 'max_det'):
            self.model.max_det = max_det
        logger.info(f"Updated inference thread parameters: conf={conf}, iou={iou}, max_det={max_det}")

class ScreenCaptureWidget(QWidget):
    capture_finished = pyqtSignal(QRect)

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.rubberband = QRubberBand(QRubberBand.Rectangle, self)
        self.origin = QPoint()
        self.current = QPoint()
        self.screen = QApplication.primaryScreen().grabWindow(QDesktopWidget().winId())
        self.initial_rect = None

    def set_initial_rect(self, rect):
        self.initial_rect = rect
        self.origin = rect.topLeft()
        self.current = rect.bottomRight()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawPixmap(self.rect(), self.screen)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 100))
        if self.initial_rect:
            painter.setPen(QPen(Qt.red, 2, Qt.SolidLine))
            painter.drawRect(self.initial_rect)
        elif not self.origin.isNull() and not self.current.isNull():
            painter.setPen(QPen(Qt.red, 2, Qt.SolidLine))
            painter.drawRect(QRect(self.origin, self.current))

    def mousePressEvent(self, event):
        self.origin = event.pos()
        self.current = self.origin
        self.rubberband.setGeometry(QRect(self.origin, self.current))
        self.rubberband.show()
        self.initial_rect = None
        self.update()

    def mouseMoveEvent(self, event):
        self.current = event.pos()
        self.rubberband.setGeometry(QRect(self.origin, self.current).normalized())
        self.update()

    def mouseReleaseEvent(self, event):
        self.rubberband.hide()
        current = event.pos()
        capture_rect = QRect(self.origin, current).normalized()
        if capture_rect.width() > 0 and capture_rect.height() > 0:
            self.capture_finished.emit(capture_rect)
        self.close()

# 添加一个新的类来创建可调整大小的透明窗口
class ResizableTransparentWindow(QWidget):
    capture_updated = pyqtSignal(QRect)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setGeometry(QApplication.primaryScreen().geometry())
        
        self.rubberband = QRubberBand(QRubberBand.Rectangle, self)
        self.origin = QPoint()
        self.current = QPoint()
        self.dragging = False
        self.resizing = False
        self.initial_selection = True

    def paintEvent(self, event):
        painter = QPainter(self)
        if self.initial_selection:
            painter.fillRect(self.rect(), QColor(0, 0, 0, 100))
        else:
            painter.setPen(QPen(QColor(255, 0, 0), 2, Qt.SolidLine))
            painter.drawRect(self.rect())

    def mousePressEvent(self, event):
        if self.initial_selection:
            self.origin = event.pos()
            self.current = self.origin
            self.rubberband.setGeometry(QRect(self.origin, self.current))
            self.rubberband.show()
        else:
            self.dragging = True
            self.drag_start_position = event.pos()

    def mouseMoveEvent(self, event):
        if self.initial_selection:
            self.current = event.pos()
            self.rubberband.setGeometry(QRect(self.origin, self.current).normalized())
        elif self.dragging:
            delta = event.pos() - self.drag_start_position
            self.move(self.pos() + delta)
            self.capture_updated.emit(self.geometry())

    def mouseReleaseEvent(self, event):
        if self.initial_selection:
            self.rubberband.hide()
            selected_rect = QRect(self.origin, self.current).normalized()
            if selected_rect.width() > 10 and selected_rect.height() > 10:
                self.setGeometry(selected_rect)
                self.initial_selection = False
                self.show()
                self.capture_updated.emit(self.geometry())
            else:
                self.close()  
        else:
            self.dragging = False
            self.capture_updated.emit(self.geometry())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self.initial_selection:
            self.capture_updated.emit(self.geometry())

# ==================== 常量定义 ====================
DEFAULT_CONFIDENCE = 0.25        # 默认置信度阈值
DISPLAY_FPS_MS = 33             # 显示刷新间隔(ms), 约30 FPS
MAX_DETECTION_BOXES = 300       # 模型最大检测数
KEYPOINT_CONF_THRESHOLD = 0.5   # 关键点置信度阈值
COUNT_LINE_MATCH_DIST = 50      # 计数线匹配距离阈值(像素)
# ================================================


class ObjectDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        # 添加版本号属性
        self.version = APP_VERSION  # 使用 config 中的版本号
        
        self.setWindowTitle(f"YOLOV11对象实时检测应用 v{self.version}")
        
        # 设置默认窗口大小和最小窗口大小
        self.default_size = QSize(1000, 700)
        self.setGeometry(100, 100, self.default_size.width(), self.default_size.height())
        self.setMinimumSize(800, 600)  # 设置最小窗口大小
        
        # 允许调整窗口大小
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        # 保存窗口状态
        self.previous_state = self.windowState()
        self.previous_geometry = self.geometry()
        
        # 创建中央部件并设置大小策略
        self.central_widget = QWidget()
        self.central_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)
        
        # 设置图像标签的大小策略和最小大小
        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.setMinimumSize(640, 480)  # 设置最小大小
        self.layout.addWidget(self.image_label, 7)  # 设置拉伸因子为7
        
        # 初始化控件
        self.model_combo = QComboBox()
        self.populate_model_combo()
        self.gpu_checkbox = QCheckBox("使用GPU")
        self.gpu_checkbox.setChecked(torch.cuda.is_available())
        self.start_button = QPushButton("开始")
        self.start_button.clicked.connect(self.start_inference)
        self.start_button.setEnabled(False)
        self.stop_button = QPushButton("停")
        self.stop_button.clicked.connect(self.stop)
        self.save_result_button = QPushButton("保存结果")
        self.save_result_button.clicked.connect(self.save_result)
        self.save_result_button.setEnabled(False)
        self.tracking_checkbox = QCheckBox("启用目标追踪")
        self.tracking_checkbox.setChecked(False)  # 默认不启用
        self.tracking_checkbox.setEnabled(False)  # 默认禁用
        self.toggle_stats_button = QPushButton("隐藏统计数据")
        self.toggle_stats_button.clicked.connect(self.toggle_statistics_display)
        self.export_stats_button = QPushButton("导出统计数据")
        self.export_stats_button.clicked.connect(self.export_statistics)
        self.export_stats_button.setEnabled(False)
        self.export_full_data_btn = QPushButton("导出详细数据")
        self.export_full_data_btn.clicked.connect(self.export_full_data)
        self.export_full_data_btn.setEnabled(False)
        self.record_btn = QPushButton("开始录制")
        self.record_btn.clicked.connect(self.toggle_recording)
        self.record_btn.setEnabled(False)

        # 使用QGridLayout替代QHBoxLayout
        self.button_layout = QGridLayout()
        self.button_layout.setSpacing(5)  # 减小按钮之间的间距
        self.button_widget = QWidget()
        self.button_widget.setLayout(self.button_layout)
        self.button_widget.setFixedHeight(200)  # 按钮区域高度 150→200
        self.layout.addWidget(self.button_widget, 1)  # 设置拉伸因子为1

        # 在初始化控件部分添加新的复选框
        self.show_boxes_checkbox = QCheckBox("显示边界框")
        self.show_boxes_checkbox.setChecked(True)  # 默认显示边界框
        self.bio_enabled_cb = QCheckBox("运动学分析")   # 新增：启用/禁用运动学计算
        self.bio_enabled_cb.setChecked(False)             # 默认关闭（节省推理开销）
        self.bio_enabled_cb.setToolTip("仅对 pose 模型生效\n开启后实时计算关节角度/角速度等指标\n关闭可显著提升帧率")
        
        # 创建按钮并添加到网格布局中
        buttons = [
            (self.model_combo, 0, 0),
            (QPushButton("选择本地模型", clicked=self.load_local_model), 0, 1),
            (self.gpu_checkbox, 0, 2),
            (QPushButton("启动摄像头", clicked=self.start_camera), 0, 3),
            (QPushButton("加载图片/视频", clicked=self.load_video), 1, 0),
            (self.start_button, 1, 1),
            (self.stop_button, 1, 2),
            (QPushButton("捕捉/调整屏幕", clicked=self.adjust_screen_capture), 1, 3),
            (self.save_result_button, 2, 0),
            (self.tracking_checkbox, 2, 1),
            (self.show_boxes_checkbox, 2, 2),  # 移动到这里，紧跟在tracking_checkbox后面
            (self.bio_enabled_cb, 2, 3),
            (QPushButton("设置计数线", clicked=self.set_counting_line), 2, 4),
            (QPushButton("清除计数线", clicked=self.clear_counting_line), 2, 4),  # 新增的按钮
            (QPushButton("重置统计数据", clicked=self.reset_statistics), 3, 0),
            (self.toggle_stats_button, 3, 1),
            (self.export_stats_button, 3, 2),
            (self.export_full_data_btn, 3, 3),
            (self.record_btn, 3, 4),
            (QPushButton("捕获进程窗口", clicked=self.start_window_capture), 0, 4),
        ]

        for widget, row, col in buttons:
            if isinstance(widget, str):
                widget = QPushButton(widget)
            widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)  # 改变大小策略
            widget.setFixedHeight(30)  # 设置按钮的固定高度
            self.button_layout.addWidget(widget, row, col)

        # 设置行和列的拉伸因子
        for i in range(self.button_layout.rowCount()):
            self.button_layout.setRowStretch(i, 1)
        for i in range(self.button_layout.columnCount()):
            self.button_layout.setColumnStretch(i, 1)

        self.model = None
        self.device = None
        self.base_dir = 'detection_results'
        os.makedirs(self.base_dir, exist_ok=True)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.cap = None
        self.inference_thread = None
        self.frame_buffer = deque(maxlen=1)
        self.fps = 30  # 帧率
        self.frame_time = 1000 / self.fps  # 每帧的时间（毫秒）
        self.last_frame_time = 0
        self.last_annotated_frame = None

        # ── 视频录制状态 ──
        self.is_recording = False
        self.video_proc = None          # FFmpeg 子进程
        self.recorded_frames = 0
        self.record_output_path = ""

        # ── 帧级数据收集（用于详细导出）──
        self.collected_frames = []       # 检测结果列表
        self.collected_kpts = []         # 关键点数据列表
        self.bio_history = None

        self.screen_capture_widget = None
        self.captured_pixmap = None
        self.screen_capture_timer = QTimer(self)
        self.screen_capture_timer.timeout.connect(self.update_screen_capture)
        self.capture_rect = None

        self.last_frame = None
        self.frame_ready = False
        self.display_timer = QTimer(self)
        self.display_timer.timeout.connect(self.update_display)
        self.display_timer.start(DISPLAY_FPS_MS)  # 约30 FPS

       
        print(f"Screen DPI: {QApplication.primaryScreen().devicePixelRatio()}")
        print(f"Screen geometry: {QDesktopWidget().screenGeometry(QDesktopWidget().primaryScreen())}")

        self.class_names = None  # 用于存储类别名称

        self.menu_bar = self.menuBar()
        self.create_model_control_menu()
        self.create_about_menu()  # 添加这行来创建关于菜单
        
        self.confidence_threshold = DEFAULT_CONFIDENCE
        self.nms_iou_threshold = 0.45  # NMS的IOU阈值（用于模型推理）
        self.tracker_iou_threshold = 0.3  # 追踪器的IOU阈值（用于目标匹配）
        self.iou_threshold = self.nms_iou_threshold  # 保持向后兼容，默认使用NMS阈值
        self.max_det = MAX_DETECTION_BOXES
        self.resolution = 640  # 添加分辨率设置
        self.use_tta = False   # 添加TTA设置
        
        self.result_buffer = deque(maxlen=5)  # 增加缓冲区大小

        self.max_boxes = 30  # 最显示的边界框数量
        self.overlap_threshold = 0.5  # 叠阈值

        try:
            ultralytics = importlib.import_module('ultralytics')
            YOLO = ultralytics.YOLO
            print(f"ultralytics 版本: {ultralytics.__version__}")
        except ImportError as e:
            print(f"无法导入 ultralytics: {str(e)}")
            QMessageBox.critical(self, "错误", f"无导 ultralytics 包: {str(e)}\n请确保已正确安装 ultralytics。")
            self.model_combo.setEnabled(False)
            self.load_model_button.setEnabled(False)

        # 在 ObjectDetectionApp 类中添加一个新的属性来跟踪当前模型类型
        self.current_model_type = None
        self.class_colors = {}  # 用于存储每个类别的固定颜色

        self.inference_active = False  # 添加这行
        
        # 将这行：
        # self.display_timer.start(33)  # 约30 FPS
        # 改为：
        self.display_timer = QTimer(self)
        self.display_timer.timeout.connect(self.update_display)

        self.capture_window = None
        self.capture_timer = QTimer(self)
        self.capture_timer.timeout.connect(self.update_screen_capture)

        self.is_capturing = False
        self.is_inferencing = False

        self.preview_image = None
        self.is_image = False

        self.current_video_path = None

        # 设置 FFmpeg 路径
        ffmpeg_path = os.path.join(os.getcwd(), 'FFmpeg', 'ffmpeg.exe')
        if os.path.exists(ffmpeg_path):
            os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg_path
        else:
            logger.warning(f"FFmpeg not found at {ffmpeg_path}. Using system FFmpeg if available.")

        self.counting_line = None
        self.object_tracks = defaultdict(list)
        self.count_up = 0
        self.count_down = 0
        self.track_id = 0
        
        self.temp_pixmap = None  # 存储临时图像

        self.rubber_band = None
        self.origin = QPoint()

        self.class_counts = {}  # 存储每个类别的计数
        self.class_line_counts = {}  # 存储每个类别经过计数线的总次数
        self.max_class_counts = {}  # 存储每个类别的最大计数
        self.detection_results = []  # 用于存储检测结果

        # 设置模型文件夹路径
        self.models_dir = os.path.join(os.getcwd(), 'models')
        os.makedirs(self.models_dir, exist_ok=True)

        self.is_setting_line = False
        self.image_label.setMouseTracking(True)
        self.image_label.mousePressEvent = self.mousePressEvent
        self.image_label.mouseMoveEvent = self.mouseMoveEvent
        self.image_label.mouseReleaseEvent = self.mouseReleaseEvent

        # 初始化目标追踪参数
        self.max_trajectory_length = 30
        self.max_age = 10
        self.min_hits = 3
        self.tracker_iou_threshold = 0.3

        # 初始化 ObjectTracker（使用追踪器专用IOU阈值）
        self.object_tracker = ObjectTracker(max_age=self.max_age, min_hits=self.min_hits, iou_threshold=self.tracker_iou_threshold)

        # 创建设置菜单
        self.create_settings_menu()

        # 添加这行来初始化 show_statistics 属性
        self.show_statistics = True

        self.window_capture_thread = None

        self.image_scale = 1.0
        # (以下重复属性初始化已移除 — rubber_band/is_setting_line/counting_line/show_statistics/class_counts 等已在上方初始化)

    def changeEvent(self, event):
        """处理窗口状态改变事件"""
        if event.type() == event.WindowStateChange:
            if self.windowState() & Qt.WindowMaximized:
                # 窗口最大化时保存之前的状态
                if not (self.previous_state & Qt.WindowMaximized):
                    self.previous_geometry = self.normalGeometry()
            elif self.previous_state & Qt.WindowMaximized:
                # 从最大化恢复时还原到之前的大小
                self.setGeometry(self.previous_geometry)
            
            self.previous_state = self.windowState()
        super().changeEvent(event)

    def resizeEvent(self, event):
        """处理窗口大小改变事件"""
        super().resizeEvent(event)
        # 保持图像显示区域的纵横比
        if self.image_label.pixmap():
            self.display_frame(self.last_annotated_frame if self.last_annotated_frame is not None 
                             else self.frame_buffer[-1] if self.frame_buffer else None)

    def create_model_control_menu(self):
        model_menu = self.menu_bar.addMenu("模型参数设置")
        
        adjust_params_action = QAction("检测参数调整", self)
        adjust_params_action.triggered.connect(self.show_param_dialog)
        model_menu.addAction(adjust_params_action)

        adjust_display_action = QAction("调整显示", self)
        adjust_display_action.triggered.connect(self.show_display_dialog)
        model_menu.addAction(adjust_display_action)

    def create_about_menu(self):
        about_menu = self.menu_bar.addMenu("关于")
        
        version_action = QAction("版本信息", self)
        version_action.triggered.connect(self.show_version_info)
        about_menu.addAction(version_action)

    def create_settings_menu(self):
        settings_menu = self.menu_bar.addMenu("目标追踪设置")
        
        tracking_settings_action = QAction("目标追踪设置", self)
        tracking_settings_action.triggered.connect(self.show_tracking_settings)
        settings_menu.addAction(tracking_settings_action)

    def show_version_info(self):
        version_info = f"""
        <html>
        <body style="font-family: Arial, sans-serif; color: #333;">
            <h2 style="color: #4a4a4a;">YOLOV11对象实时检测应用</h2>
            <p><b>版本:</b> {self.version}</p>
            <br>
            <p>本应用基于YOLOV11模型，用于实时对象检测、分割和分类。<br>
            支持屏幕捕捉画面输入，摄像头输入、图片处理和视频分析。<br>
            支持统计监测数据以及导出。</p>
            <br>
            <h3 style="color: #4a4a4a;">更新日志</h3>
            <p><b>2024/10/5 v2.0.0</b></p>
            <ul>
                <li>首次发布</li>
                <li>支持YOLOv11模型加载和实时检测</li>
                <li>支持摄像头和屏幕捕捉</li>
            </ul>
            <p><b>2024/10/28 v2.1.0 Beta</b></p>
            <ul>
                <li>优化UI界面</li>
                <li>添加目标追踪轨迹功能</li>
                <li>修复已知bug</li>
                <li>添加进程窗口捕捉功能</li>
            </ul>
            <br>
            <p><b>官方GitHub:</b> <a href='https://github.com/ultralytics/ultralytics'>https://github.com/ultralytics/ultralytics</a></p>
            <br>
            <br>
            <p style="font-size: 0.9em; color: #888;">© 2024/10/5 All Rights Reserved</p>
        </body>
        </html>
        """
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("关于")
        msg_box.setText(version_info)
        msg_box.setTextFormat(Qt.RichText)
        msg_box.setTextInteractionFlags(Qt.TextBrowserInteraction)
        
        # 设置弹窗大小
        msg_box.setStyleSheet("QLabel{min-width: 500px;}")
        
        
        msg_box.exec_()

    def show_param_dialog(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("调整模型参数")
        layout = QVBoxLayout()

        # 置信度阈值
        conf_layout = QHBoxLayout()
        conf_label = QLabel("置信度阈值:")
        conf_slider = QSlider(Qt.Horizontal)
        conf_slider.setRange(0, 100)
        conf_slider.setValue(int(self.confidence_threshold * 100))
        conf_value = QLabel(f"{self.confidence_threshold:.2f}")
        conf_layout.addWidget(conf_label)
        conf_layout.addWidget(conf_slider)
        conf_layout.addWidget(conf_value)
        layout.addLayout(conf_layout)

        # IOU阈值 (NMS)
        iou_layout = QHBoxLayout()
        iou_label = QLabel("IOU阈值(NMS):")
        iou_slider = QSlider(Qt.Horizontal)
        iou_slider.setRange(0, 100)
        iou_slider.setValue(int(self.nms_iou_threshold * 100))
        iou_value = QLabel(f"{self.nms_iou_threshold:.2f}")
        iou_layout.addWidget(iou_label)
        iou_layout.addWidget(iou_slider)
        iou_layout.addWidget(iou_value)
        layout.addLayout(iou_layout)

        # 最大检测数
        max_det_layout = QHBoxLayout()
        max_det_label = QLabel("最大检测数:")
        max_det_slider = QSlider(Qt.Horizontal)
        max_det_slider.setRange(1, 1000)
        max_det_slider.setValue(self.max_det)
        max_det_value = QLabel(f"{self.max_det}")
        max_det_layout.addWidget(max_det_label)
        max_det_layout.addWidget(max_det_slider)
        max_det_layout.addWidget(max_det_value)
        layout.addLayout(max_det_layout)

        # 分辨率设置
        resolution_layout = QHBoxLayout()
        resolution_label = QLabel("分辨率:")
        resolution_slider = QSlider(Qt.Horizontal)
        resolution_slider.setRange(320, 1280)
        resolution_slider.setValue(self.resolution)
        resolution_value = QLabel(f"{self.resolution}")
        resolution_layout.addWidget(resolution_label)
        resolution_layout.addWidget(resolution_slider)
        resolution_layout.addWidget(resolution_value)
        layout.addLayout(resolution_layout)

       
        tta_layout = QHBoxLayout()
        tta_label = QLabel("使用TTA:")
        tta_checkbox = QCheckBox()
        tta_checkbox.setChecked(self.use_tta)
        tta_layout.addWidget(tta_label)
        tta_layout.addWidget(tta_checkbox)
        layout.addLayout(tta_layout)

        def update_conf(value):
            self.confidence_threshold = value / 100
            conf_value.setText(f"{self.confidence_threshold:.2f}")
            self.update_inference_parameters()

        def update_iou(value):
            self.nms_iou_threshold = value / 100
            self.iou_threshold = self.nms_iou_threshold  # 同步兼容属性
            iou_value.setText(f"{self.nms_iou_threshold:.2f}")
            self.update_inference_parameters()

        def update_max_det(value):
            self.max_det = value
            max_det_value.setText(f"{self.max_det}")
            self.update_inference_parameters()

        def update_resolution(value):
            self.resolution = value
            resolution_value.setText(f"{self.resolution}")
            self.update_inference_parameters()

        def update_tta(state):
            self.use_tta = state == Qt.Checked
            self.update_inference_parameters()

        conf_slider.valueChanged.connect(update_conf)
        iou_slider.valueChanged.connect(update_iou)
        max_det_slider.valueChanged.connect(update_max_det)
        resolution_slider.valueChanged.connect(update_resolution)
        tta_checkbox.stateChanged.connect(update_tta)

        apply_button = QPushButton("应用")
        apply_button.clicked.connect(self.apply_parameters)
        layout.addWidget(apply_button)

        dialog.setLayout(layout)
        dialog.exec_()

    def apply_parameters(self):
        self.update_inference_parameters()
        self.restart_inference()

    def show_display_dialog(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("调整显示参数")
        layout = QVBoxLayout()

        # 最大边框数量
        max_boxes_layout = QHBoxLayout()
        max_boxes_label = QLabel("最大边界框数量:")
        max_boxes_slider = QSlider(Qt.Horizontal)
        max_boxes_slider.setRange(1, 100)
        max_boxes_slider.setValue(self.max_boxes)
        max_boxes_value = QLabel(f"{self.max_boxes}")
        max_boxes_layout.addWidget(max_boxes_label)
        max_boxes_layout.addWidget(max_boxes_slider)
        max_boxes_layout.addWidget(max_boxes_value)
        layout.addLayout(max_boxes_layout)

        # 重叠阈值
        overlap_layout = QHBoxLayout()
        overlap_label = QLabel("重叠阈值:")
        overlap_slider = QSlider(Qt.Horizontal)
        overlap_slider.setRange(0, 100)
        overlap_slider.setValue(int(self.overlap_threshold * 100))
        overlap_value = QLabel(f"{self.overlap_threshold:.2f}")
        overlap_layout.addWidget(overlap_label)
        overlap_layout.addWidget(overlap_slider)
        overlap_layout.addWidget(overlap_value)
        layout.addLayout(overlap_layout)

        def update_max_boxes(value):
            self.max_boxes = value
            max_boxes_value.setText(f"{self.max_boxes}")

        def update_overlap(value):
            self.overlap_threshold = value / 100
            overlap_value.setText(f"{self.overlap_threshold:.2f}")

        max_boxes_slider.valueChanged.connect(update_max_boxes)
        overlap_slider.valueChanged.connect(update_overlap)

        dialog.setLayout(layout)
        dialog.exec_()

    def show_tracking_settings(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("目标追踪设置")
        layout = QVBoxLayout()

        # 轨迹线条长度
        trajectory_length_layout = QHBoxLayout()
        trajectory_length_label = QLabel("最大轨迹长度:")
        trajectory_length_spinbox = QSpinBox()
        trajectory_length_spinbox.setRange(1, 100)
        trajectory_length_spinbox.setValue(self.max_trajectory_length)
        trajectory_length_layout.addWidget(trajectory_length_label)
        trajectory_length_layout.addWidget(trajectory_length_spinbox)
        layout.addLayout(trajectory_length_layout)

        # 目标存续时间
        max_age_layout = QHBoxLayout()
        max_age_label = QLabel("最大存续时间(帧):")
        max_age_spinbox = QSpinBox()
        max_age_spinbox.setRange(1, 100)
        max_age_spinbox.setValue(self.max_age)
        max_age_layout.addWidget(max_age_label)
        max_age_layout.addWidget(max_age_spinbox)
        layout.addLayout(max_age_layout)

        # 最小命中次数
        min_hits_layout = QHBoxLayout()
        min_hits_label = QLabel("最小命中次数:")
        min_hits_spinbox = QSpinBox()
        min_hits_spinbox.setRange(1, 10)
        min_hits_spinbox.setValue(self.min_hits)
        min_hits_layout.addWidget(min_hits_label)
        min_hits_layout.addWidget(min_hits_spinbox)
        layout.addLayout(min_hits_layout)

        # IOU阈值 (追踪器)
        iou_threshold_layout = QHBoxLayout()
        iou_threshold_label = QLabel("IOU阈值(追踪):")
        iou_threshold_slider = QSlider(Qt.Horizontal)
        iou_threshold_slider.setRange(0, 100)
        iou_threshold_slider.setValue(int(self.tracker_iou_threshold * 100))
        iou_threshold_value = QLabel(f"{self.tracker_iou_threshold:.2f}")
        iou_threshold_layout.addWidget(iou_threshold_label)
        iou_threshold_layout.addWidget(iou_threshold_slider)
        iou_threshold_layout.addWidget(iou_threshold_value)
        layout.addLayout(iou_threshold_layout)

        def update_iou_threshold(value):
            self.tracker_iou_threshold = value / 100
            iou_threshold_value.setText(f"{self.tracker_iou_threshold:.2f}")

        iou_threshold_slider.valueChanged.connect(update_iou_threshold)

        # 确定按钮
        apply_button = QPushButton("应用")
        apply_button.clicked.connect(lambda: self.apply_tracking_settings(
            trajectory_length_spinbox.value(),
            max_age_spinbox.value(),
            min_hits_spinbox.value(),
            self.iou_threshold
        ))
        layout.addWidget(apply_button)

        dialog.setLayout(layout)
        dialog.exec_()

    def apply_tracking_settings(self, max_trajectory_length, max_age, min_hits, iou_threshold):
        self.max_trajectory_length = max_trajectory_length
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracker_iou_threshold = iou_threshold
        
        # 更新 ObjectTracker（使用追踪器专用IOU阈值）
        self.object_tracker = ObjectTracker(max_age=self.max_age, min_hits=self.min_hits, iou_threshold=self.tracker_iou_threshold)
        
        # 如果正在进行推理,重新启动推理过程
        if self.is_inferencing:
            self.stop_inference()
            self.start_inference()
        
        QMessageBox.information(self, "设置已更新", "目标追踪设置已更新")

    def check_gpu(self):
        if self.gpu_checkbox.isChecked() and torch.cuda.is_available():
            self.device = torch.device("cuda")
            QMessageBox.information(self, "GPU状态", "GPU已启用并正在使用。")
        else:
            self.device = torch.device("cpu")
            QMessageBox.warning(self, "GPU状态", "GPU未启用或不可用，使用CPU进行推。")
        return self.device

    def populate_model_combo(self):
        model_categories = {
            "目标检测": ["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"],
            "实例分割": ["yolo11n-seg", "yolo11s-seg", "yolo11m-seg", "yolo11l-seg", "yolo11x-seg"],
            "姿态估计": ["yolo11n-pose", "yolo11s-pose", "yolo11m-pose", "yolo11l-pose", "yolo11x-pose"],
            "分类": ["yolo11n-cls", "yolo11s-cls", "yolo11m-cls", "yolo11l-cls", "yolo11x-cls"]
        }

        for category, models in model_categories.items():
            self.model_combo.addItem(category)
            for model in models:
                self.model_combo.addItem(f"  {model}", model)

        self.model_combo.currentIndexChanged.connect(self.on_model_selected)

    def on_model_selected(self, index):
        model_name = self.model_combo.itemData(index)
        if model_name:
            self.download_and_load_model(model_name)

    def download_and_load_model(self, model_name):
        base_url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
        model_url = f"{base_url}{model_name}.pt"
        model_path = os.path.join(self.models_dir, f"{model_name}.pt")

        if not os.path.exists(model_path):
            reply = QMessageBox.question(self, "下载模型", f"模型 {model_name} 不存在，是否下载？",
                                         QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if reply == QMessageBox.Yes:
                success = self.download_model(model_url, model_path)
                if not success:
                    QMessageBox.critical(self, "错误", f"模型 {model_name} 下载失败。请检查网络连接或稍后重试。")
                    return
            else:
                return

        # 添加文件完整性检查
        if os.path.exists(model_path):
            file_size = os.path.getsize(model_path)
            if file_size < 1024 * 1024:  # 假设模型文件至少应该有1MB
                QMessageBox.critical(self, "错误", f"模型文件 {model_name} 大小异常（{file_size}字节），可能下载不完整。请尝试重新下载。")
                return

        self.load_model(model_path)

    def download_model(self, url, path):
        try:
            # 设置重试策略
            session = requests.Session()
            retries = Retry(total=5, backoff_factor=0.1, status_forcelist=[500, 502, 503, 504])
            session.mount('https://', HTTPAdapter(max_retries=retries))

            # 发送 HEAD 请求以获取文件大小
            response = session.head(url, allow_redirects=True, timeout=10)
            total_size = int(response.headers.get('content-length', 0))

            # 发 GET 请求并下载文件
            response = session.get(url, stream=True, timeout=30)
            response.raise_for_status()

            self.progress_dialog = QProgressDialog("下载模型...", "取消", 0, 100, self)
            self.progress_dialog.setWindowModality(Qt.WindowModal)
            self.progress_dialog.setAutoClose(True)
            self.progress_dialog.setAutoReset(True)
            self.progress_dialog.show()

            downloaded_size = 0
            start_time = time.time()
            with open(path, 'wb') as file:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        file.write(chunk)
                        downloaded_size += len(chunk)
                        progress = int(downloaded_size * 100 / total_size) if total_size > 0 else 0
                        self.progress_dialog.setValue(progress)
                        QApplication.processEvents()

                    if self.progress_dialog.wasCanceled():
                        file.close()
                        os.remove(path)
                        return False

                    # 检查是否超时（5分钟）
                    if time.time() - start_time > 300:
                        raise TimeoutError("下载超时")

            self.progress_dialog.close()

            # 验证下载的文件大小
            if total_size > 0:
                actual_size = os.path.getsize(path)
                if actual_size != total_size:
                    raise Exception(f"下载文件大不正确。预：{total_size}字节，实际：{actual_size}字节")

            print(f"Model downloaded successfully to {path}")
            return True
        except (RequestException, TimeoutError) as e:
            error_msg = f"Error downloading model: {str(e)}\n"
            error_msg += f"URL: {url}\n"
            error_msg += f"File path: {path}\n"
            print(error_msg)
            QMessageBox.critical(self, "下载错误", error_msg)
            if os.path.exists(path):
                os.remove(path)  # 删除不完整的文件
            return False

    def load_local_model(self):
        model_path, _ = QFileDialog.getOpenFileName(self, "选择YOLO模型文件", self.models_dir, "Model Files (*.pt)")
        if model_path:
            self.load_model(model_path)

    def load_model(self, model_path):
        try:
            print(f"尝试加载模型: {model_path}")
            logger.info(f"尝试加载模型: {model_path}")
            self.device = self.check_gpu()
            print(f"使用设备: {self.device}")
            
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"模型文件不存在: {model_path}")
            
            file_size = os.path.getsize(model_path)
            print(f"模型文件大小: {file_size} 字节")
            
            if file_size == 0:
                raise ValueError("模型文件大小为0，可能下载不完整")
            
            print("开始加载模型...")
            self.model = YOLO(model_path)
            print(f"模型加载成功: {self.model}")
            
            self.model = self.model.to(self.device)
            print(f"模型已移动到设备: {self.device}")
            
            self.class_names = self.model.names
            print(f"类别名称: {self.class_names}")
            
            # 确定模型类型
            if 'seg' in model_path:
                self.current_model_type = 'segmentation'
                self.tracking_checkbox.setEnabled(True)  # 启用追踪选项
                if hasattr(self, 'bio_enabled_cb'):
                    self.bio_enabled_cb.setEnabled(False)
                    self.bio_enabled_cb.setChecked(False)
            elif 'pose' in model_path:
                self.current_model_type = 'pose'
                self.tracking_checkbox.setEnabled(False)  # 禁用追踪选项
                self.tracking_checkbox.setChecked(False)  # 取消选中
                if hasattr(self, 'bio_enabled_cb'):
                    self.bio_enabled_cb.setEnabled(True)   # 启用运动学分析选项
            elif 'cls' in model_path:
                self.current_model_type = 'classification'
                self.tracking_checkbox.setEnabled(False)  # 禁用追踪选项
                self.tracking_checkbox.setChecked(False)  # 取消选中
            else:
                self.current_model_type = 'detection'
                self.tracking_checkbox.setEnabled(True)  # 启用追踪选项
                if hasattr(self, 'bio_enabled_cb'):
                    self.bio_enabled_cb.setEnabled(False)
                    self.bio_enabled_cb.setChecked(False)
            
            print(f"当前模型类型: {self.current_model_type}")
            
            QMessageBox.information(self, "成功", f"YOLO11模型加载成功！类型: {self.current_model_type}, 使用设备: {self.device}")
            self.start_button.setEnabled(True)
        except Exception as e:
            error_msg = f"加载YOLO11模型时出错：{str(e)}\n"
            error_msg += f"模型路径: {model_path}\n"
            error_msg += f"模型文件夹: {self.models_dir}\n"
            error_msg += f"Python版本: {sys.version}\n"
            error_msg += f"PyTorch版本: {torch.__version__}\n"
            error_msg += f"CUDA是否可用: {torch.cuda.is_available()}\n"
            if torch.cuda.is_available():
                error_msg += f"CUDA版本: {torch.version.cuda}\n"
            
            print(error_msg)
            logger.error(error_msg)
            QMessageBox.critical(self, "错误", error_msg)

    def start_camera(self):
        if self.model is None:
            QMessageBox.warning(self, "警告", "请先加载模型！")
            return
        try:
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows 用 DSHOW 后端更稳定
            if not self.cap.isOpened():
                raise Exception("无法打开摄像头（请检查摄像头是否被其他程序占用或权限设置）")

            # 设置摄像头分辨率（默认 1280x720，可按需调整）
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            # 获取实际 FPS（摄像头可能返回 0，此时用 30 兜底）
            cam_fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.fps = cam_fps if cam_fps > 0 else 30.0

            self.is_image = False
            self.current_video_path = None  # 标记为摄像头源（非文件）
            self.start_button.setEnabled(True)
            self.start_button.setText("开始推理")

            # 读取第一帧并显示预览
            ret, frame = self.cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.display_captured_frame(frame_rgb)
                logger.info(f"摄像头启动成功: {int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {self.fps}fps")
            else:
                raise Exception("无法读取摄像头帧")
        except Exception as e:
            logger.error(f"Camera error: {e}")
            QMessageBox.critical(self, "错误", f"启动摄像时出错：{str(e)}")

    def load_video(self):
        if self.model is None:
            QMessageBox.warning(self, "警告", "请先加载模型！")
            return
        try:
            self.reset_state()  # 重置状态
            file_name, _ = QFileDialog.getOpenFileName(
                self, 
                "选择视频或图片文件", 
                "", 
                "所有支持的文件 (*.mp4 *.avi *.jpg *.jpeg *.png);;视频文件 (*.mp4 *.avi);;图片文件 (*.jpg *.jpeg *.png)"
            )
            if file_name:
                file_extension = os.path.splitext(file_name)[1].lower()
                if file_extension in ['.jpg', '.jpeg', '.png']:
                    self.load_image(file_name)
                elif file_extension in ['.mp4', '.avi']:
                    self.load_video_file(file_name)
                else:
                    raise ValueError("不支持的文件格式")
            self.start_button.setEnabled(True)  # 确保按钮被启用
            self.start_button.setText("开始推理")  # 重置按钮文本
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载文件时出错：{str(e)}")

    def load_image(self, file_name):
        self.reset_state()  # 重置状态
        self.is_image = True
        self.preview_image = cv2.imread(file_name)
        self.preview_image = cv2.cvtColor(self.preview_image, cv2.COLOR_BGR2RGB)
        self.display_preview(self.preview_image)
        self.start_button.setEnabled(True)

    def load_video_file(self, file_name):
        self.reset_state()  # 重置状态
        self.cap = cv2.VideoCapture(file_name)
        if not self.cap.isOpened():
            raise Exception("无法打开视频文件")
        self.is_image = False
        self.current_video_path = file_name  # 添加这行
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        ret, frame = self.cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.display_preview(frame_rgb)
        else:
            raise Exception("无法读取视频帧")
        self.start_button.setEnabled(True)

    def display_preview(self, frame):
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        q_image = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        # 使用 FastTransformation 提升显示速度（实时预览场景，画质差异不可感知）
        self.image_label.setPixmap(pixmap.scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.FastTransformation))

    def start_inference(self):
        if not self.is_inferencing:
            try:
                logger.info("Starting inference")
                self.is_inferencing = True
                self.is_capturing = False

                if self.is_image:
                    results = self.model(self.preview_image, conf=self.confidence_threshold, 
                                         iou=self.iou_threshold, max_det=self.max_det)
                    self.process_inference_result(self.preview_image, results)
                    self.is_inferencing = False
                    self.start_button.setText("开始推理")
                else:
                    if hasattr(self, 'capture_thread'):
                        self.capture_thread.join()
                    self.inference_thread = InferenceThread(self.model, self.device)
                    self.inference_thread.update_parameters(self.confidence_threshold, self.iou_threshold, self.max_det)
                    self.inference_thread.inference_finished.connect(self.process_inference_result)
                    self.inference_thread.start()
                    self.start_button.setText("停止推理")
                    self.timer.start(int(1000 / self.fps))

                logger.info("Inference started successfully")
            except Exception as e:
                logger.error(f"Error starting inference: {str(e)}")
                QMessageBox.critical(self, "错误", f"启动推理时出错：{str(e)}")
                self.is_inferencing = False
        else:
            self.stop_inference()

    def stop_inference(self):
        try:
            logger.info("Stopping inference")
            self.is_inferencing = False
            self.timer.stop()
            if self.inference_thread:
                self.inference_thread.stop()
                self.inference_thread.wait()
                self.inference_thread = None
            self.start_button.setText("开始推理")
            if not self.is_image:
                self.is_capturing = True
                self.capture_thread = threading.Thread(target=self.capture_loop)
                self.capture_thread.start()
            logger.info("Inference stopped successfully")
        except Exception as e:
            logger.error(f"Error stopping inference: {str(e)}")
            QMessageBox.critical(self, "错误", f"停止推理时出错：{str(e)}")

    def capture_loop(self):
        logger.info("Capture loop started")
        while self.is_capturing and not self.is_inferencing:
            try:
                if self.cap is not None and self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if ret:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        self.frame_buffer.append(frame_rgb)
                        self.display_captured_frame(frame_rgb)
                    else:
                        logger.warning("Failed to read frame from camera")
                else:
                    logger.warning("Camera is not opened")
                    break
            except Exception as e:
                logger.error(f"Error in capture loop: {str(e)}")
            time.sleep(1 / self.fps)
        logger.info("Capture loop ended")

    def update_screen_capture(self):
        if self.capture_window and self.capture_window.isVisible() and not self.capture_window.initial_selection:
            try:
                screen = QApplication.primaryScreen()
                if self.capture_rect:
                    self.captured_pixmap = screen.grabWindow(0, self.capture_rect.x(), self.capture_rect.y(), 
                                                             self.capture_rect.width(), self.capture_rect.height())
                    frame = self.pixmap_to_cv2(self.captured_pixmap)
                    
                    if frame is not None and frame.size > 0:
                        self.frame_buffer.append(frame)
                        if self.is_inferencing and self.inference_thread:
                            self.inference_thread.update_frame(frame)
                    else:
                        logger.warning("Captured frame is empty or invalid")
                else:
                    logger.warning("Capture rectangle is not set")
            except Exception as e:
                logger.error(f"Error in update_screen_capture: {str(e)}")
        else:
            logger.warning("Capture window is not visible, not initialized, or initial selection is not complete")

    # (旧版 stop() 已移除 — 与第2273行完整版重复，保留含 capture_window=None 和 capture_rect 清理的版本)

    def reset_state(self):
        self.is_image = False
        self.is_inferencing = False
        self.is_capturing = False
        self.preview_image = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.frame_buffer.clear()
        self.result_buffer.clear()
        self.start_button.setText("开始推理")
        self.image_label.clear()
        self.last_annotated_frame = None
        self.save_result_button.setEnabled(False)
        self.counting_line = None
        self.object_tracks.clear()
        self.count_up = 0
        self.count_down = 0
        self.track_id = 0
        self.class_counts = {}
        self.class_line_counts = {}
        self.max_class_counts = {}
        self.export_stats_button.setEnabled(False)

    def adjust_screen_capture(self):
        """调整屏幕捕获区域"""
        try:
            # 停止之前的捕获
            self.stop()
            
            # 停止进程捕获线程（如果存在）
            if self.window_capture_thread:
                self.window_capture_thread.stop()
                self.window_capture_thread.wait()
                self.window_capture_thread = None
            
            # 创建或显示屏幕捕获窗口
            if not self.capture_window:
                self.capture_window = ResizableTransparentWindow()
                self.capture_window.capture_updated.connect(self.on_capture_updated)
            
            self.capture_window.initial_selection = True
            self.capture_window.setGeometry(QApplication.primaryScreen().geometry())
            self.capture_window.show()
            
            # 启动屏幕捕获定时器
            self.capture_timer.start(DISPLAY_FPS_MS)
            self.capture_rect = None
            self.start_button.setEnabled(True)
            self.start_button.setText("开始推理")
            
        except Exception as e:
            logger.error(f"调整屏幕捕获时出错: {str(e)}")
            QMessageBox.critical(self, "错误", f"调整屏幕捕获时出错: {str(e)}")

    def on_capture_updated(self, geometry):
        self.capture_rect = geometry
        self.update_screen_capture()
        self.display_captured_frame(self.frame_buffer[-1] if self.frame_buffer else None)
        self.start_button.setEnabled(True)
        self.start_button.setText("开始推理")

    def pixmap_to_cv2(self, pixmap):
        """将 QPixmap 转为 OpenCV BGR 图像（修复废弃 .asstring() API）"""
        image = pixmap.toImage()
        # 转换为 RGB888 格式（每像素3字节，无 alpha 通道）
        image = image.convertToFormat(QImage.Format_RGB888)
        
        width = image.width()
        height = image.height()
        bpl = image.bytesPerLine()
        
        # 逐行读取像素数据，避免使用废弃的 .asstring() 方法
        ptr = image.bits()
        import ctypes
        buf_size = bpl * height
        arr = np.frombuffer(
            (ctypes.c_ubyte * buf_size).from_address(int(ptr)),
            dtype=np.uint8
        ).reshape((height, bpl))
        # 去除行末填充字节（bpl 可能 > width*3）
        arr = arr[:, :width * 3]
        
        return cv2.cvtColor(arr.reshape(height, width, 3), cv2.COLOR_RGB2BGR)

    def display_captured_frame(self, frame):
        if frame is not None:
            height, width, channel = frame.shape
            bytesPerLine = 3 * width
            qImg = QImage(frame.data, width, height, bytesPerLine, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qImg)
            self.image_label.setPixmap(pixmap.scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.FastTransformation))
        else:
            print("Error: No frame to display")

    def get_real_position(self, pos):
        screen = QApplication.primaryScreen()
        dpr = screen.devicePixelRatio()
        return QPoint(int(pos.x() * dpr), int(pos.y() * dpr))

    def non_max_suppression(self, boxes, scores, threshold):
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h

            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= threshold)[0]
            order = order[inds + 1]

        return keep

    def generate_colors(self, num_classes):
        hsv_tuples = [(x / num_classes, 1., 1.) for x in range(num_classes)]
        colors = list(map(lambda x: colorsys.hsv_to_rgb(*x), hsv_tuples))
        # 输出 BGR 顺序：交换 R(索引0) 和 B(索引2)，供 cv2 绘图函数使用
        colors = list(map(lambda x: (int(x[2] * 255), int(x[1] * 255), int(x[0] * 255)), colors))
        return colors

    def get_class_color(self, class_id):
        if class_id not in self.class_colors:
            if not self.class_colors:
                colors = self.generate_colors(len(self.class_names))
                self.class_colors = {i: color for i, color in enumerate(colors)}
            else:
                self.class_colors[class_id] = tuple(np.random.randint(0, 255, 3).tolist())
        return self.class_colors[class_id]

    def display_results(self, img, results):
        annotated_frame = self.annotate_frame(img, results)
        if self.is_image:
            cv2.imshow('Object Detection Result', annotated_frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    # ═══ 已废弃：display_results（旧版cv2窗口方法） ═══
    # 被 process_inference_result + annotate_frame 替代

    def update_frame(self):
        if not self.is_image and self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.frame_buffer.append(frame_rgb)
                if self.is_inferencing and self.inference_thread:
                    self.inference_thread.update_frame(frame_rgb)
            else:
                self.stop()

    def process_inference_result(self, original_frame, results):
        logger.info(f"Results type in process_inference_result: {type(results)}")
        
        detections = []
        if hasattr(results[0], 'boxes') and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf.cpu().numpy()[0]
                cls = int(box.cls.cpu().numpy()[0])
                detections.append([x1, y1, x2, y2, conf, cls])
        
        if self.tracking_checkbox.isChecked():
            self.object_tracker.update(detections)
            # draw_tracks 移到 annotate_frame 之后执行，避免在 RGB 帧上用 cv2 绘图

        # annotate_frame 内部：RGB→BGR(绘图)→BGR→RGB 返回
        tracked_frame = original_frame  # 直接传原始 RGB 帧
        self.last_annotated_frame = self.annotate_frame(tracked_frame, results)

        # ── 追踪轨迹绘制（在 BGR 帧上操作，确保 cv2 颜色正确）──
        if self.tracking_checkbox.isChecked():
            frame_bgr = cv2.cvtColor(self.last_annotated_frame, cv2.COLOR_RGB2BGR)
            frame_bgr = self.object_tracker.draw_tracks(
                frame_bgr,
                max_trajectory_length=self.max_trajectory_length,
                show_boxes=self.show_boxes_checkbox.isChecked()
            )
            self.last_annotated_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # ===== 科研增强：运动学分析（仅 pose 模型 + 按钮启用时）=====
        if (self.current_model_type == 'pose'
                and hasattr(self, 'bio_enabled_cb') and self.bio_enabled_cb.isChecked()
                and hasattr(results[0], 'keypoints') and results[0].keypoints is not None):
            try:
                for person_kpts in results[0].keypoints.data:
                    kps = person_kpts.cpu().numpy()  # (17, 3)
                    if kps.shape == (17, 3):
                        angles = calculate_all_joint_angles(kps, KEYPOINT_CONF_THRESHOLD)
                        angles.frame_id = self.frame_count
                        angles.timestamp = time.time()
                        angles.person_id = 0  # TODO: 与 tracker 关联
                        if not hasattr(self, 'bio_history'):
                            self.bio_history = BiomechanicsHistory(max_history=300)
                        self.bio_history.add(0, angles)

                        # 在 BGR 帧上绘制角度标注（cv2 函数需要 BGR 输入）
                        frame_bgr = cv2.cvtColor(self.last_annotated_frame, cv2.COLOR_RGB2BGR)
                        frame_bgr = draw_all_angles_on_frame(
                            frame_bgr, kps, angles,
                            conf_threshold=KEYPOINT_CONF_THRESHOLD)
                        self.last_annotated_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            except Exception as e:
                logger.debug(f"Biomechanics analysis skipped: {e}")

        # ================================================
        
        if self.counting_line:
            self.count_objects(results[0])
        self.count_classes(results[0])
        self.display_frame(self.last_annotated_frame)
        self.save_result_button.setEnabled(True)
        self.export_stats_button.setEnabled(True)
        self.export_full_data_btn.setEnabled(bool(self.collected_frames or self.collected_kpts))
        self.record_btn.setEnabled(True)

        # ── 录制帧写入 FFmpeg pipe ──
        if self.is_recording and self.video_proc is not None:
            try:
                frame_bgr = cv2.cvtColor(self.last_annotated_frame, cv2.COLOR_RGB2BGR)
                self.video_proc.stdin.write(frame_bgr.tobytes())
                self.recorded_frames += 1
            except (BrokenPipeError, OSError) as e:
                logger.error(f"录制写入失败: {e}")
                self.is_recording = False
                self.record_btn.setText("开始录制")
                self.record_btn.setStyleSheet("")

        # ── 收集帧级数据（用于详细导出）──
        try:
            self._collect_inference_data(results[0])
        except Exception as e:
            logger.debug(f"数据收集跳过: {e}")

        if self.is_image:
            self.is_inferencing = False
            self.start_button.setText("开始推理")


    def _collect_inference_data(self, result):
        """每帧推理后收集检测/关键点数据，用于 export_full_data"""
        fid = self.frame_count
        ts = time.time()

        # 检测结果
        if hasattr(result, 'boxes') and result.boxes is not None:
            for i, box in enumerate(result.boxes):
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                cls_name = self.class_names[cls] if self.class_names else f"Class_{cls}"

                tid = -1
                if (self.tracking_checkbox.isChecked()
                        and hasattr(self, 'object_tracker')
                        and hasattr(self.object_tracker, 'trackers')):
                    if i < len(self.object_tracker.trackers):
                        tid = self.object_tracker.trackers[i].get('id', -1)

                self.collected_frames.append({
                    'frame_id': fid,
                    'time_sec': ts,
                    'track_id': tid,
                    'class_name': cls_name,
                    'conf': conf,
                    'x1': float(xyxy[0]), 'y1': float(xyxy[1]),
                    'x2': float(xyxy[2]), 'y2': float(xyxy[3]),
                })

        # 关键点（pose 模型）
        if self.current_model_type == 'pose' and hasattr(result, 'keypoints'):
            if result.keypoints is not None:
                for pidx, kpt in enumerate(result.keypoints.data):
                    arr = kpt.cpu().numpy()
                    if arr.shape == (17, 3):
                        row = {'frame_id': fid, 'person_id': pidx, 'time_sec': ts}
                        for ki in range(17):
                            row[f'kp{ki}_x'] = float(arr[ki, 0])
                            row[f'kp{ki}_y'] = float(arr[ki, 1])
                            row[f'kp{ki}_c'] = float(arr[ki, 2])
                        self.collected_kpts.append(row)

    def count_classes(self, results):
        current_counts = {}
        if hasattr(results, 'boxes') and results.boxes is not None:
            for box in results.boxes:
                cls = int(box.cls.cpu().numpy()[0])
                # 容错：cls 可能超出 class_names 范围（模型类别数与加载的 class_names 不一致）
                if self.class_names and 0 <= cls < len(self.class_names):
                    class_name = self.class_names[cls]
                else:
                    class_name = f"Class {cls}"
                if class_name in current_counts:
                    current_counts[class_name] += 1
                else:
                    current_counts[class_name] = 1

        for class_name, count in current_counts.items():
            if class_name not in self.max_class_counts or count > self.max_class_counts[class_name]:
                self.max_class_counts[class_name] = count

        self.class_counts = current_counts
        logger.info(f"Current class counts: {self.class_counts}")
        logger.info(f"Max class counts: {self.max_class_counts}")

    def update_display(self):
        if self.is_inferencing and self.result_buffer:
            original_frame, results = self.result_buffer[-1]
            annotated_frame = self.annotate_frame(original_frame, results)
            self.display_frame(annotated_frame)
        elif not self.is_inferencing and self.frame_buffer:
            self.display_frame(self.frame_buffer[-1])

    def annotate_frame(self, frame, results):
        """
        frame 输入格式: RGB（来自模型推理管线的标准格式）
        内部 cv2 绘图需要 BGR，先转换再绘图，最后转回 RGB 输出。
        这样 last_annotated_frame 保持 RGB 供 Qt display_frame 使用；
        下游录制/保存时的 COLOR_RGB2BGR 转换也能得到正确的 BGR 数据。
        """
        # RGB → BGR（cv2.circle/rectangle/putText 等函数需要 BGR 输入）
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        if self.current_model_type == 'detection':
            frame_bgr = self.display_detection_results(frame_bgr, results[0])
        elif self.current_model_type == 'segmentation':
            frame_bgr = self.display_segmentation_results(frame_bgr, results[0])
        elif self.current_model_type == 'pose':
            frame_bgr = self.display_pose_results(frame_bgr, results[0])
        elif self.current_model_type == 'classification':
            frame_bgr = self.display_classification_results(frame_bgr, results)

        # BGR → RGB（返回给调用者，供 Qt 显示和后续处理）
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # (旧版 display_frame 已移除 — 与第2194行完整版重复，保留含 logger.debug 的版本)

    def display_detection_results(self, img, results):
        if not hasattr(results, 'boxes') or results.boxes is None:
            return img

        boxes = results.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf.cpu().numpy()[0]
            cls = int(box.cls.cpu().numpy()[0])
            
            color = self.get_class_color(cls)
            # 只在复选框选中时绘制边界框
            if self.show_boxes_checkbox.isChecked():
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                class_name = self.class_names[cls] if self.class_names else f"Class {cls}"
                label = f"{class_name}: {conf:.2f}"
                cv2.putText(img, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return img

    def display_segmentation_results(self, img, results):
        """绘制分割结果（优化：CPU端操作，减少GPU↔CPU切换）"""
        if not hasattr(results, 'masks') or results.masks is None:
            logger.debug("No masks found in segmentation results")
            return img

        try:
            masks = results.masks
            boxes = results.boxes
            h, w = img.shape[:2]
            
            # 在 CPU 上创建叠加层（避免每帧 GPU↔CPU 传输）
            overlay = img.copy().astype(np.float32)
            final_mask = np.zeros((h, w), dtype=np.float32)

            for mask_data, box in zip(masks.data.cpu(), boxes):
                # mask_data 已经在 CPU 上了（.cpu()）
                mask_np = mask_data[0].numpy()  # [H', W']
                
                # 用 OpenCV resize 替代 F.interpolate（纯CPU操作）
                if mask_np.shape[:2] != (h, w):
                    mask_np = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_LINEAR)
                
                cls = int(box.cls.item())
                color = self.get_class_color(cls)
                
                # 二值掩码 + 累加颜色
                binary = (mask_np > 0.5).astype(np.float32)
                final_mask = np.maximum(final_mask, binary)
                for c in range(3):
                    overlay[..., c] += binary * color[c]

                # 绘制边界框和标签
                if self.show_boxes_checkbox.isChecked():
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    conf = box.conf[0].item()
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    class_name = self.class_names[cls] if self.class_names else f"Class {cls}"
                    label = f"{class_name}: {conf:.2f}"
                    cv2.putText(img, label, (x1, y1 - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # 混合原图和掩码
            if np.any(final_mask > 0):
                alpha = 0.5
                mask_3ch = final_mask[:, :, np.newaxis]
                blended = img.astype(np.float32) * (1 - alpha * mask_3ch) + overlay * alpha * mask_3ch
                return np.clip(blended, 0, 255).astype(np.uint8)

            return img

        except Exception as e:
            logger.error(f"Error in display_segmentation_results: {str(e)}")
            return img

    # (旧版 display_pose_results 已移除 — 与第1615行完整版重复，为死代码)

    def display_pose_results(self, img, results):
        if not hasattr(results, 'keypoints') or results.keypoints is None:
            print("No keypoints found in pose results")
            return img

        keypoints = results.keypoints
        boxes = results.boxes

        # 定义不同身体部位的颜色（BGR 顺序，因为传入 frame 是 BGR）
        colors = {
            'head': (0, 0, 255),     # BGR 红色（视觉上看起来是红色）
            'body': (0, 255, 0),     # BGR 绿色（绿色在 BGR 和 RGB 中相同）
            'arms': (0, 165, 255),   # BGR 橙色
            'legs': (255, 0, 255)    # BGR 品红色（保持不变）
        }

        for person_keypoints, box in zip(keypoints, boxes):
            kpts = person_keypoints.data[0]
            for kpt in kpts:
                x, y, conf = kpt
                if conf > KEYPOINT_CONF_THRESHOLD:
                    # BGR 顺序：绿色 (0,255,0)
                    cv2.circle(img, (int(x), int(y)), 5, (0, 255, 0), -1)

            connections = [
                ((0, 1), 'head'), ((0, 2), 'head'), ((1, 3), 'head'), ((2, 4), 'head'),
                ((0, 5), 'body'), ((0, 6), 'body'),
                ((5, 6), 'body'), ((5, 11), 'body'), ((6, 12), 'body'), ((11, 12), 'body'),
                ((5, 7), 'arms'), ((7, 9), 'arms'), ((6, 8), 'arms'), ((8, 10), 'arms'),
                ((11, 13), 'legs'), ((13, 15), 'legs'), ((12, 14), 'legs'), ((14, 16), 'legs')
            ]
            for (connection, body_part) in connections:
                pt1, pt2 = kpts[connection[0]], kpts[connection[1]]
                if pt1[2] > KEYPOINT_CONF_THRESHOLD and pt2[2] > KEYPOINT_CONF_THRESHOLD:
                    cv2.line(img, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1])), colors[body_part], 2)

            x1, y1, x2, y2 = box.xyxy[0]
            conf = box.conf[0]
            # BGR 顺序：绿色 (0,255,0)
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            label = f"Person: {conf:.2f}"
            cv2.putText(img, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return img

    def display_classification_results(self, img, results):
        if not hasattr(results[0], 'probs'):
            print("No probabilities found in classification results")
            return img

        probs = results[0].probs
        if probs is None:
            print("Probabilities are None")
            return img

        top_indices = probs.top5

        for i, idx in enumerate(top_indices):
            class_name = self.class_names[idx] if self.class_names else f"Class {idx}"
            prob = probs.top5conf[i].item()
            label = f"{class_name}: {prob:.2f}"
            cv2.putText(img, label, (10, 30 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        return img

    def closeEvent(self, event):
        self.stop()
        if self.capture_window:
            self.capture_window.close()
        event.accept()

    def update_inference_parameters(self):
        if self.model:
            self.model.conf = self.confidence_threshold
            self.model.iou = self.nms_iou_threshold  # 使用NMS专用IOU阈值
            self.model.max_det = self.max_det
            # 更新分辨率和TTA设置
            self.model.imgsz = self.resolution
            self.model.augment = self.use_tta
        if self.inference_thread:
            self.restart_inference()
        logger.info(f"Updated inference parameters: conf={self.confidence_threshold}, nms_iou={self.nms_iou_threshold}, tracker_iou={self.tracker_iou_threshold}, max_det={self.max_det}, resolution={self.resolution}, use_tta={self.use_tta}")

    def restart_inference(self):
        if self.inference_thread:
            self.stop_inference()
        self.start_inference()

    # (旧版 stop_inference 已移除 — 与第1063行完整版重复，保留含捕获线程重启逻辑的版本)

    def save_result(self):
        """保存推理结果（图片/视频）。视频推荐用「开始录制」按钮实时录制"""
        if self.last_annotated_frame is None:
            QMessageBox.warning(self, "警告", "没有可保存的结果")
            return

        if self.is_image:
            file_name, _ = QFileDialog.getSaveFileName(
                self, "保存图片", "", "PNG 图片 (*.png);;JPEG 图片 (*.jpg *.jpeg)"
            )
            if file_name:
                cv2.imwrite(file_name, cv2.cvtColor(self.last_annotated_frame, cv2.COLOR_RGB2BGR))
                QMessageBox.information(self, "成功", f"图片已保存到 {file_name}")
        else:
            # ── 视频模式：提示用户使用录制功能，同时提供"全量重推理导出"选项 ──
            reply = QMessageBox.question(self, "保存视频",
                "视频导出有两种方式：\n\n"
                "● 【推荐】使用「开始录制」按钮实时录制\n"
                "   （推理过程中点击，边推边录）\n\n"
                "● 【备选】现在重新推理整个视频并导出\n"
                "   （速度较慢但不需要重新操作）\n\n"
                "选择哪种方式？",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
                QMessageBox.Cancel)

            if reply == QMessageBox.Yes:
                self._export_video_full_reinfer()
            elif reply == QMessageBox.No:
                QMessageBox.information(self, "提示",
                    "请在下次推理前点击「开始录制」按钮。\n"
                    "推理过程中再次点击即可停止并自动保存。")

    def _export_video_full_reinfer(self):
        """对整个视频重新推理并导出（FFmpeg pipe H.264）"""
        if not (self.cap and self.cap.isOpened() and hasattr(self, 'current_video_path')
                and self.current_video_path and os.path.isfile(self.current_video_path)):
            QMessageBox.warning(self, "警告", "当前不是文件视频源（可能是摄像头），无法重推理导出。")
            return

        file_name, _ = QFileDialog.getSaveFileName(
            self, "保存视频（全量重推理）", "", "MP4 视频 (*.mp4)"
        )
        if not file_name:
            return

        ffmpeg_path = r"E:\YOLOV11 1.0 - 副本\FFmpeg\bin\ffmpeg.exe"
        if not os.path.exists(ffmpeg_path):
            ffmpeg_path = "ffmpeg"

        try:
            h, w = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            fps = max(int(self.fps), 25)

            cmd = [
                ffmpeg_path, "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{w}x{h}", "-r", str(fps),
                "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                "-movflags", "+faststart",
                file_name,
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            progress = QProgressDialog("正在重新推理并导出...", "取消", 0, total_frames, self)
            progress.setWindowTitle("视频导出")
            progress.setMinimumDuration(500)
            progress.setWindowModality(Qt.WindowModal)

            saved_pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_idx = 0
            canceled = False

            while True:
                ret, frame = self.cap.read()
                if not ret or progress.wasCanceled():
                    canceled = True
                    break
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.model(frame_rgb, device=self.device,
                                     conf=self.confidence_threshold, iou=self.iou_threshold,
                                     max_det=self.max_det)
                ann = self.annotate_frame(frame_rgb, results)
                proc.stdin.write(cv2.cvtColor(ann, cv2.COLOR_RGB2BGR).tobytes())
                frame_idx += 1
                progress.setValue(frame_idx)

            proc.stdin.close()
            proc.wait(timeout=60)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, saved_pos)

            if canceled:
                logger.info(f"Video export cancelled at frame {frame_idx}")
            else:
                QMessageBox.information(self, "完成",
                    f"视频已导出到:\n{file_name}\n共 {frame_idx} 帧")

        except Exception as e:
            logger.error(f"_export_video_full_reinfer error: {e}")
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "错误", f"导出失败：\n{str(e)}")

        logger.info(f"Result saved to {file_name}")

    def set_counting_line(self):
        """设置计数线"""
        try:
            if self.last_annotated_frame is not None or self.frame_buffer:
                self.counting_line = None
                self.is_setting_line = True
                QMessageBox.information(self, "设置计数线", "请在图像上点击并拖动来设置计数线")
            else:
                QMessageBox.warning(self, "警告", "请先加载图像或视频并进行推理")
        except Exception as e:
            logger.error(f"Error in set_counting_line: {str(e)}")
            QMessageBox.critical(self, "错误", f"设置计数线时出错：{str(e)}")

    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if self.is_setting_line:
            # 获取图像标签的位置和大小
            label_rect = self.image_label.geometry()
            # 获取鼠标在窗口中的位置
            mouse_pos = event.pos()
            # 计算鼠标相对于图像标签的位置
            relative_pos = QPoint(mouse_pos.x() - label_rect.x(), mouse_pos.y() - label_rect.y())
            
            # 检查点击是否在图像标签内
            if label_rect.contains(mouse_pos):
                self.origin = relative_pos
                if not self.rubber_band:
                    self.rubber_band = QRubberBand(QRubberBand.Line, self.image_label)
                self.rubber_band.setGeometry(QRect(self.origin, QSize()))
                self.rubber_band.show()

    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        if self.is_setting_line and self.rubber_band:
            # 获取图像标签的位置和大小
            label_rect = self.image_label.geometry()
            # 获取鼠标在窗口中的位置
            mouse_pos = event.pos()
            # 计算鼠标相对于图像标签的位置
            relative_pos = QPoint(mouse_pos.x() - label_rect.x(), mouse_pos.y() - label_rect.y())
            
            # 检查移动是否在图像标签内
            if label_rect.contains(mouse_pos):
                self.rubber_band.setGeometry(QRect(self.origin, relative_pos).normalized())

    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        if self.is_setting_line:
            try:
                if self.rubber_band:
                    self.rubber_band.hide()
                    
                    # 获取图像标签的位置和大小
                    label_rect = self.image_label.geometry()
                    # 获取图像标签中显示的图像的实际大小
                    pixmap = self.image_label.pixmap()
                    if pixmap:
                        pixmap_rect = self.get_scaled_pixmap_rect()
                        
                        # 计算开始和结束点相对于实际显示图像的位置
                        start_pos = QPoint(
                            self.origin.x() - pixmap_rect.x(),
                            self.origin.y() - pixmap_rect.y()
                        )
                        end_pos = QPoint(
                            event.pos().x() - label_rect.x() - pixmap_rect.x(),
                            event.pos().y() - label_rect.y() - pixmap_rect.y()
                        )
                        
                        # 转换坐标到原始图像尺寸
                        self.counting_line = [
                            int(start_pos.x() / self.image_scale),
                            int(start_pos.y() / self.image_scale),
                            int(end_pos.x() / self.image_scale),
                            int(end_pos.y() / self.image_scale)
                        ]
                        
                        self.is_setting_line = False
                        
                        # 重新显示当前帧
                        if self.last_annotated_frame is not None:
                            self.display_frame(self.last_annotated_frame)
                        elif self.frame_buffer:
                            self.display_frame(self.frame_buffer[-1])
                        
                        QMessageBox.information(self, "计数线设置", "计数线已设置完成")
                        logger.info(f"Counting line set: {self.counting_line}")
            except Exception as e:
                logger.error(f"Error in mouseReleaseEvent: {str(e)}")
                QMessageBox.critical(self, "错误", f"结束设置计数线时出错：{str(e)}")

    def get_scaled_pixmap_rect(self):
        """获取实际显示的图像区域"""
        pixmap = self.image_label.pixmap()
        if not pixmap:
            return QRect()
        
        # 获取标签和图像的尺寸
        label_size = self.image_label.size()
        scaled_size = pixmap.size()
        scaled_size.scale(label_size, Qt.KeepAspectRatio)
        
        # 计算图像在标签中的位置（居中显示）
        x = (label_size.width() - scaled_size.width()) // 2
        y = (label_size.height() - scaled_size.height()) // 2
        
        return QRect(x, y, scaled_size.width(), scaled_size.height())

    def count_objects(self, results):
        if self.counting_line is None or len(self.counting_line) != 4:
            return

        if not hasattr(results, 'boxes') or results.boxes is None:
            return

        boxes = results.boxes
        current_tracks = {}

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cls = int(box.cls.cpu().numpy()[0])
            class_name = self.class_names[cls] if self.class_names else f"Class {cls}"
            
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            min_distance = float('inf')
            closest_track_id = None

            for track_id, track in self.object_tracks.items():
                if track:
                    last_x, last_y = track[-1]
                    distance = np.sqrt((center_x - last_x)**2 + (center_y - last_y)**2)
                    if distance < min_distance:
                        min_distance = distance
                        closest_track_id = track_id

            if min_distance < COUNT_LINE_MATCH_DIST:  # 计数线匹配距离阈值(像素)
                current_tracks[closest_track_id] = (center_x, center_y, class_name)
                if len(self.object_tracks[closest_track_id]) > 1:
                    prev_point = self.object_tracks[closest_track_id][-1]
                    curr_point = (center_x, center_y)
                    if self.intersect(prev_point, curr_point, 
                                      (self.counting_line[0], self.counting_line[1]),
                                      (self.counting_line[2], self.counting_line[3])):
                        if center_y > prev_point[1]:
                            self.count_down += 1
                        else:
                            self.count_up += 1
                        
                        # 更新类别经过计数线的次数
                        if class_name in self.class_line_counts:
                            self.class_line_counts[class_name] += 1
                        else:
                            self.class_line_counts[class_name] = 1
            else:
                self.track_id += 1
                current_tracks[self.track_id] = (center_x, center_y, class_name)

        # 更新跟踪
        for track_id, (x, y, class_name) in current_tracks.items():
            if track_id in self.object_tracks:
                self.object_tracks[track_id].append((x, y))
            else:
                self.object_tracks[track_id] = [(x, y)]

        # 移除旧的跟踪
        self.object_tracks = {k: v for k, v in self.object_tracks.items() if k in current_tracks}

        # 打印日志以便调试
        logger.info(f"Current counts - Up: {self.count_up}, Down: {self.count_down}")



    # ════════════════ 视频录制功能 ════════════════

    def toggle_recording(self):
        """切换视频录制状态（FFmpeg pipe 写 H.264，浏览器可播放）"""
        if not self.is_recording:
            # ── 开始录制 ──
            file_name, _ = QFileDialog.getSaveFileName(
                self, "保存录制视频", "", "MP4 视频 (*.mp4)"
            )
            if not file_name:
                return

            # 获取帧尺寸
            if self.last_annotated_frame is not None:
                h, w = self.last_annotated_frame.shape[:2]
            else:
                w, h = 1280, 720

            # FFmpeg 路径（优先用本地，否则系统 PATH）
            ffmpeg_path = r"E:\YOLOV11 1.0 - 副本\FFmpeg\bin\ffmpeg.exe"
            if not os.path.exists(ffmpeg_path):
                ffmpeg_path = "ffmpeg"

            try:
                cmd = [
                    ffmpeg_path,
                    "-y",                          # 覆盖输出
                    "-f", "rawvideo",
                    "-pix_fmt", "bgr24",
                    "-s", f"{w}x{h}",
                    "-r", str(max(int(self.fps), 25)),
                    "-i", "pipe:0",
                    "-c:v", "libx264",
                    "-preset", "medium",
                    "-crf", "23",
                    "-pix_fmt", "yuv420p",         # 浏览器兼容关键！
                    "-color_primaries", "bt709",
                    "-color_trc", "bt709",
                    "-colorspace", "bt709",
                    "-movflags", "+faststart",
                    file_name,
                ]
                self.video_proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
                self.is_recording = True
                self.recorded_frames = 0
                self.record_output_path = file_name
                self.record_btn.setText("⏹ 停止录制")
                self.record_btn.setStyleSheet(
                    "background-color: #d32f2f; color: white; font-weight: bold;"
                )
                logger.info(f"录制开始 → {file_name} ({w}x{h}@{self.fps}fps)")
            except Exception as e:
                logger.error(f"录制启动失败: {e}")
                QMessageBox.critical(self, "错误", f"无法启动 FFmpeg 录制：\n{str(e)}")
        else:
            # ── 停止录制 ──
            self.is_recording = False
            if self.video_proc is not None:
                try:
                    self.video_proc.stdin.close()
                    self.video_proc.wait(timeout=30)
                except Exception as e:
                    logger.warning(f"FFmpeg 关闭时异常: {e}")
                    self.video_proc.kill()
                finally:
                    self.video_proc = None

            self.record_btn.setText("开始录制")
            self.record_btn.setStyleSheet("")
            n = self.recorded_frames
            logger.info(f"录制停止: 共 {n} 帧")
            QMessageBox.information(self, "录制完成",
                f"视频已保存到:\n{self.record_output_path}\n\n共 {n} 帧")


    def export_full_data(self):
        """导出完整的帧级数据（检测+轨迹+关键点+运动学）"""
        try:
            if not self.collected_frames and not self.collected_kpts:
                QMessageBox.warning(self, "提示",
                    "没有可导出的详细数据。\n请先加载模型并运行推理。")
                return

            file_name, _ = QFileDialog.getSaveFileName(
                self, "导出详细数据", "",
                "Excel 文件 (*.xlsx);;CSV 文件 (*.csv)"
            )
            if not file_name:
                return

            # ── 格式转换：collected_frames → trajectory_data ──
            trajectory_data = []
            for f in self.collected_frames:
                x1, y1, x2, y2 = f['x1'], f['y1'], f['x2'], f['y2']
                trajectory_data.append({
                    'image_name': '',
                    'frame_num': f['frame_id'],
                    'time_sec': round(f['time_sec'], 3),
                    'track_id': f['track_id'],
                    'cx': round((x1 + x2) / 2, 1),
                    'cy': round((y1 + y2) / 2, 1),
                    'w': round(x2 - x1, 1),
                    'h': round(y2 - y1, 1),
                    'class': f['class_name'],
                    'conf': round(f['conf'], 4),
                })

            # ── 格式转换：collected_kpts → keypoint_data ──
            keypoint_data = []
            for k in self.collected_kpts:
                row = {
                    'image_name': '',
                    'frame_num': k['frame_id'],
                    'person_id': k['person_id'],
                }
                for ki in range(17):
                    x = k.get(f'kp{ki}_x', 0)
                    y = k.get(f'kp{ki}_y', 0)
                    c = k.get(f'kp{ki}_c', 0)
                    row[f'KP{ki}_x'] = round(x, 1) if x else ''
                    row[f'KP{ki}_y'] = round(y, 1) if y else ''
                    row[f'KP{ki}_conf'] = round(c, 4) if c else ''
                keypoint_data.append(row)

            # ── 运动学数据（BiomechanicsHistory → 字典列表）──
            bio_list = []
            bio_hist = getattr(self, 'bio_history', None)
            if bio_hist is not None:
                try:
                    # BiomechanicsHistory.histories: Dict[int, deque[JointAngles]]
                    for pid, angle_deque in bio_hist.histories.items():
                        for ja in angle_deque:
                            d = ja.to_dict()
                            d['person_id'] = pid
                            bio_list.append(d)
                except Exception as e:
                    logger.warning(f"bio_history conversion failed: {e}")

            from src.data_exporter import export_all
            export_all(
                output_path=file_name,
                trajectory_data=trajectory_data,
                keypoint_data=keypoint_data,
                biomechanics_data=bio_list,
                class_counts=dict(self.class_counts) if hasattr(self, 'class_counts') else None,
                summary_info={
                    '模型类型': getattr(self, 'current_model_type', 'unknown'),
                    '总帧数': len(self.collected_frames),
                    '检测总数': len(self.collected_frames),
                    '关键点帧数': len(self.collected_kpts),
                } if hasattr(self, 'class_counts') else None,
            )
            QMessageBox.information(self, "导出成功",
                f"详细数据已导出到:\n{file_name}")
            logger.info(f"Full data exported to {file_name}")

        except Exception as e:
            logger.error(f"export_full_data error: {e}")
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "错误", f"导出失败：\n{str(e)}")

    def export_statistics(self):
        try:
            if not self.class_counts and not self.max_class_counts and not self.class_line_counts:
                QMessageBox.warning(self, "警告", "没有可导出的统计数据")
                return

            # 创建数据框
            data = {
                '类别': [],
                '当前计数': [],
                '最大计数': [],
                '经过计数线次数': []
            }

            # 合并所有类别
            all_classes = set(list(self.class_counts.keys()) + 
                              list(self.max_class_counts.keys()) + 
                              list(self.class_line_counts.keys()))

            for cls in all_classes:
                data['类别'].append(cls)
                data['当前计数'].append(self.class_counts.get(cls, 0))
                data['最大计数'].append(self.max_class_counts.get(cls, 0))
                data['经过计数线次数'].append(self.class_line_counts.get(cls, 0))

            df = pd.DataFrame(data)

            # 添加总计行
            total_row = pd.DataFrame({
                '类别': ['总计'],
                '当前计数': [df['当前计数'].sum()],
                '最大计数': [df['最大计数'].sum()],
                '经过计数线次数': [df['经过计数线次数'].sum()]
            })
            df = pd.concat([df, total_row], ignore_index=True)

            # 添加上行/下行计数
            up_down_df = pd.DataFrame({
                '类别': ['上行计数', '下行计数'],
                '当前计数': [self.count_up, self.count_down],
                '最大计数': [self.count_up, self.count_down],
                '经过计数线次数': [self.count_up, self.count_down]
            })
            df = pd.concat([df, up_down_df], ignore_index=True)

            # 导出到文件
            file_name, _ = QFileDialog.getSaveFileName(self, "保存统计数据", "", "Excel文件 (*.xlsx);;CSV文件 (*.csv)")
            if file_name:
                if file_name.endswith('.xlsx'):
                    try:
                        df.to_excel(file_name, index=False, sheet_name='统计数据')
                    except ImportError:
                        QMessageBox.warning(self, "警告", "无法导出为Excel格式，将保存为CSV格式")
                        file_name = file_name[:-5] + '.csv'
                        df.to_csv(file_name, index=False, encoding='utf-8-sig')
                elif file_name.endswith('.csv'):
                    df.to_csv(file_name, index=False, encoding='utf-8-sig')
                else:
                    file_name += '.csv'
                    df.to_csv(file_name, index=False, encoding='utf-8-sig')
                
                QMessageBox.information(self, "成功", f"统计数据已保存到 {file_name}")
                logger.info(f"Statistics exported to {file_name}")
        except Exception as e:
            logger.error(f"Error exporting statistics: {str(e)}")
            QMessageBox.critical(self, "错误", f"导出统计数据时出错：{str(e)}")

    def reset_statistics(self):
        """重置所有统计数据"""
        self.class_counts = {}
        self.max_class_counts = {}
        self.class_line_counts = {}
        self.count_up = 0
        self.count_down = 0
        self.track_id = 0
        self.object_tracks.clear()
        QMessageBox.information(self, "成功", "统计数据已重置")
        self.display_frame(self.last_annotated_frame)  

    def toggle_statistics_display(self):
        """切换统计数据的显示状态"""
        self.show_statistics = not self.show_statistics
        if self.show_statistics:
            self.toggle_stats_button.setText("隐藏统计数据")
        else:
            self.toggle_stats_button.setText("显示统计数据")
        self.display_frame(self.last_annotated_frame)  

    def start_window_capture(self):
        """启动进程窗口捕获"""
        if self.model is None:
            QMessageBox.warning(self, "警告", "请先加载模型！")
            return
        
        try:
            # 停止之前的捕获
            self.stop()
            
            # 关闭屏幕捕获窗口（如果存在）
            if self.capture_window:
                self.capture_window.hide()
                self.capture_window = None
            
            # 停止屏幕捕获定时器
            self.capture_timer.stop()
            self.capture_rect = None
            
            # 创建新的窗口捕获线程
            self.window_capture_thread = WindowCaptureThread(self)
            self.window_capture_thread.frame_captured.connect(self.on_window_frame_captured)
            
            # 获取进程列表
            processes = self.window_capture_thread.capturer.list_processes()
            if not processes:
                QMessageBox.warning(self, "警告", "未找到可用进程")
                return
                
            # 创建进程选择对话框
            dialog = QDialog(self)
            dialog.setWindowTitle("选择要捕获的进程")
            layout = QVBoxLayout()
            
            # 添加进程列表
            combo = QComboBox()
            for proc in processes:
                combo.addItem(f"{proc['name']} ({proc['title']}) - PID: {proc['pid']}", proc)
            layout.addWidget(combo)
            
            # 添加确定按钮
            button = QPushButton("确定")
            button.clicked.connect(dialog.accept)
            layout.addWidget(button)
            
            dialog.setLayout(layout)
            
            if dialog.exec_() == QDialog.Accepted:
                selected_proc = combo.currentData()
                if selected_proc:  # 确保选择了有效的进程
                    if self.window_capture_thread.capturer.find_window_by_pid_and_title(
                        selected_proc['pid'], 
                        selected_proc['title']
                    ):
                        self.window_capture_thread.start()
                        self.start_button.setEnabled(True)
                        logger.info(f"Started capturing process: {selected_proc['name']} (PID: {selected_proc['pid']})")
                        QMessageBox.information(
                            self, 
                            "成功", 
                            f"开始捕获进程: {selected_proc['name']} (PID: {selected_proc['pid']})"
                        )
                    else:
                        QMessageBox.warning(self, "错误", "无法捕获选定的进程窗口")
                else:
                    QMessageBox.warning(self, "错误", "未选择有效的进程")
                
        except Exception as e:
            logger.error(f"启动进程捕获时出错: {str(e)}")
            QMessageBox.critical(self, "错误", f"启动进程捕获时出错: {str(e)}")

    def on_window_frame_captured(self, frame):
        """处理捕获的窗口画面"""
        try:
            if frame is not None and frame.size > 0:
                # 确保帧数据有效
                if len(frame.shape) == 3 and frame.shape[2] >= 3:
                    self.frame_buffer.append(frame.copy())  # 创建副本避免数据竞争
                    if self.is_inferencing and self.inference_thread:
                        self.inference_thread.update_frame(frame.copy())
                    else:
                        self.display_frame(frame)
                    logger.debug(f"Processed frame shape: {frame.shape}")
                else:
                    logger.warning(f"Invalid frame shape in on_window_frame_captured: {frame.shape}")
            else:
                logger.warning("Received None or empty frame in on_window_frame_captured")
        except Exception as e:
            logger.error(f"Error in on_window_frame_captured: {str(e)}")

    def display_frame(self, frame):
        """显示帧画面"""
        if frame is not None and frame.size > 0:
            try:
                # 确保帧数据有效
                if len(frame.shape) == 3 and frame.shape[2] >= 3:
                    height, width, channel = frame.shape
                    bytes_per_line = 3 * width
                    
                    # 确保使用RGB格式
                    if channel == 4:  # 如果是RGBA格式
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
                    
                    # 创建QImage
                    q_image = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
                    pixmap = QPixmap.fromImage(q_image)
                    
                    # 获取标签大小并保持纵横比
                    label_size = self.image_label.size()
                    scaled_pixmap = pixmap.scaled(label_size, Qt.KeepAspectRatio, Qt.FastTransformation)
                    
                    # 计算缩放比例
                    self.image_scale = scaled_pixmap.width() / width
                    
                    # 创建新的pixmap用于绘制
                    result_pixmap = QPixmap(label_size)
                    result_pixmap.fill(Qt.transparent)
                    
                    # 创建painter
                    painter = QPainter(result_pixmap)
                    
                    # 计算居中位置
                    x = (label_size.width() - scaled_pixmap.width()) // 2
                    y = (label_size.height() - scaled_pixmap.height()) // 2
                    
                    # 绘制图像
                    painter.drawPixmap(x, y, scaled_pixmap)
                    
                    # 如果有计数线，绘制它
                    if self.counting_line and len(self.counting_line) == 4:
                        painter.setPen(QPen(QColor(255, 0, 0), 2, Qt.SolidLine))
                        scaled_line = [int(p * self.image_scale) for p in self.counting_line]
                        painter.drawLine(scaled_line[0], scaled_line[1], scaled_line[2], scaled_line[3])
                    
                    # 如果显示统计数据
                    if self.show_statistics:
                        painter.setPen(QPen(QColor(0, 255, 0)))
                        painter.setFont(QFont("Arial", 12))
                        
                        # 绘制计数数据
                        y_offset = 30
                        painter.drawText(10, y_offset, f"上行: {self.count_up}")
                        y_offset += 30
                        painter.drawText(10, y_offset, f"下行: {self.count_down}")
                        
                        # 绘制类别计数
                        for class_name, count in self.class_counts.items():
                            y_offset += 30
                            max_count = self.max_class_counts.get(class_name, 0)
                            painter.drawText(10, y_offset, f"{class_name}: {count}/{max_count}")
                        
                        # 绘制经过计数线的次数
                        for class_name, count in self.class_line_counts.items():
                            y_offset += 30
                            painter.drawText(10, y_offset, f"{class_name} 经过: {count}")
                    
                    painter.end()
                    
                    # 显示结果
                    self.image_label.setPixmap(result_pixmap)
                    
                    logger.debug(f"Displayed frame - Original size: {width}x{height}, Scaled size: {scaled_pixmap.width()}x{scaled_pixmap.height()}")
                else:
                    logger.warning(f"Invalid frame shape in display_frame: {frame.shape}")
            except Exception as e:
                logger.error(f"Error in display_frame: {str(e)}")
        else:
            logger.warning("Attempted to display None or empty frame")

    def stop(self):
        """停止所有捕获和推理"""
        logger.info("Stopping all capture and inference...")

        # ── 停止视频录制（如果有）──
        if self.is_recording and self.video_proc is not None:
            try:
                self.is_recording = False
                self.video_proc.stdin.close()
                self.video_proc.wait(timeout=30)
                self.video_proc = None
                self.record_btn.setText("开始录制")
                self.record_btn.setStyleSheet("")
                logger.info(f"录制自动停止: 共 {self.recorded_frames} 帧")
            except Exception as e:
                logger.warning(f"停止录制时异常: {e}")
                if self.video_proc:
                    self.video_proc.kill()
                    self.video_proc = None

        # 停止推理
        self.is_inferencing = False

        # 停止所有定时器
        self.timer.stop()
        self.capture_timer.stop()
        self.display_timer.stop()

        # 停止推理线程
        if self.inference_thread:
            try:
                self.inference_thread.stop()
                self.inference_thread.wait()
                self.inference_thread = None
            except Exception as e:
                logger.error(f"Error stopping inference thread: {str(e)}")

        # 停止窗口捕获线程
        if self.window_capture_thread:
            try:
                self.window_capture_thread.stop()
                self.window_capture_thread.wait()
                self.window_capture_thread = None
            except Exception as e:
                logger.error(f"Error stopping window capture thread: {str(e)}")

        # 停止摄像头捕获
        if self.cap is not None:
            try:
                self.cap.release()
                self.cap = None
            except Exception as e:
                logger.error(f"Error releasing camera: {str(e)}")

        # 关闭屏幕捕获窗口
        if self.capture_window:
            try:
                self.capture_window.hide()
                self.capture_window = None
            except Exception as e:
                logger.error(f"Error hiding capture window: {str(e)}")
        
        # 清除捕获相关的状态
        self.capture_rect = None
        
        # 重置按钮状态
        self.start_button.setText("开始推理")
        self.start_button.setEnabled(True)
        
        logger.info("All capture and inference stopped successfully")

    def clear_counting_line(self):
        """清除计数线"""
        try:
            if self.counting_line is not None:
                self.counting_line = None
                # 重新显示当前帧，但不显示计数线
                if self.last_annotated_frame is not None:
                    self.display_frame(self.last_annotated_frame)
                elif self.frame_buffer:
                    self.display_frame(self.frame_buffer[-1])
                QMessageBox.information(self, "成功", "计数线已清除")
                logger.info("Counting line cleared")
            else:
                QMessageBox.information(self, "提示", "当前没有设置计数线")
        except Exception as e:
            logger.error(f"Error clearing counting line: {str(e)}")
            QMessageBox.critical(self, "错误", f"清除计数线时出错：{str(e)}")

if __name__ == '__main__':
    try:
        app = QApplication(sys.argv)
        window = ObjectDetectionApp()
        window.show()
        sys.exit(app.exec_())
    except Exception as e:
        logger.critical(f"Unhandled exception in main: {str(e)}")
        print(f"发生严重错误，请查看日志文件获取详细信息：{str(e)}")