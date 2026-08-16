"""
YOLOv11 WebUI - Streamlit Edition v2.1
- Fixed video inference freeze
- Proper progress display
- Browser-compatible video output
"""
import os
import sys
import json
import logging
import tempfile
import subprocess
import shutil
import time
from datetime import datetime
from threading import Thread

import streamlit as st
import numpy as np
import cv2
import torch

logging.basicConfig(level=logging.INFO)

# COCO 17 keypoints
COCO_KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

TRANSLATIONS = {
    'person': '人', 'bicycle': '自行车', 'car': '汽车', 'motorcycle': '摩托车',
    'airplane': '飞机', 'bus': '公交车', 'train': '火车', 'truck': '卡车',
    'boat': '船', 'traffic light': '交通灯', 'fire hydrant': '消防栓',
    'stop sign': '停止标志', 'bench': '长凳', 'bird': '鸟', 'cat': '猫',
    'dog': '狗', 'horse': '马', 'sheep': '羊', 'cow': '牛', 'elephant': '大象',
    'bear': '熊', 'zebra': '斑马', 'giraffe': '长颈鹿', 'backpack': '背包',
    'umbrella': '雨伞', 'handbag': '手提包', 'tie': '领带', 'suitcase': '行李箱',
    'frisbee': '飞盘', 'skis': '滑雪板', 'snowboard': '单板滑雪',
    'sports ball': '运动球', 'kite': '风筝', 'baseball bat': '棒球棒',
    'baseball glove': '棒球手套', 'skateboard': '滑板', 'surfboard': '冲浪板',
    'tennis racket': '网球拍', 'bottle': '瓶子', 'wine glass': '酒杯',
    'cup': '杯子', 'fork': '叉子', 'knife': '刀', 'spoon': '勺子', 'bowl': '碗',
    'banana': '香蕉', 'apple': '苹果', 'sandwich': '三明治', 'orange': '橙子',
    'broccoli': '西兰花', 'carrot': '胡萝卜', 'hot dog': '热狗', 'pizza': '披萨',
    'donut': '甜甜圈', 'cake': '蛋糕', 'chair': '椅子', 'couch': '沙发',
    'potted plant': '盆栽', 'bed': '床', 'dining table': '餐桌', 'toilet': '马桶',
    'tv': '电视', 'laptop': '笔记本电脑', 'mouse': '鼠标', 'remote': '遥控器',
    'keyboard': '键盘', 'cell phone': '手机', 'microwave': '微波炉', 'oven': '烤箱',
    'toaster': '烤面包机', 'sink': '水槽', 'refrigerator': '冰箱', 'book': '书',
    'clock': '时钟', 'vase': '花瓶', 'scissors': '剪刀', 'teddy bear': '泰迪熊',
    'toothbrush': '牙刷',
}

def translate_label(label):
    return TRANSLATIONS.get(label.lower(), label)

cuda_available = torch.cuda.is_available()
models = {}

ONLINE_MODELS = {
    "检测": ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt"],
    "分割": ["yolo11n-seg.pt", "yolo11s-seg.pt", "yolo11m-seg.pt", "yolo11l-seg.pt", "yolo11x-seg.pt"],
    "姿态": ["yolo11n-pose.pt", "yolo11s-pose.pt", "yolo11m-pose.pt", "yolo11l-pose.pt", "yolo11x-pose.pt"],
    "分类": ["yolo11n-cls.pt", "yolo11s-cls.pt", "yolo11m-cls.pt", "yolo11l-cls.pt", "yolo11x-cls.pt"],
    "OBB": ["yolo11n-obb.pt", "yolo11s-obb.pt", "yolo11m-obb.pt", "yolo11l-obb.pt", "yolo11x-obb.pt"]
}

TASK_FOLDERS = {
    "检测": "detection", "分割": "segmentation", "姿态": "pose",
    "分类": "classification", "OBB": "obb"
}

def get_available_models(task):
    models_dir = "models"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    task_folder = TASK_FOLDERS.get(task)
    if not task_folder:
        return []
    task_path = os.path.join(models_dir, task_folder)
    if not os.path.exists(task_path):
        os.makedirs(task_path)
    local_models = set(f for f in os.listdir(task_path) if f.endswith('.pt'))
    online_models = set(ONLINE_MODELS.get(task, []))
    return sorted(list(local_models.union(online_models)))

def get_model(task, model_name, device):
    task_folder = TASK_FOLDERS.get(task)
    model_path = os.path.join("models", task_folder, model_name)
    if not os.path.exists(model_path):
        model_path = download_model(task, model_name)
    cache_key = (task, model_name, device)
    if cache_key not in models:
        from ultralytics import YOLO
        models[cache_key] = YOLO(model_path)
        if device == "cuda" and cuda_available:
            models[cache_key].to("cuda")
    return models[cache_key]

def download_model(task, model_name):
    task_folder = TASK_FOLDERS.get(task)
    model_path = os.path.join("models", task_folder, model_name)
    if not os.path.exists(model_path):
        print(f"Downloading: {model_name}")
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        from ultralytics import YOLO
        YOLO(model_name)
        if os.path.exists(model_name):
            shutil.copy2(model_name, model_path)
            try:
                os.remove(model_name)
            except OSError:
                pass
    return model_path

def _parse_classes_param(classes):
    if classes:
        try:
            return [int(c.strip()) for c in classes.split(',') if c.strip()]
        except ValueError:
            return None
    return None

def _extract_pose_rows(results, image_name, frame_idx=None, time_sec=None):
    rows = []
    for r in results:
        if r.boxes is None or len(r.boxes) == 0:
            continue
        boxes = r.boxes
        keypoints = r.keypoints
        for person_idx in range(len(boxes)):
            box = boxes[person_idx]
            xyxy = box.xyxy[0].cpu().numpy()
            det_conf = float(box.conf[0].cpu()) if box.conf.numel() > 0 else 0.0
            row = [frame_idx if frame_idx is not None else 0, 
                   time_sec if time_sec is not None else 0.0,
                   person_idx + 1,
                   float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]),
                   round(det_conf, 4)]
            if keypoints is not None and len(keypoints) > person_idx:
                kpts = keypoints[person_idx]
                kpts_xy = kpts.xy[0].cpu().numpy()
                kpts_conf = kpts.conf[0].cpu().numpy() if kpts.conf is not None else np.ones(17)
                for kp_idx in range(min(len(kpts_xy), 17)):
                    row.extend([round(float(kpts_xy[kp_idx][0]), 4), round(float(kpts_xy[kp_idx][1]), 4)])
            else:
                for _ in range(17):
                    row.extend([0.0, 0.0])
            rows.append(row)
    return rows

def write_professional_excel(rows, excel_path):
    """Write pose data with professional formatting matching the sample"""
    import openpyxl
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    from openpyxl.utils import get_column_letter
    
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Video Pose Keypoints"
    
    groups = [
        ("帧信息", 0, 1, "E8D5F5"),
        ("基本信息", 2, 2, "D9E1F2"),
        ("边界框", 3, 6, "E2EFDA"),
        ("检测置信度", 7, 7, "FFF2CC"),
    ]
    kp_colors = ["FCE4D6", "DDEBF7"] * 9
    for i, kp_name in enumerate(COCO_KEYPOINT_NAMES):
        groups.append((kp_name, 8 + i*2, 9 + i*2, kp_colors[i]))
    
    header_font = Font(name="微软雅黑", size=11, bold=True, color="000000")
    header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin")
    )
    
    for group_name, start_col, end_col, color in groups:
        cell = ws.cell(row=1, column=start_col + 1)
        cell.value = group_name
        cell.font = header_font
        cell.fill = PatternFill(start_color=color, end_color=color, fill_type="solid")
        cell.alignment = header_alignment
        cell.border = thin_border
        if start_col != end_col:
            ws.merge_cells(start_row=1, start_column=start_col+1, end_row=1, end_column=end_col+1)
    
    sub_headers = ["帧序号", "时间 (s)", "人物ID", 
                   "x1 (px)", "y1 (px)", "x2 (px)", "y2 (px)", "置信度"]
    for kp_name in COCO_KEYPOINT_NAMES:
        sub_headers.extend([f"{kp_name}_x", f"{kp_name}_y"])
    
    for col_idx, header in enumerate(sub_headers):
        cell = ws.cell(row=2, column=col_idx + 1)
        cell.value = header
        cell.font = Font(name="微软雅黑", size=10)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = thin_border
        if col_idx in [0, 1, 2, 7]:
            cell.fill = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
    
    for row_idx, row_data in enumerate(rows):
        for col_idx, value in enumerate(row_data):
            cell = ws.cell(row=row_idx + 3, column=col_idx + 1)
            cell.value = round(float(value), 4) if isinstance(value, float) else int(value)
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = thin_border
    
    ws.row_dimensions[1].height = 22
    ws.row_dimensions[2].height = 20
    ws.freeze_panes = "A3"
    
    col_widths = [10, 12, 10, 12, 12, 12, 12, 10]
    for i, kp_name in enumerate(COCO_KEYPOINT_NAMES):
        col_widths.extend([11, 11])
    
    for i, width in enumerate(col_widths):
        ws.column_dimensions[get_column_letter(i + 1)].width = width
    
    # Add second sheet with keypoint descriptions
    ws2 = wb.create_sheet("关键点说明")
    kp_groups = [
        ("头部", ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]),
        ("上肢", ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"]),
        ("下肢", ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]),
    ]
    ws2.cell(row=1, column=1, value="分组").font = Font(bold=True)
    ws2.cell(row=1, column=2, value="关键点名称").font = Font(bold=True)
    for row_idx, (group_name, kps) in enumerate(kp_groups, start=2):
        ws2.cell(row=row_idx, column=1, value=group_name)
        ws2.cell(row=row_idx, column=2, value=", ".join(kps))
    
    wb.save(excel_path)

def process_image_with_output(image_bytes, task, model_name, device, conf, iou, max_det, classes="", augment=False):
    """Process single image and return result"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = os.path.splitext(image_bytes.name)[0]
    output_img_path = os.path.join("exports", f"{base_name}_result_{timestamp}.jpg")
    
    image = cv2.imdecode(np.frombuffer(image_bytes.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    parsed_classes = _parse_classes_param(classes)
    model = get_model(task, model_name, device)
    results = model(image, device=device, conf=conf, iou=iou, max_det=max_det,
                   classes=parsed_classes, augment=augment)
    
    excel_path = None
    if task in ["检测", "分割", "姿态", "OBB"]:
        for r in results:
            r.names = {k: translate_label(v) for k, v in r.names.items()}
        plot_result = results[0].plot()
        if isinstance(plot_result, torch.Tensor):
            plot_result = plot_result.cpu().numpy()
        result_rgb = cv2.cvtColor(plot_result, cv2.COLOR_BGR2RGB)
        cv2.imwrite(output_img_path, cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR))
        
        if task == "姿态":
            rows = _extract_pose_rows(results, image_bytes.name)
            if rows:
                excel_path = os.path.join("exports", f"pose_{base_name}_{timestamp}.xlsx")
                write_professional_excel(rows, excel_path)
        
        return result_rgb, output_img_path, excel_path, None
    elif task == "分类":
        names = results[0].names
        probs = results[0].probs.data.tolist()
        json_result = {translate_label(names[i]): round(probs[i], 4) for i in range(len(names))}
        return None, None, None, json_result

def process_video_simple(video_bytes, task, model_name, device, conf, iou, max_det):
    """
    Process video and save output - simplified version that works reliably.
    Uses FFmpeg for proper H.264 encoding.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = os.path.splitext(video_bytes.name)[0]
    
    # Create temp directory
    temp_dir = tempfile.mkdtemp()
    temp_input = os.path.join(temp_dir, "input.mp4")
    temp_output_raw = os.path.join(temp_dir, "raw_output.mp4")
    
    # Save input video
    with open(temp_input, 'wb') as f:
        f.write(video_bytes.getvalue())
    
    # Get video info
    cap = cv2.VideoCapture(temp_input)
    if not cap.isOpened():
        shutil.rmtree(temp_dir)
        return None, None, "Cannot open video file"
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = round(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    if fps <= 0:
        fps = 30
    
    model = get_model(task, model_name, device)
    
    # Process video frame by frame
    all_pose_rows = []
    processed_frames = 0
    frame_count = 0
    
    # Use FFmpeg to read and write video
    ffmpeg_path = os.path.join(os.getcwd(), "FFmpeg", "bin", "ffmpeg.exe")
    
    # Try using YOLO's built-in video processing with overwrite
    output_video_path = os.path.join("exports", f"video_{base_name}_result_{timestamp}.mp4")
    
    # Use VideoCapture in a loop
    cap = cv2.VideoCapture(temp_input)
    
    # Use H.264 compatible codec
    fourcc = cv2.VideoWriter_fourcc(*'H264')
    out = cv2.VideoWriter(temp_output_raw, fourcc, fps, (width, height))
    
    if not out.isOpened():
        # Fallback to mp4v
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(temp_output_raw, fourcc, fps, (width, height))
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run inference
        results = model(frame, device=device, conf=conf, iou=iou, max_det=max_det)
        
        if task in ["检测", "分割", "姿态", "OBB"]:
            for r in results:
                r.names = {k: translate_label(v) for k, v in r.names.items()}
            annotated = results[0].plot()
            
            if task == "姿态":
                frame_count += 1
                time_sec = frame_count / fps if fps > 0 else 0
                rows = _extract_pose_rows(results, video_bytes.name, frame_count, round(time_sec, 4))
                all_pose_rows.extend(rows)
        else:
            annotated = frame
        
        out.write(annotated)
        processed_frames += 1
    
    cap.release()
    out.release()
    
    # Convert with FFmpeg for proper H.264 encoding (better browser compatibility)
    if os.path.exists(ffmpeg_path):
        try:
            # Copy audio from original video if exists
            subprocess.run([
                ffmpeg_path, "-y", "-i", temp_output_raw, "-i", temp_input,
                "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-map", "0:v:0", "-map", "1:a:0?",
                "-movflags", "+faststart",
                output_video_path
            ], check=True, capture_output=True)
            print(f"[OK] FFmpeg conversion done: {output_video_path}")
        except subprocess.CalledProcessError as e:
            print(f"[WARN] FFmpeg failed: {e.stderr.decode() if e.stderr else e}")
            # Fallback: just rename
            shutil.copy2(temp_output_raw, output_video_path)
    else:
        shutil.copy2(temp_output_raw, output_video_path)
    
    # Export pose data
    excel_path = None
    if task == "姿态" and all_pose_rows:
        excel_path = os.path.join("exports", f"video_pose_{base_name}_{timestamp}.xlsx")
        write_professional_excel(all_pose_rows, excel_path)
    
    # Cleanup
    shutil.rmtree(temp_dir)
    
    return output_video_path, excel_path, None

# ============ Streamlit UI ============
st.set_page_config(page_title="YOLOv11 WebUI", page_icon="🚀", layout="wide")

st.markdown("# YOLOv11 WebUI - Streamlit Edition v2.1")
st.markdown("**图像/视频预览 | 结果自动保存到 exports 文件夹 | 专业级 Excel 导出**")

# Sidebar
st.sidebar.title("Settings")
device_options = ["cuda", "cpu"] if cuda_available else ["cpu"]
device = st.sidebar.selectbox("Device", device_options, index=0 if cuda_available else 0)

# Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Image Inference", "🎬 Video Inference", "🏋️ Training", 
    "✅ Validation", "📦 Export", "📥 Pose Data Export"
])

# ============ Image Inference Tab ============
with tab1:
    st.header("Image Inference")
    col1, col2 = st.columns([1, 1])
    
    with col1:
        pred_task = st.selectbox("Task", ["检测", "分割", "姿态", "分类", "OBB"], key="img_task")
        pred_models = get_available_models(pred_task)
        pred_model = st.selectbox("Model", pred_models, key="img_model")
        image_file = st.file_uploader("Upload Image", type=['jpg', 'jpeg', 'png', 'bmp'], key="img_upload")
        
        with st.expander("Advanced Options"):
            pred_conf = st.slider("Confidence", 0.1, 1.0, 0.25, key="img_conf")
            pred_iou = st.slider("IOU", 0.1, 1.0, 0.7, key="img_iou")
            pred_max_det = st.number_input("Max Det", value=300, min_value=1, key="img_max")
            pred_augment = st.checkbox("TTA", value=False, key="img_aug")
    
    with col2:
        if image_file is not None:
            st.markdown("**Input Preview:**")
            st.image(image_file, channels="RGB", use_container_width=True)
    
    if image_file is not None:
        if st.button("🚀 Run Inference", type="primary", key="img_run"):
            with st.spinner("Processing..."):
                try:
                    result_img, output_path, excel_path, json_result = process_image_with_output(
                        image_file, pred_task, pred_model, device,
                        pred_conf, pred_iou, pred_max_det, "", pred_augment
                    )
                    
                    if result_img is not None:
                        st.success(f"✅ Done! Output saved to: `{output_path}`")
                        
                        col3, col4 = st.columns([1, 1])
                        with col3:
                            st.markdown("**Result Preview:**")
                            st.image(result_img, channels="RGB", use_container_width=True)
                        
                        with col4:
                            st.markdown("**Result Actions:**")
                            with open(output_path, 'rb') as f:
                                st.download_button("📷 Download Result Image", f, 
                                                  file_name=os.path.basename(output_path),
                                                  mime="image/jpeg")
                            
                            if excel_path and os.path.exists(excel_path):
                                with open(excel_path, 'rb') as f:
                                    st.download_button("📊 Download Pose Data (Excel)", f,
                                                      file_name=os.path.basename(excel_path),
                                                      mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
                    
                    elif json_result is not None:
                        st.json(json_result)
                        
                except Exception as e:
                    st.error(f"Error: {str(e)}")

# ============ Video Inference Tab ============
with tab2:
    st.header("Video Inference")
    col1, col2 = st.columns([1, 1])
    
    with col1:
        video_task = st.selectbox("Task", ["检测", "分割", "姿态", "OBB"], key="vid_task")
        video_models = get_available_models(video_task)
        video_model = st.selectbox("Model", video_models, key="vid_model")
        video_file = st.file_uploader("Upload Video", type=['mp4', 'avi', 'mov', 'mkv'], key="vid_upload")
        
        with st.expander("Advanced Options"):
            video_conf = st.slider("Confidence", 0.1, 1.0, 0.25, key="vid_conf")
            video_iou = st.slider("IOU", 0.1, 1.0, 0.7, key="vid_iou")
            video_max_det = st.number_input("Max Det", value=300, min_value=1, key="vid_max")
    
    with col2:
        if video_file is not None:
            st.markdown("**Input Preview:**")
            st.video(video_file)
    
    if video_file is not None:
        if st.button("🎬 Run Video Inference", type="primary", key="vid_run"):
            # Create placeholder for results
            result_placeholder = st.empty()
            
            with st.spinner("Processing video... This may take a minutes."):
                try:
                    output_video, excel_path, error = process_video_simple(
                        video_file, video_task, video_model, device,
                        video_conf, video_iou, video_max_det
                    )
                    
                    if error:
                        st.error(error)
                    elif output_video and os.path.exists(output_video):
                        result_placeholder.success(f"✅ Done! Output saved to: `{output_video}`")
                        
                        st.markdown("**Result Preview:**")
                        st.video(output_video)
                        
                        col3, col4 = st.columns([1, 1])
                        with col3:
                            with open(output_video, 'rb') as f:
                                st.download_button("📥 Download Result Video", f,
                                                  file_name=os.path.basename(output_video),
                                                  mime="video/mp4")
                        
                        if excel_path and os.path.exists(excel_path):
                            with col4:
                                with open(excel_path, 'rb') as f:
                                    st.download_button("📊 Download Pose Data (Excel)", f,
                                                      file_name=os.path.basename(excel_path),
                                                      mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
                    else:
                        st.error("Failed to generate output video")
                        
                except Exception as e:
                    st.error(f"Error: {str(e)}")

# ============ Training Tab ============
with tab3:
    st.header("Model Training")
    col1, col2 = st.columns(2)
    
    with col1:
        train_task = st.selectbox("Task", ["检测", "分割", "姿态", "分类", "OBB"], key="tr_task")
        train_models = get_available_models(train_task)
        train_model = st.selectbox("Model", train_models, key="tr_model")
        data_path = st.text_input("Dataset Path", "my_dataset", key="tr_data")
        epochs = st.number_input("Epochs", value=100, min_value=1, key="tr_epochs")
        batch_size = st.number_input("Batch Size", value=16, min_value=1, key="tr_batch")
        imgsz = st.number_input("Image Size", value=640, key="tr_imgsz")
        
    with col2:
        with st.expander("Advanced"):
            amp = st.checkbox("AMP", value=True, key="tr_amp")
            augment = st.checkbox("Augmentation", value=True, key="tr_aug")
            mosaic = st.slider("Mosaic", 0.0, 1.0, 1.0, key="tr_mosaic")
            patience = st.number_input("Patience", value=50, min_value=0, key="tr_patience")
            optimizer = st.selectbox("Optimizer", ["SGD", "Adam", "AdamW"], key="tr_opt")
    
    if st.button("🏋️ Start Training", type="primary", key="tr_run"):
        with st.spinner("Training..."):
            try:
                from sklearn.model_selection import train_test_split
                import yaml
                
                images_dir = os.path.join(data_path, 'images')
                labels_dir = os.path.join(data_path, 'labels')
                
                if os.path.exists(images_dir):
                    all_images = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
                    if all_images:
                        train_images, val_test_images = train_test_split(all_images, test_size=0.4, random_state=42)
                        val_images, test_images = train_test_split(val_test_images, test_size=0.5, random_state=42)
                        
                        for split in ['train', 'val', 'test']:
                            os.makedirs(os.path.join(data_path, 'images', split), exist_ok=True)
                            os.makedirs(os.path.join(data_path, 'labels', split), exist_ok=True)
                        
                        for split, image_list in [('train', train_images), ('val', val_images), ('test', test_images)]:
                            for img in image_list:
                                shutil.copy2(os.path.join(images_dir, img), os.path.join(data_path, 'images', split, img))
                                label = img.rsplit('.', 1)[0] + '.txt'
                                if os.path.exists(os.path.join(labels_dir, label)):
                                    shutil.copy2(os.path.join(labels_dir, label), os.path.join(data_path, 'labels', split, label))
                        
                        yaml_path = os.path.join(data_path, 'dataset.yaml')
                        with open(yaml_path, 'w', encoding='utf-8') as f:
                            yaml.dump({'path': os.path.abspath(data_path), 'train': 'images/train',
                                      'val': 'images/val', 'nc': 1, 'names': {0: 'object'}}, f)
                        
                        model = get_model(train_task, train_model, device)
                        torch.cuda.empty_cache()
                        
                        results = model.train(data=yaml_path, epochs=int(epochs), device=device,
                                            batch=int(batch_size), imgsz=int(imgsz), patience=int(patience),
                                            optimizer=optimizer, cache=True, amp=amp, augment=augment,
                                            mosaic=float(mosaic))
                        
                        st.success(f"Training complete! Saved to: {results.save_dir}")
                else:
                    st.error(f"Dataset path not found: {images_dir}")
            except Exception as e:
                st.error(f"Training error: {str(e)}")

# ============ Validation Tab ============
with tab4:
    st.header("Model Validation")
    col1, col2 = st.columns(2)
    
    with col1:
        val_task = st.selectbox("Task", ["检测", "分割", "姿态", "分类", "OBB"], key="val_task")
        val_models = get_available_models(val_task)
        val_model = st.selectbox("Model", val_models, key="val_model")
        val_data = st.text_input("Data YAML Path", key="val_data")
        
    with col2:
        with st.expander("Options"):
            val_batch = st.number_input("Batch", value=32, min_value=1, key="val_batch")
            val_imgsz = st.number_input("Size", value=640, key="val_imgsz")
            val_conf = st.slider("Confidence", 0.1, 1.0, 0.25, key="val_conf")
            val_plots = st.checkbox("Plots", value=True, key="val_plots")
    
    if st.button("✅ Validate", type="primary", key="val_run"):
        with st.spinner("Validating..."):
            try:
                model = get_model(val_task, val_model, device)
                torch.cuda.empty_cache()
                results = model.val(data=val_data if val_data else None, device=device,
                                   batch=int(val_batch), imgsz=int(val_imgsz), conf=val_conf,
                                   plots=val_plots)
                st.success("Validation complete!")
                st.json({"mAP50": round(float(results.box.map50), 4) if hasattr(results, 'box') else 0,
                        "mAP50-95": round(float(results.box.map), 4) if hasattr(results, 'box') else 0})
            except Exception as e:
                st.error(f"Validation error: {str(e)}")

# ============ Export Tab ============
with tab5:
    st.header("Model Export")
    col1, col2 = st.columns(2)
    
    with col1:
        exp_task = st.selectbox("Task", ["检测", "分割", "姿态", "分类", "OBB"], key="exp_task")
        exp_models = get_available_models(exp_task)
        exp_model = st.selectbox("Model", exp_models, key="exp_model")
        exp_format = st.selectbox("Format", ["onnx", "torchscript", "openvino", "tensorflow"], key="exp_format")
    
    if st.button("📦 Export Model", type="primary", key="exp_run"):
        with st.spinner("Exporting..."):
            try:
                model = get_model(exp_task, exp_model, device)
                torch.cuda.empty_cache()
                export_path = model.export(format=exp_format)
                st.success(f"Export complete: {export_path}")
                
                if os.path.exists(export_path):
                    with open(export_path, 'rb') as f:
                        st.download_button("📥 Download Exported Model", f,
                                          file_name=os.path.basename(export_path))
            except Exception as e:
                st.error(f"Export error: {str(e)}")

# ============ Pose Data Export Tab ============
with tab6:
    st.header("Pose Data Export")
    st.markdown("Upload video with pose model to extract keypoint data to Excel")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        pose_video = st.file_uploader("Upload Video", type=['mp4', 'avi', 'mov', 'mkv'], key="pose_video")
        pose_model = st.selectbox("Model", get_available_models("姿态"), key="pose_model")
        pose_conf = st.slider("Confidence", 0.1, 1.0, 0.25, key="pose_conf")
        
    with col2:
        if pose_video is not None:
            st.video(pose_video)
    
    if pose_video is not None:
        if st.button("📥 Export Pose Data", type="primary", key="pose_run"):
            with st.spinner("Extracting pose data..."):
                try:
                    output_video, excel_path, error = process_video_simple(
                        pose_video, "姿态", pose_model, device, pose_conf, 0.7, 300
                    )
                    
                    if error:
                        st.error(error)
                    elif excel_path and os.path.exists(excel_path):
                        st.success(f"✅ Pose data saved to: `{excel_path}`")
                        
                        with open(excel_path, 'rb') as f:
                            st.download_button("📊 Download Excel", f,
                                              file_name=os.path.basename(excel_path),
                                              mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
                    else:
                        st.warning("No pose data extracted (no people detected)")
                        
                except Exception as e:
                    st.error(f"Error: {str(e)}")

# Footer
st.markdown("---")
st.markdown("Built with Streamlit + Ultralytics YOLO11")
