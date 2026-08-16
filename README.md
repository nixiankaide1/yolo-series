# YOLO26 1.0 — 视觉识别 + 运动生物力学分析工作台

基于 **YOLO26 系列模型** 构建的本地视觉识别 Web 应用，支持：
检测 · 实例分割 · 姿态估计 · 图像分类 · 旋转框 OBB · 运动生物力学分析

---

## 快速开始

### 1. 安装依赖

双击运行 `安装依赖.bat`，或手动执行：

```bash
cd "E:\YOLO26 1.0"
pip install -r requirements.txt

# GPU 加速（RTX 4060，CUDA 12.x）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 安装本地 YOLO26 支持的 ultralytics
pip install "E:\YOLO26model" --no-deps
```

### 2. 启动应用

双击 `启动应用.bat`，或执行：

```bash
python app.py
```

浏览器访问：http://127.0.0.1:7861

---

## 项目结构

```
YOLO26 1.0/
├── app.py                   # WebUI 主入口（仅做 UI 装配）
├── config.py                # 全局配置中心（路径/超参/模型列表/平滑参数）
├── requirements.txt         # 依赖清单
│
├── inference/               # 推理引擎
│   ├── model_manager.py     # 模型缓存 + 设备管理 + FP16 + ONNX
│   ├── predictor.py         # 推理逻辑 + 结果结构化 + 主体选择
│   └── __init__.py
│
├── biomechanics/            # 生物力学计算引擎（纯 NumPy）
│   ├── skeleton.py          # 骨架拓扑 + 关节定义
│   ├── anthropometry.py     # Dempster(1955) 人体段参数
│   ├── angles.py            # 14 个关节角度计算
│   ├── com.py               # 段法质心估算
│   ├── kinematics.py        # 角速度/角加速度（中心差分）
│   ├── smoothing.py         # Butterworth 低通滤波
│   └── __init__.py
│
├── visualization/           # 可视化
│   ├── skeleton_viz.py      # 骨架叠加 + 角度弧线 + COM 标注
│   └── time_series.py       # matplotlib 时序图 + 统计摘要
│
├── export/                  # 数据导出
│   ├── excel_writer.py      # 6-Sheet 格式化 Excel
│   ├── csv_writer.py        # CSV ZIP 导出
│   └── __init__.py
│
├── training/                # 训练流水线
│   ├── dataset_utils.py     # 数据集检查 / 分割 / yaml 生成
│   ├── trainer.py           # 训练 + 验证封装
│   └── __init__.py
│
├── utils/                   # 工具集
│   ├── excel_exporter.py    # 关键点 → Excel（彩色双层表头）
│   ├── pose_extractor.py    # InferenceResult → 扁平 dict 记录
│   ├── translations.py      # COCO 关键点中文翻译表
│   ├── video_processor.py   # 视频 I/O + FFmpeg H.264 重编码 + 进度回调
│   └── __init__.py
│
├── models/                  # 模型权重（按任务类型分子目录）
├── exports/                 # 推理导出结果（Excel / 标注视频）
├── my_dataset/              # 默认数据集目录
├── runs/                    # 训练日志与结果
└── FFmpeg/bin/ffmpeg.exe    # 视频重编码
```

---

## 模块职责说明

| 模块 | 职责 | 对外接口 |
|------|------|----------|
| `config.py` | 全局配置中心，所有路径/超参/模型列表的唯一来源 | 常量直接 import |
| `ModelManager` | 模型缓存单例，避免重复加载；统一设备管理 | `mgr.get(task, name, device)` |
| `Predictor` | 无状态推理器，返回 `InferenceResult` 数据类 | `predictor.infer_image(...)` |
| `Trainer` | 训练/验证封装，透传 kwargs 给 ultralytics | `trainer.train(...)` |
| `DatasetUtils` | 数据集检查/分割/yaml，幂等操作 | `ds.check() / split() / create_yaml()` |
| `ExcelExporter` | 关键点 → 格式化 Excel，图片/视频两种模式 | `exporter.export_image/video(...)` |
| `PoseExtractor` | InferenceResult → dict 记录，为 ExcelExporter 准备数据 | `extractor.extract_image/video_frame(...)` |
| `VideoProcessor` | 视频逐帧处理 + FFmpeg 重编码，回调注入推理逻辑 | `vp.process(path, callback, out)` |
| `compute_all_angles` | 14 个关节角度 + 躯干倾角 + 颈部角度 | `angles_data = compute_all_angles(kp_xy, kp_conf)` |
| `compute_center_of_mass` | Dempster 段法全身质心估算 | `com_data = compute_center_of_mass(kp_xy)` |
| `compute_joint_angular_kinematics` | 角速度/角加速度（中心差分 + NaN 插值） | `ang_kin = compute_joint_angular_kinematics(angles, fps)` |
| `smooth_keypoints` | Butterworth 低通滤波关键点轨迹平滑 | `smooth_keypoints(kp_list, fps, cutoff)` |
| `draw_biomechanics_overlay` | 骨架连线 + 角度弧线 + COM 标注 | `overlay = draw_biomechanics_overlay(img, kp_xy, kp_conf)` |
| `generate_angle_time_series` | 上肢/下肢/躯干角度时序图 | `fig = generate_angle_time_series(kin, fps, "upper")` |
| `generate_com_trajectory` | 质心轨迹散点图 | `fig = generate_com_trajectory(com_positions)` |
| `write_biomechanics_excel` | 6-Sheet 格式化 Excel 导出 | `path = write_biomechanics_excel(kp, a, c, k, s, prefix)` |
| `write_biomechanics_csv` | 多 CSV 打包 ZIP 导出 | `path = write_biomechanics_csv(kp, a, c, k, s, prefix)` |

---

## 与 YOLO26model 的关系

`ModelManager` 会优先在 `E:/YOLO26model/models/<task>/` 中查找权重文件，
找到后自动复制到本项目 `models/` 目录统一管理，无需手动拷贝。

---

## 功能标签页

| 标签页 | 功能 |
|--------|------|
| 🔍 预测 | 单张图片推理，支持所有任务类型，可选 FP16 |
| 🎬 视频推理 | 视频逐帧推理 + 可选姿态 Excel 导出，可选 FP16 |
| 🦴 姿态分析 | 运动生物力学分析 — 单帧(骨架+角度+COM) · 批量(图库+对照表) · 视频(时序图+COM轨迹+统计+导出) |
| 🏋️ 训练 | 完整训练流水线，含数据分割与高级参数 |
| ✅ 验证 | 模型指标验证 |
| 📦 模型导出 | ONNX / OpenVINO / TensorRT 等格式导出 |

---

## 开发规范

### 代码提交前检查清单

- [ ] 函数均有**类型注解**（`def foo(x: int) -> str:`）
- [ ] 函数均有 **docstring**（至少说明参数和返回值）
- [ ] 没有**裸魔法数字**（应提取到 `config.py`）
- [ ] 推理循环中已设置 `verbose=False`
- [ ] 视频/摄像头资源已在 `finally` 中释放
- [ ] 置信度计算有除零保护（`+ 1e-8`）

### 新增任务类型

1. 在 `config.py` 的 `TASK_FOLDERS` 和 `ONLINE_MODELS` 中各增加一行
2. 在 `training/trainer.py` 的 `_METRIC_KEYS` 和 `_VAL_METRIC_KEYS` 中增加对应 key

### 性能调优参考（RTX 4060 Laptop）

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| IMGSZ | 640 | 精度/速度最佳平衡 |
| HALF | True（批量/导出时）| FP16 可提速约 30% |
| MAX_DET | 按场景设置 | 减小可提高 FPS |
| BATCH | 8-16（训练）| 显存 8GB 可跑 16 |

---

## 版本信息

- **v1.0**：基于 YOLO26 模型，模块化架构 + 运动生物力学分析
- 生物力学引擎移植自 YOLOV11 1.4（同一团队前序工作）
- 新增：关节角度计算、质心估算、运动学参数、Butterworth 平滑滤波
- 新增：6-Sheet 生物力学 Excel 导出、CSV-ZIP 导出
- 新增：时序图可视化（上肢/下肢/躯干角度 + COM 轨迹）
