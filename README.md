# YOLOv11 Real-time Object Detection

Real-time object detection desktop application with PyQt5 GUI, powered by Ultralytics YOLOv11.

## Features

- **Real-time inference** — camera, screen capture, and process window capture
- **Multi-task models** — detection, segmentation, pose estimation, classification, OBB
- **Object tracking** — Hungarian algorithm + Kalman filtering
- **Biomechanics analysis** — joint angles, range of motion, angular velocity, center of mass (pose models)
- **Object counting** — user-defined counting line with direction tracking
- **Data export** — multi-sheet Excel with trajectories, keypoints, and biomechanics
- **Video recording** — FFmpeg H.264 encoding with browser-compatible output
- **FP16 acceleration** — automatic half-precision on NVIDIA GPUs

## Requirements

- [Pixi](https://pixi.sh/) package manager
- Python 3.11+
- NVIDIA GPU (optional, for accelerated inference)

## Installation

```bash
pixi install
```

## Usage

```bash
# Option 1: using pixi
pixi run start

# Option 2: using start.bat (Windows)
start.bat

# Option 3: direct
python app.py
```

### Workflow

1. Select a model from the dropdown (or load a local `.pt` file)
2. Choose input source: camera, image/video file, screen region, or process window
3. Click "Start" to begin inference
4. Enable tracking, biomechanics, or counting line as needed
5. Export statistics or detailed data when done

### Benchmark

```bash
python benchmark.py --device cuda --models yolo11n yolo11s
```

## License

Based on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) — AGPL-3.0 License.
