import sys
print("Python:", sys.version)

try:
    import gradio
    print("Gradio:", gradio.__version__)
except ImportError:
    print("Gradio: NOT INSTALLED")

try:
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
except ImportError:
    print("PyTorch: NOT INSTALLED")

try:
    import ultralytics
    print("ultralytics:", ultralytics.__version__)
except ImportError:
    print("ultralytics: NOT INSTALLED")

try:
    import cv2
    print("OpenCV:", cv2.__version__)
except ImportError:
    print("OpenCV: NOT INSTALLED")
