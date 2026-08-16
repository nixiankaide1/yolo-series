"""CUDA diagnostic script for YOLO26 1.0"""
print("[2] PyTorch + CUDA status:")
try:
    import torch
    print("  PyTorch :", torch.__version__)
    avail = torch.cuda.is_available()
    print("  CUDA    :", avail)
    if avail:
        print("  GPU     :", torch.cuda.get_device_name(0))
        vram = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
        print("  VRAM    :", vram, "GB")
    else:
        print("  GPU     : N/A (CUDA not available)")
        print("  [HINT]  Make sure PyTorch was installed with --index-url https://download.pytorch.org/whl/cu124")
except ImportError:
    print("  [ERROR] PyTorch not installed. Run [Install_Dependencies.bat] first.")

print()
print("[3] ultralytics version:")
try:
    import ultralytics
    print(" ", ultralytics.__version__)
except ImportError:
    print("  [ERROR] ultralytics not installed.")

print()
print("[4] Gradio version:")
try:
    import gradio
    print(" ", gradio.__version__)
except ImportError:
    print("  [ERROR] gradio not installed.")

print()
print("[5] OpenCV version:")
try:
    import cv2
    print(" ", cv2.__version__)
except ImportError:
    print("  [ERROR] opencv-python not installed.")
