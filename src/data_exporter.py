"""
data_exporter.py — 增强型数据导出模块
支持：帧级轨迹 / 关键点坐标 / 运动学指标的多 Sheet Excel 导出
格式与 YOLO26 项目一致：双行表头 + 颜色分组
依赖: pandas, openpyxl
"""

import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)

# ===================== 颜色分组配置 =====================
HEADER_COLOR = {
    "frame_info":   ("E8D5F5", "000000"),
    "detection":   ("D9E1F2", "000000"),
    "bbox":        ("E2EFDA", "000000"),
    "confidence":  ("FFF2CC", "000000"),
    "keypoint":    ("FCE4D6", "000000"),
    "keypoint2":   ("DDEBF7", "000000"),
    "biomech":    ("F4CCCC", "000000"),
}


# ===================== 写入辅助 =====================

def _col_letter(n: int) -> str:
    """数字列号转 Excel 字母 (0→A, 1→B, ...)"""
    s = ""
    while n >= 0:
        s = chr(n % 26 + ord('A')) + s
        n = n // 26 - 1
        if n < 0:
            break
    return s


def _apply_header_color(ws, start_col: int, end_col: int,
                       row_start: int, row_end: int, group: str):
    """对 Excel 指定区域应用颜色"""
    try:
        from openpyxl.styles import PatternFill, Font, Alignment
        bg, fg = HEADER_COLOR.get(group, ("FFFFFF", "000000"))
        fill = PatternFill(fill_type="solid",
                         start_color=bg, end_color=bg)
        font = Font(color=fg, bold=True, size=10)
        align = Alignment(horizontal="center", vertical="center")
        for r in range(row_start, row_end + 1):
            for c in range(start_col, end_col + 1):
                cell = ws.cell(row=r, column=c + 1)
                cell.fill = fill
                cell.font = font
                cell.alignment = align
    except Exception as e:
        logger.warning(f"apply_color failed: {e}")


# ===================== 各 Sheet 写入 =====================

def write_trajectory_sheet(ws, data: List[Dict]):
    """写入帧级轨迹数据"""
    if not data:
        return
    df = pd.DataFrame(data)
    # 双行表头
    row1 = ["image_name", "frame_num", "time_sec", "track_id",
            "cx", "cy", "w", "h", "class", "conf"]
    row2 = ["", "", "", "",
            "center_x", "center_y", "width", "height", "name", "confidence"]

    for i, h in enumerate(row1):
        ws.cell(row=1, column=i + 1, value=h)
    for i, h in enumerate(row2):
        ws.cell(row=2, column=i + 1, value=h)

    _apply_header_color(ws, 0, 3, 1, 2, "frame_info")
    _apply_header_color(ws, 4, 5, 1, 2, "bbox")
    _apply_header_color(ws, 6, 9, 1, 2, "detection")

    for ri, row in enumerate(data, 3):
        for ci, key in enumerate(row1):
            ws.cell(row=ri, column=ci + 1, value=row.get(key))


def write_keypoint_sheet(ws, data: List[Dict]):
    """写入关键点坐标数据（COCO 17）"""
    if not data:
        return
    # 动态构建表头
    row1 = ["image_name", "frame_num", "person_id"]
    row2 = ["", "", ""]
    for i in range(17):
        row1.extend([f"KP{i}"] * 3)
        row2.extend([f"{i}_x", f"{i}_y", f"{i}_conf"])

    for i, h in enumerate(row1):
        ws.cell(row=1, column=i + 1, value=h)
    for i, h in enumerate(row2):
        ws.cell(row=2, column=i + 1, value=h)

    _apply_header_color(ws, 0, 2, 1, 2, "frame_info")
    n_kp = 17
    for g in range(n_kp):
        c0 = 3 + g * 3
        grp = "keypoint" if g % 2 == 0 else "keypoint2"
        _apply_header_color(ws, c0, c0 + 2, 1, 2, grp)

    for ri, row in enumerate(data, 3):
        for ci, key in enumerate(row1):
            ws.cell(row=ri, column=ci + 1, value=row.get(key))


def write_biomechanics_sheet(ws, data: List[Dict]):
    """写入运动学指标"""
    if not data:
        return
    row1 = ["frame_id", "timestamp", "person_id"] + \
           ["left_elbow", "right_elbow", "left_shoulder",
            "right_shoulder", "left_hip", "right_hip",
            "left_knee", "right_knee"]
    row2 = ["", "", ""] + ["angle (deg)"] * 8

    for i, h in enumerate(row1):
        ws.cell(row=1, column=i + 1, value=h)
    for i, h in enumerate(row2):
        ws.cell(row=2, column=i + 1, value=h)

    _apply_header_color(ws, 0, 2, 1, 2, "frame_info")
    _apply_header_color(ws, 3, 10, 1, 2, "biomech")

    for ri, row in enumerate(data, 3):
        for ci, key in enumerate(row1):
            ws.cell(row=ri, column=ci + 1, value=row.get(key))


# ===================== 主入口 =====================

def export_all(output_path: str,
              trajectory_data: List[Dict],
              keypoint_data: List[Dict],
              biomechanics_data: List[Dict],
              class_counts: Optional[Dict] = None,
              summary_info: Optional[Dict] = None) -> str:
    """
    一站式导出所有数据到多 Sheet Excel。
    Returns: 实际输出路径
    """
    try:
        from openpyxl import Workbook
        wb = Workbook()
    except ImportError:
        logger.error("openpyxl not available, falling back to CSV")
        return _fallback_csv(output_path, trajectory_data,
                           keypoint_data, biomechanics_data)

    # Sheet 1: Summary
    ws = wb.active
    ws.title = "Summary"
    _write_summary(ws, class_counts, summary_info)

    # Sheet 2: Trajectory
    if trajectory_data:
        ws2 = wb.create_sheet("Trajectory")
        write_trajectory_sheet(ws2, trajectory_data)

    # Sheet 3: Keypoints
    if keypoint_data:
        ws3 = wb.create_sheet("Keypoints")
        write_keypoint_sheet(ws3, keypoint_data)

    # Sheet 4: Biomechanics
    if biomechanics_data:
        ws4 = wb.create_sheet("Biomechanics")
        write_biomechanics_sheet(ws4, biomechanics_data)

    wb.save(output_path)
    logger.info(f"Exported to {output_path}")
    return output_path


def _write_summary(ws, class_counts, summary_info):
    r = 1
    ws.cell(row=r, column=1,
           value="YOLOv11 数据分析报告  "
                f"{datetime.now():%Y-%m-%d %H:%M:%S}")
    r += 2

    if summary_info:
        for k, v in summary_info.items():
            r += 1
            ws.cell(row=r, column=1, value=k)
            ws.cell(row=r, column=2, value=str(v))

    r += 2
    if class_counts:
        ws.cell(row=r, column=1, value="类别")
        ws.cell(row=r, column=2, value="计数")
        for cls, cnt in class_counts.items():
            r += 1
            ws.cell(row=r, column=1, value=cls)
            ws.cell(row=r, column=2, value=cnt)


def _fallback_csv(base_path, traj, kps, bio) -> str:
    """openpyxl 不可用时的 CSV 回退"""
    if traj:
        pd.DataFrame(traj).to_csv(
            base_path.replace(".xlsx", "_traj.csv"),
            index=False, encoding="utf-8-sig")
    if kps:
        pd.DataFrame(kps).to_csv(
            base_path.replace(".xlsx", "_kp.csv"),
            index=False, encoding="utf-8-sig")
    if bio:
        pd.DataFrame(bio).to_csv(
            base_path.replace(".xlsx", "_bio.csv"),
            index=False, encoding="utf-8-sig")
    return base_path.replace(".xlsx", ".csv")


if __name__ == "__main__":
    print("=== Data Exporter Self-Test ===")
    traj = [{"image_name": "test.jpg", "frame_num": i,
              "time_sec": round(i / 30, 3), "track_id": 0,
              "cx": 100 + i, "cy": 200, "w": 50, "h": 80,
              "class": "person", "conf": 0.85}
             for i in range(5)]

    bio = [{"frame_id": i, "timestamp": round(i / 30, 3),
            "person_id": 0, "left_knee": 140 - i * 0.5,
            "right_knee": 138 - i * 0.3}
           for i in range(5)]

    result = export_all("test_export.xlsx",
                       trajectory_data=traj,
                       keypoint_data=[],
                       biomechanics_data=bio,
                       class_counts={"person": 5},
                       summary_info={"fps": 30, "duration_s": 0.17})
    print(f"Export test OK: {result}")
