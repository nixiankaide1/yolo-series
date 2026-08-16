"""
Excel 导出工具 - utils/excel_exporter.py
==========================================
职责：
  将姿态关键点结构化数据写入格式化 Excel 文件。
  支持单图模式（无帧信息列）和视频模式（含帧号/时间列）。

设计原则：
  - 纯数据处理模块，不依赖推理逻辑
  - Excel 格式（颜色、合并单元格、自动列宽）集中在本模块
  - _records_to_excel 是内部复用核心，外部调用 export_image / export_video

使用示例::

    from utils.excel_exporter import ExcelExporter
    exporter = ExcelExporter()
    path = exporter.export_image(records, save_path="exports/result.xlsx")
"""

from __future__ import annotations

import os
from typing import Optional

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from config import COCO_KEYPOINT_NAMES


class ExcelExporter:
    """姿态关键点数据 Excel 导出器。"""

    # ── 颜色主题（十六进制，无 # 前缀） ──────────────────────────────────
    _COLOR_GROUPS: dict[str, str] = {
        "帧信息":     "E8D5F5",   # 淡紫
        "基本信息":   "D9E1F2",   # 淡蓝
        "边界框":     "E2EFDA",   # 淡绿
        "检测置信度": "FFF2CC",   # 淡黄
    }
    _KP_COLORS: tuple[str, str] = ("FCE4D6", "DDEBF7")  # 关键点奇偶交替

    # ── 公开接口 ──────────────────────────────────────────────────────────

    def export_image(
        self, records: list[dict], save_path: str
    ) -> str:
        """
        将单图姿态关键点记录写入 Excel。

        Args:
            records:   由 PoseDataExtractor.extract_image() 生成的记录列表
            save_path: 输出文件绝对路径（.xlsx）

        Returns:
            save_path（方便链式调用）

        Raises:
            ValueError: records 为空
        """
        if not records:
            raise ValueError("records 为空，无法导出 Excel")

        columns = self._image_columns()
        self._write(records, save_path, sheet_title="Pose Keypoints", columns=columns)
        return save_path

    def export_video(
        self, records: list[dict], save_path: str
    ) -> str:
        """
        将视频逐帧姿态关键点记录写入 Excel（前置帧信息列）。

        Args:
            records:   由 PoseDataExtractor.extract_video_frame() 累积的记录
            save_path: 输出文件绝对路径（.xlsx）

        Returns:
            save_path
        """
        if not records:
            raise ValueError("records 为空，无法导出 Excel")

        columns = self._video_columns()
        self._write(records, save_path, sheet_title="Video Pose Keypoints", columns=columns)
        return save_path

    # ── 列定义 ────────────────────────────────────────────────────────────

    @staticmethod
    def _image_columns() -> list[tuple[str, str, str]]:
        """返回图片模式列定义：(分组标题, 字段标签, dict_key)"""
        cols: list[tuple[str, str, str]] = [
            ("基本信息",   "图像名称",  "image_name"),
            ("基本信息",   "人物ID",    "person_id"),
            ("边界框",     "x1 (px)",   "bbox_x1"),
            ("边界框",     "y1 (px)",   "bbox_y1"),
            ("边界框",     "x2 (px)",   "bbox_x2"),
            ("边界框",     "y2 (px)",   "bbox_y2"),
            ("检测置信度", "置信度",    "detection_confidence"),
        ]
        for kp in COCO_KEYPOINT_NAMES:
            cols += [
                (kp, "x (px)",  f"kp_{kp}_x"),
                (kp, "y (px)",  f"kp_{kp}_y"),
                (kp, "conf",    f"kp_{kp}_conf"),
            ]
        return cols

    @staticmethod
    def _video_columns() -> list[tuple[str, str, str]]:
        """返回视频模式列定义（前置帧信息）。"""
        cols: list[tuple[str, str, str]] = [
            ("帧信息",     "帧序号",    "frame_index"),
            ("帧信息",     "时间 (s)",  "time_sec"),
            ("基本信息",   "人物ID",    "person_id"),
            ("边界框",     "x1 (px)",   "bbox_x1"),
            ("边界框",     "y1 (px)",   "bbox_y1"),
            ("边界框",     "x2 (px)",   "bbox_x2"),
            ("边界框",     "y2 (px)",   "bbox_y2"),
            ("检测置信度", "置信度",    "detection_confidence"),
        ]
        for kp in COCO_KEYPOINT_NAMES:
            cols += [
                (kp, "x (px)",  f"kp_{kp}_x"),
                (kp, "y (px)",  f"kp_{kp}_y"),
                (kp, "conf",    f"kp_{kp}_conf"),
            ]
        return cols

    # ── 核心写入逻辑 ──────────────────────────────────────────────────────

    def _write(
        self,
        records:     list[dict],
        save_path:   str,
        sheet_title: str,
        columns:     list[tuple[str, str, str]],
    ) -> None:
        """将 records 写入指定 Excel 文件，双层表头 + 彩色分组。"""
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = sheet_title

        # 辅助函数
        def _fill(hex_color: str) -> PatternFill:
            return PatternFill("solid", fgColor=hex_color)

        def _border() -> Border:
            thin = Side(style="thin", color="BFBFBF")
            return Border(left=thin, right=thin, top=thin, bottom=thin)

        header_font  = Font(bold=True, size=10)
        center_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
        data_align   = Alignment(horizontal="center", vertical="center")

        ws.row_dimensions[1].height = 22
        ws.row_dimensions[2].height = 36

        # 关键点名称 → 交替颜色索引
        kp_color_idx = {kp: i % 2 for i, kp in enumerate(COCO_KEYPOINT_NAMES)}

        def _group_color(group: str) -> str:
            if group in self._COLOR_GROUPS:
                return self._COLOR_GROUPS[group]
            return self._KP_COLORS[kp_color_idx.get(group, 0)]

        # ── 第 1 行：分组合并标题 ──
        for col_idx, (group, _, _) in enumerate(columns, start=1):
            cell = ws.cell(row=1, column=col_idx, value=group)
            cell.font      = header_font
            cell.alignment = center_align
            cell.border    = _border()
            cell.fill      = _fill(_group_color(group))

        # 合并相邻相同分组
        prev_group, merge_start = None, 1
        for col_idx, (group, _, _) in enumerate(columns, start=1):
            if group != prev_group:
                if prev_group is not None and col_idx - 1 > merge_start:
                    ws.merge_cells(
                        start_row=1, start_column=merge_start,
                        end_row=1,   end_column=col_idx - 1,
                    )
                merge_start = col_idx
                prev_group  = group
        if len(columns) >= merge_start:
            ws.merge_cells(
                start_row=1, start_column=merge_start,
                end_row=1,   end_column=len(columns),
            )

        # ── 第 2 行：字段名称 ──
        for col_idx, (group, field_label, _) in enumerate(columns, start=1):
            cell = ws.cell(row=2, column=col_idx, value=field_label)
            cell.font      = header_font
            cell.alignment = center_align
            cell.border    = _border()
            cell.fill      = _fill(_group_color(group))

        # ── 数据行 ──
        for row_offset, record in enumerate(records):
            row_num = row_offset + 3
            ws.row_dimensions[row_num].height = 18
            for col_idx, (_, _, field_key) in enumerate(columns, start=1):
                val = record.get(field_key, "")
                if isinstance(val, float):
                    val = round(val, 4)
                cell = ws.cell(row=row_num, column=col_idx, value=val)
                cell.alignment = data_align
                cell.border    = _border()

        # ── 自动列宽（最多采样前 1000 行） ──
        for col_idx in range(1, len(columns) + 1):
            col_letter = get_column_letter(col_idx)
            max_len = 8
            for row_num in range(1, min(len(records) + 3, 1003)):
                cell_val = ws.cell(row=row_num, column=col_idx).value
                if cell_val:
                    max_len = max(max_len, len(str(cell_val)))
            ws.column_dimensions[col_letter].width = min(max_len + 2, 20)

        ws.freeze_panes = "A3"
        wb.save(save_path)
