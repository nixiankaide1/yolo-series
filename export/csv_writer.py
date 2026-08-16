"""CSV export for biomechanics data. Outputs a ZIP of multiple CSV files."""

import os
import csv
import zipfile
import logging
from datetime import datetime
from utils.config import EXPORTS_DIR


def _write_csv(filepath, headers, rows):
    """Write a CSV file with UTF-8 BOM for Excel compatibility."""
    with open(filepath, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def write_biomechanics_csv(keypoint_rows, angle_rows, com_rows, kinematics_rows, statistics_rows, prefix="analysis"):
    """
    Write biomechanics data as a ZIP of CSV files.

    Args:
        keypoint_rows, angle_rows, com_rows, kinematics_rows, statistics_rows: same format as excel_writer

    Returns:
        path to the generated ZIP file
    """
    os.makedirs(EXPORTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = os.path.join(EXPORTS_DIR, f"biomechanics_{prefix}_{timestamp}.zip")

    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        # keypoints
        if keypoint_rows:
            tmp = os.path.join(EXPORTS_DIR, "_tmp_keypoints.csv")
            from utils.config import COCO_KEYPOINT_NAMES
            headers = ["图像名称", "帧编号", "时间(s)", "人体ID", "x1", "y1", "x2", "y2", "检测置信度"]
            for kp in COCO_KEYPOINT_NAMES:
                headers.extend([f"{kp}_x", f"{kp}_y", f"{kp}_conf"])
            _write_csv(tmp, headers, keypoint_rows)
            zf.write(tmp, "keypoints.csv")
            os.remove(tmp)

        # angles
        if angle_rows:
            tmp = os.path.join(EXPORTS_DIR, "_tmp_angles.csv")
            headers = ["图像名称", "帧编号", "时间(s)", "人体ID",
                       "左肘(°)", "右肘(°)", "左肩(°)", "右肩(°)",
                       "左髋(°)", "右髋(°)", "左膝(°)", "右膝(°)",
                       "左踝(°)", "右踝(°)", "躯干倾角(°)", "颈部角度(°)"]
            _write_csv(tmp, headers, angle_rows)
            zf.write(tmp, "joint_angles.csv")
            os.remove(tmp)

        # COM
        if com_rows:
            tmp = os.path.join(EXPORTS_DIR, "_tmp_com.csv")
            headers = ["图像名称", "帧编号", "时间(s)", "COM_x(px)", "COM_y(px)",
                       "COM_vx(px/s)", "COM_vy(px/s)", "COM_speed(px/s)",
                       "COM_ax(px/s²)", "COM_ay(px/s²)"]
            _write_csv(tmp, headers, com_rows)
            zf.write(tmp, "com_data.csv")
            os.remove(tmp)

        # kinematics
        if kinematics_rows:
            tmp = os.path.join(EXPORTS_DIR, "_tmp_kinematics.csv")
            headers = ["图像名称", "帧编号", "时间(s)", "关节名称", "关节中文名", "角度(°)", "角速度(°/s)", "角加速度(°/s²)"]
            _write_csv(tmp, headers, kinematics_rows)
            zf.write(tmp, "kinematics.csv")
            os.remove(tmp)

        # statistics
        if statistics_rows:
            tmp = os.path.join(EXPORTS_DIR, "_tmp_stats.csv")
            if statistics_rows:
                headers = list(statistics_rows[0].keys())
                _write_csv(tmp, headers, [list(r.values()) for r in statistics_rows])
                zf.write(tmp, "statistics.csv")
                os.remove(tmp)

        # reference
        tmp = os.path.join(EXPORTS_DIR, "_tmp_ref.csv")
        from utils.config import COCO_KEYPOINT_NAMES, COCO_KEYPOINT_NAMES_CN
        _write_csv(tmp, ["关键点编号", "英文名称", "中文名称"], [
            [i, name, COCO_KEYPOINT_NAMES_CN.get(name, name)] for i, name in enumerate(COCO_KEYPOINT_NAMES)
        ])
        zf.write(tmp, "keypoint_reference.csv")
        os.remove(tmp)

    logging.info(f"生物力学CSV已导出: {zip_path}")
    return zip_path
