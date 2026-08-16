"""
数据集工具 - training/dataset_utils.py
========================================
职责：
  1. 检查数据集目录结构是否符合 YOLO 格式
  2. 将未分割的数据集按比例分割为 train/val/test
  3. 生成 dataset.yaml（供 YOLO 训练读取）
  4. 读取类别文件（自动尝试多种编码）

YOLO 数据集期望结构::

    dataset_root/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/      (可选)
    ├── labels/
    │   ├── train/
    │   ├── val/
    │   └── test/      (可选)
    └── classes/
        └── classes.txt

若 images/ 根目录下有图片（未分割），调用 split() 后自动建立子目录结构。
"""

from __future__ import annotations

import logging
import os
import shutil

import yaml
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

# 支持的图片后缀
_IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
_ENCODINGS:  tuple[str, ...] = ("utf-8", "gbk", "gb2312", "iso-8859-1")


class DatasetUtils:
    """数据集检查、分割与 YAML 生成工具类。"""

    def check(self, data_path: str) -> tuple[bool, str]:
        """
        检查数据集目录结构是否合法。

        Returns:
            (ok: bool, message: str)  ok=False 时 message 为错误原因
        """
        images_dir  = os.path.join(data_path, "images")
        labels_dir  = os.path.join(data_path, "labels")
        classes_file = os.path.join(data_path, "classes", "classes.txt")

        if not os.path.exists(images_dir):
            return False, f"缺少 images/ 目录：{images_dir}"
        if not os.path.exists(labels_dir):
            return False, f"缺少 labels/ 目录：{labels_dir}"
        if not os.path.exists(classes_file):
            return False, f"缺少类别文件：{classes_file}"

        class_names = self.read_classes(data_path)
        if not class_names:
            return False, "类别文件为空或无法读取"

        # 收集图片（根目录 or train/）
        imgs = self._collect_images(images_dir)
        if not imgs:
            return False, f"在 {images_dir} 中未找到任何图片"

        logger.info("数据集检查通过：%d 张图片，%d 个类别", len(imgs), len(class_names))
        return True, "数据集检查通过"

    def split(
        self,
        data_path: str,
        test_size: float = 0.2,
        val_size:  float = 0.2,
        random_state: int = 42,
    ) -> dict[str, int]:
        """
        将根目录图片分割为 train/val/test 子目录结构。

        若已有 train/ 子目录结构，直接跳过（幂等操作）。

        Returns:
            {"train": n, "val": n, "test": n}
        """
        images_dir = os.path.join(data_path, "images")
        labels_dir = os.path.join(data_path, "labels")

        root_imgs = [
            f for f in os.listdir(images_dir)
            if os.path.isfile(os.path.join(images_dir, f))
            and f.lower().endswith(_IMAGE_EXTS)
        ]

        if not root_imgs:
            # 已有子目录结构，检查 train/ 是否存在
            if os.path.exists(os.path.join(images_dir, "train")):
                logger.info("数据集已有 train/ 结构，跳过重新分割")
                return {}
            raise ValueError(f"在 {images_dir} 中未找到根目录图片也没有 train/ 子目录")

        # 清理旧子目录（确保幂等）
        for split_name in ("train", "val", "test"):
            for base_dir in (images_dir, labels_dir):
                split_path = os.path.join(base_dir, split_name)
                if os.path.exists(split_path):
                    shutil.rmtree(split_path)

        # 按比例分割
        total_test_val = test_size + val_size
        train_imgs, tv_imgs = train_test_split(
            root_imgs, test_size=total_test_val, random_state=random_state
        )
        val_ratio = val_size / total_test_val if total_test_val > 0 else 0.5
        val_imgs, test_imgs = train_test_split(
            tv_imgs, test_size=val_ratio, random_state=random_state
        )

        splits = {"train": train_imgs, "val": val_imgs, "test": test_imgs}

        for split_name, img_list in splits.items():
            os.makedirs(os.path.join(images_dir, split_name), exist_ok=True)
            os.makedirs(os.path.join(labels_dir, split_name), exist_ok=True)
            for img_file in img_list:
                shutil.copy2(
                    os.path.join(images_dir, img_file),
                    os.path.join(images_dir, split_name, img_file),
                )
                label_file = os.path.splitext(img_file)[0] + ".txt"
                src_label  = os.path.join(labels_dir, label_file)
                if os.path.exists(src_label):
                    shutil.copy2(
                        src_label,
                        os.path.join(labels_dir, split_name, label_file),
                    )

        counts = {k: len(v) for k, v in splits.items()}
        logger.info("数据集分割完成：%s", counts)
        return counts

    def create_yaml(
        self,
        data_path:    str,
        include_test: bool = False,
    ) -> str:
        """
        生成 dataset.yaml，返回 yaml 文件绝对路径。
        """
        class_names = self.read_classes(data_path)
        content: dict = {
            "path":  os.path.abspath(data_path),
            "train": "images/train",
            "val":   "images/val",
            "nc":    len(class_names),
            "names": class_names,
        }
        if include_test:
            content["test"] = "images/test"

        yaml_path = os.path.join(data_path, "dataset.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(content, f, sort_keys=False, allow_unicode=True)

        logger.info("dataset.yaml 已生成：%s", yaml_path)
        return yaml_path

    def read_classes(self, data_path: str) -> list[str]:
        """
        读取 classes/classes.txt，自动探测编码。
        返回非空类别名称列表；失败时返回空列表。
        """
        classes_file = os.path.join(data_path, "classes", "classes.txt")
        if not os.path.exists(classes_file):
            return []

        for enc in _ENCODINGS:
            try:
                with open(classes_file, "r", encoding=enc) as f:
                    names = [line.strip() for line in f if line.strip()]
                return names
            except UnicodeDecodeError:
                continue

        logger.warning("无法读取类别文件（已尝试编码：%s）", _ENCODINGS)
        return []

    # ── 私有工具 ──────────────────────────────────────────────────────────

    @staticmethod
    def _collect_images(images_dir: str) -> list[str]:
        """收集根目录或 train/ 中的所有图片文件名。"""
        root_imgs = [
            f for f in os.listdir(images_dir)
            if os.path.isfile(os.path.join(images_dir, f))
            and f.lower().endswith(_IMAGE_EXTS)
        ]
        if root_imgs:
            return root_imgs

        train_dir = os.path.join(images_dir, "train")
        if os.path.exists(train_dir):
            return [
                f for f in os.listdir(train_dir)
                if f.lower().endswith(_IMAGE_EXTS)
            ]
        return []
