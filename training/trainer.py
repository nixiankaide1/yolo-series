"""
训练器 - training/trainer.py
===============================
职责：
  封装 YOLO 模型训练流程：
    1. 数据集检查与分割
    2. dataset.yaml 生成
    3. 调用 model.train() 并收集指标
    4. 验证（model.val()）

设计决策：
  - 训练参数通过 **kwargs 透传，方便 UI 层动态配置
  - 指标 key 与任务类型解耦，通过 _METRIC_KEYS 统一管理
  - 所有异常均被捕获并返回描述性字符串，不让 UI 层 crash

使用示例::

    trainer = Trainer()
    result_msg = trainer.train(
        data_path="my_dataset",
        task="检测",
        model_name="yolo26m.pt",
        device="cuda",
        epochs=100,
        batch=16,
    )
"""

from __future__ import annotations

import logging
import os

from config import DATASET_DIR, TRAIN_DEFAULTS
from inference.model_manager import ModelManager
from training.dataset_utils import DatasetUtils

logger = logging.getLogger(__name__)

# 不同任务的评估指标 key 映射
_METRIC_KEYS: dict[str, tuple[str, str]] = {
    "检测": ("metrics/mAP50(B)",   "metrics/mAP50-95(B)"),
    "分割": ("metrics/mAP50(M)",   "metrics/mAP50-95(M)"),
    "姿态": ("metrics/mAP50(P)",   "metrics/mAP50-95(P)"),
    "OBB":  ("metrics/mAP50(O)",   "metrics/mAP50-95(O)"),
    "分类": ("metrics/top1_acc",   "metrics/top5_acc"),
}

_VAL_METRIC_KEYS: dict[str, dict[str, str]] = {
    "检测": {"map50": "metrics/mAP50(B)",   "map95": "metrics/mAP50-95(B)",
              "prec":  "metrics/precision(B)", "rec":  "metrics/recall(B)"},
    "分割": {"map50": "metrics/mAP50(M)",   "map95": "metrics/mAP50-95(M)",
              "prec":  "metrics/precision(M)", "rec":  "metrics/recall(M)"},
    "姿态": {"map50": "metrics/mAP50(P)",   "map95": "metrics/mAP50-95(P)",
              "prec":  "metrics/precision(P)", "rec":  "metrics/recall(P)"},
    "OBB":  {"map50": "metrics/mAP50(O)",   "map95": "metrics/mAP50-95(O)",
              "prec":  "metrics/precision(O)", "rec":  "metrics/recall(O)"},
    "分类": {"map50": "metrics/top1_acc",   "map95": "metrics/top5_acc",
              "prec":  "metrics/precision",    "rec":  "metrics/recall"},
}


class Trainer:
    """YOLO 训练与验证封装器。"""

    def __init__(self) -> None:
        self._mgr     = ModelManager.instance()
        self._ds_utils = DatasetUtils()

    def train(
        self,
        data_path:    str,
        task:         str,
        model_name:   str,
        device:       str = "auto",
        include_test: bool = True,
        test_size:    float = 0.2,
        val_size:     float = 0.2,
        **train_kwargs,
    ) -> str:
        """
        执行完整训练流程。

        Args:
            data_path:   数据集根目录
            task:        任务类型
            model_name:  模型文件名
            device:      推理/训练设备
            include_test: 是否在 yaml 中包含 test 集
            test_size:   测试集比例
            val_size:    验证集比例
            **train_kwargs: 直接透传给 model.train() 的参数
                           （优先级高于 TRAIN_DEFAULTS）

        Returns:
            格式化训练结果字符串（成功 or 错误信息）
        """
        try:
            # 1. 数据集检查
            ok, msg = self._ds_utils.check(data_path)
            if not ok:
                return f"❌ 数据集检查失败：{msg}"

            # 2. 分割数据集
            self._ds_utils.split(data_path, test_size=test_size, val_size=val_size)

            # 3. 生成 yaml
            yaml_path = self._ds_utils.create_yaml(data_path, include_test=include_test)

            # 4. 加载模型
            model = self._mgr.get(task, model_name, device)
            resolved_device = self._mgr.resolve_device(device)

            # 5. 合并训练参数（kwargs 覆盖 defaults）
            params = {**TRAIN_DEFAULTS, **train_kwargs}
            # 延迟导入 torch，仅在实际需要清显存时才加载
            import torch as _torch
            if _torch.cuda.is_available():
                _torch.cuda.empty_cache()

            results = model.train(
                data=yaml_path,
                device=resolved_device,
                **params,
            )

            # 6. 格式化结果
            return self._format_train_result(task, results)

        except Exception as e:
            logger.error("训练异常：%s", e, exc_info=True)
            return f"❌ 训练过程中出错：{e}"

    def validate(
        self,
        data_path:  str,
        task:       str,
        model_name: str,
        device:     str = "auto",
        **val_kwargs,
    ) -> str:
        """
        执行模型验证。

        Args:
            data_path:  dataset.yaml 文件路径
            task:       任务类型
            model_name: 模型文件名
            device:     设备
            **val_kwargs: 透传给 model.val() 的参数

        Returns:
            格式化验证结果字符串
        """
        try:
            model = self._mgr.get(task, model_name, device)
            resolved_device = self._mgr.resolve_device(device)

            results = model.val(data=data_path, device=resolved_device, **val_kwargs)
            return self._format_val_result(task, results)

        except Exception as e:
            logger.error("验证异常：%s", e, exc_info=True)
            return f"❌ 验证过程中出错：{e}"

    # ── 私有格式化方法 ────────────────────────────────────────────────────

    @staticmethod
    def _format_train_result(task: str, results) -> str:
        metrics   = results.results_dict
        map50_key, map95_key = _METRIC_KEYS.get(task, _METRIC_KEYS["检测"])

        def _v(key):
            val = metrics.get(key, "N/A")
            return f"{val:.4f}" if isinstance(val, float) else val

        save_dir   = getattr(results, "save_dir", "未知")
        best_model = os.path.join(str(save_dir), "weights", "best.pt")

        return (
            f"✅ 训练完成（任务：{task}）\n"
            f"mAP50:       {_v(map50_key)}\n"
            f"mAP50-95:    {_v(map95_key)}\n"
            f"Fitness:     {_v('fitness')}\n"
            f"最佳模型：    {best_model}"
        )

    @staticmethod
    def _format_val_result(task: str, results) -> str:
        metrics = results.results_dict
        keys    = _VAL_METRIC_KEYS.get(task, _VAL_METRIC_KEYS["检测"])

        def _v(key):
            val = metrics.get(key, "N/A")
            return f"{val:.4f}" if isinstance(val, float) else val

        return (
            f"✅ 验证完成（任务：{task}）\n"
            f"mAP50:     {_v(keys['map50'])}\n"
            f"mAP50-95:  {_v(keys['map95'])}\n"
            f"Precision: {_v(keys['prec'])}\n"
            f"Recall:    {_v(keys['rec'])}\n"
            f"Fitness:   {_v('fitness')}"
        )
