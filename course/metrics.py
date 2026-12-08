"""课程统一评测：完整 Image AUROC 与完整 Pixel AUROC。

每次调用针对一个类别的全部测试数据，包括正常和异常样本。
本模块只计算指标；不加载模型、不读取文件、不缩放或归一化预测。
分数越大表示越异常，必须传入原始连续分数，不能传二值预测或展示热图。
计算核心：sklearn.metrics.roc_auc_score，积分范围为完整 FPR [0, 1]。
文档：https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html
"""

import numpy as np
from sklearn.metrics import roc_auc_score

__all__ = ["image_auroc", "pixel_auroc"]


def _real_array(value, ndim, name):
    array = np.asarray(value)
    if array.ndim != ndim or array.size == 0:
        raise ValueError(f"{name} 必须是非空的 {ndim} 维数组。")
    if array.dtype.kind not in "buif" or not np.isfinite(array).all():
        raise ValueError(f"{name} 必须是有限实数，不能含 NaN、无穷值或复数。")
    return array


def _binary_auc(labels, scores, name):
    if not labels.any() or labels.all():
        raise ValueError(f"{name} 需要同时包含正常和异常样本，缺少任一类时 AUROC 未定义。")
    return float(roc_auc_score(labels, scores))


def image_auroc(image_labels, image_scores):
    """计算一个类别的完整图像级 AUROC，返回 [0, 1] 内的 float。

    image_labels：长度 N 的一维标签，0=正常，1=异常。
    image_scores：同序、同长度的一维连续异常分数，数值越大越异常。
    分数可以由方法直接给出，不强制从像素异常图取最大值。
    若方法只有异常图，可先恢复原图尺寸，再自行取 max 作为图像分数。
    不同类别应分别调用本函数；最后对各类别结果等权平均。
    """
    labels = _real_array(image_labels, 1, "image_labels")
    scores = _real_array(image_scores, 1, "image_scores")
    if labels.shape != scores.shape:
        raise ValueError("图像标签与图像分数必须具有相同长度。")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("image_labels 只能包含 0 和 1。")
    if scores.dtype.kind == "b":
        raise ValueError("image_scores 应为连续异常分数，不能是布尔预测。")
    return _binary_auc(labels.astype(bool), scores, "Image AUROC")


def pixel_auroc(pixel_masks, anomaly_maps):
    """计算一个类别的完整像素级 AUROC，返回 [0, 1] 内的 float。

    输入为两个等长序列，各元素是同一张测试图的二维 mask 和异常图。
    mask 支持 bool、0/1 或 0/255；异常图为有限的连续实数分数。
    每对数组须已对齐至原图尺寸；不同图片之间可以有不同尺寸。
    正常测试图使用全零 mask，异常测试图的正常背景也参与统计。
    汇总整个类别全部像素后计算一次 AUC，绝不平均单图或 batch AUC。
    本函数不修改输入、不进行 resize 或逐图 min-max 归一化。
    精确像素排序使用 CPU 内存，建议按类别调用并释放数据。
    """
    if not isinstance(pixel_masks, (list, tuple, np.ndarray)) or not isinstance(
        anomaly_maps, (list, tuple, np.ndarray)
    ):
        raise ValueError("pixel_masks 和 anomaly_maps 应是二维数组组成的序列。")
    if len(pixel_masks) == 0 or len(pixel_masks) != len(anomaly_maps):
        raise ValueError("mask 与异常图序列必须非空且等长。")
    all_labels, all_scores = [], []
    for index, (raw_mask, raw_map) in enumerate(zip(pixel_masks, anomaly_maps)):
        mask = _real_array(raw_mask, 2, f"pixel_masks[{index}]")
        scores = _real_array(raw_map, 2, f"anomaly_maps[{index}]")
        if mask.shape != scores.shape:
            raise ValueError(f"第 {index} 对 mask 与异常图尺寸不一致。")
        values = np.unique(mask)
        if not (np.isin(values, [0, 1]).all() or np.isin(values, [0, 255]).all()):
            raise ValueError(f"第 {index} 张 mask 必须使用 bool、0/1 或 0/255。")
        if scores.dtype.kind == "b":
            raise ValueError(f"第 {index} 张异常图应为连续分数，不能是布尔预测。")
        all_labels.append((mask != 0).ravel())
        all_scores.append(scores.ravel())
    labels = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)
    return _binary_auc(labels, scores, "Pixel AUROC")
