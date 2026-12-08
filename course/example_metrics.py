"""两个指标的最小调用示例：人工数组，不是模型性能。

例子模拟同一类别的3张测试图。数组本身就是各自原图尺寸；
真实项目需先正确读取、配对，并把连续异常图恢复到原图尺寸。
"""

import math

import numpy as np

from metrics import image_auroc, pixel_auroc


def main():
    # 同一类别：两张正常图、一张异常图。顺序在所有输入中保持一致。
    image_labels = np.array([0, 0, 1], dtype=np.uint8)

    # 方法可独立产生图像分数，不必等于像素异常图的最大值。
    image_scores = np.array([0.7, 0.1, 0.9], dtype=np.float32)

    pixel_masks = [
        np.zeros((1, 2), dtype=bool),
        np.zeros((2, 1), dtype=bool),
        np.array([[0, 255]], dtype=np.uint8),
    ]
    anomaly_maps = [
        np.array([[0.1, 0.2]], dtype=np.float32),
        np.array([[0.3], [0.9]], dtype=np.float32),
        np.array([[0.4, 0.8]], dtype=np.float32),
    ]

    image_auc = image_auroc(image_labels, image_scores)
    pixel_auc = pixel_auroc(pixel_masks, anomaly_maps)

    # 图像：异常图分数0.9高于两张正常图，Image AUROC = 1。
    assert math.isclose(image_auc, 1.0, abs_tol=1e-12)
    # 像素：唯一异常像素分数0.8，高于5个正常像素中的4个，AUC = 4/5。
    assert math.isclose(pixel_auc, 0.8, abs_tol=1e-12)

    print("人工数组示例，仅检查接口与计算，不是 AD 模型成绩。")
    print(f"Image AUROC = {image_auc:.4f}，期望 1.0000")
    print(f"Pixel AUROC = {pixel_auc:.4f}，期望 0.8000")

    # 仅当所选方法没有独立图像分数时，可预先规定采用下列替代方式：
    # image_scores = np.array([a.max() for a in anomaly_maps])
    # image_auc = image_auroc(image_labels, image_scores)
    # 此处 anomaly_maps 已经是原图尺寸，不能先对每张图单独 min-max。
    # 不能在看过测试分数后，挑选表现更好的图像分数定义。


if __name__ == "__main__":
    main()
