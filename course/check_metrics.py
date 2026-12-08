"""运行 python check_metrics.py，校验课程评测模块。

这里均为人工数值样例，不是模型结果或 MVTec AD 性能分数。
"""

import unittest

import numpy as np

from metrics import image_auroc, pixel_auroc


class MetricChecks(unittest.TestCase):
    def test_image_correct_reversed_and_tied_scores(self):
        labels = [0, 0, 1, 1]
        self.assertEqual(image_auroc(labels, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(image_auroc(labels, [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertEqual(image_auroc(labels, [0.5] * 4), 0.5)

    def test_image_score_may_be_independent_of_pixel_map(self):
        # 图像头与像素图可能使用不同定义；指标只评价调用者传入的分数。
        maps = [np.full((2, 2), 8.0), np.full((2, 2), 2.0)]
        self.assertEqual(image_auroc([0, 1], [0.1, 0.9]), 1.0)
        self.assertEqual(image_auroc([0, 1], [m.max() for m in maps]), 0.0)

    def test_pixel_correct_reversed_and_tied_scores(self):
        masks = [np.array([[0, 0], [1, 1]])]
        scores = [np.array([[0.1, 0.2], [0.8, 0.9]])]
        self.assertEqual(pixel_auroc(masks, scores), 1.0)
        self.assertEqual(pixel_auroc(masks, [-scores[0]]), 0.0)
        self.assertEqual(pixel_auroc(masks, [np.full((2, 2), 0.5)]), 0.5)

    def test_pixel_pools_images_instead_of_averaging_image_aucs(self):
        # 两张图分别都能完全排序，但跨图排序中第二张正常像素超过第一张异常像素。
        masks = [np.array([[0, 1]]), np.array([[0, 1]])]
        maps = [np.array([[0.1, 0.2]]), np.array([[0.8, 0.9]])]
        individual_mean = np.mean([pixel_auroc([m], [a]) for m, a in zip(masks, maps)])
        self.assertEqual(individual_mean, 1.0)
        self.assertEqual(pixel_auroc(masks, maps), 0.75)

    def test_pixel_includes_normal_images_and_accepts_different_sizes(self):
        masks = [np.zeros((2, 2), dtype=bool), np.array([[0, 255]], dtype=np.uint8)]
        maps = [np.full((2, 2), 0.9), np.array([[0.1, 0.8]])]
        # 一个正像素仅高于5个正常像素中的1个；全零正常图必须参与。
        self.assertAlmostEqual(pixel_auroc(masks, maps), 0.2)

    def test_inputs_are_not_modified(self):
        labels = np.array([0, 1], dtype=np.uint8)
        scores = np.array([-3.0, 7.0])
        mask = np.array([[0, 255]], dtype=np.uint8)
        amap = np.array([[-3.0, 7.0]], dtype=np.float32)
        before = [x.copy() for x in (labels, scores, mask, amap)]
        image_auroc(labels, scores)
        pixel_auroc([mask], [amap])
        for original, copy in zip((labels, scores, mask, amap), before):
            np.testing.assert_array_equal(original, copy)

    def test_invalid_image_inputs_raise_clear_errors(self):
        cases = [
            ([], []), ([0, 1], [0.1]), ([0, 2], [0.1, 0.9]),
            ([0, 1], [np.nan, 0.9]), ([0, 1], [0.1, np.inf]),
            ([0, 0], [0.1, 0.9]), ([1, 1], [0.1, 0.9]),
            ([[0, 1]], [[0.1, 0.9]]), ([0, 1], [False, True]),
        ]
        for labels, scores in cases:
            with self.subTest(labels=labels, scores=scores), self.assertRaises(ValueError):
                image_auroc(labels, scores)

    def test_invalid_pixel_inputs_raise_clear_errors(self):
        valid_mask = np.array([[0, 1]])
        valid_map = np.array([[0.1, 0.9]])
        cases = [
            ([], []), ([valid_mask], []),
            ([valid_mask], [np.ones((2, 2))]),
            ([np.array([[0, 128]])], [valid_map]),
            ([np.array([[0, 1, 255]])], [np.ones((1, 3))]),
            ([valid_mask], [np.array([[np.nan, 0.9]])]),
            ([np.zeros((1, 2))], [valid_map]),
            ([np.ones((1, 2))], [valid_map]),
            ([valid_mask], [np.array([[False, True]])]),
        ]
        for masks, maps in cases:
            with self.subTest(masks=masks, maps=maps), self.assertRaises(ValueError):
                pixel_auroc(masks, maps)


if __name__ == "__main__":
    unittest.main(verbosity=2)
