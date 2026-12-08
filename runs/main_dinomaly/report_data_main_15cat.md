# 主方案实验数据与报告素材（Dinomaly-ViT-B14-PerCategory）

> 本文档所有指标、耗时、显存、参数量及样例编号均直接来自已完成且锁定的运行目录 `runs/main_dinomaly/`（`eval_manifest.json` SHA-256: `270ad4683e8c5785af4871b39a099c8663cc97fb0f161fa2d36c5a7408ab52c1`），未经任何测试后调参或筛轮。

---

## 一、主方法实验配置与资源记录（对应报告 4.1 节）

- **方法名称**：`Dinomaly-ViT-B14-PerCategory`（按 15 类分别独立训练与评测，零跨类混训）
- **预训练编码器（完全冻结）**：`timm` `vit_base_patch14_reg4_dinov2.lvd142m`（LVD-142M 自监督预训练权重，提取中间第 2–9 层空间特征，剥离 1 个 CLS + 4 个 register token）
- **可训练模块**：
  1. `BottleneckMLP`（`Dropout(0.2) -> Linear(768, 3072) -> GELU -> Dropout(0.2) -> Linear(3072, 768)`）
  2. `8` 层 `DecoderBlock`（Pre-Norm + `LinearAttention (phi=elu+1, fp32 contraction)` + MLP）
- **参数量统计**：
  - 总参数：`147,558,144`（`147.56M`）
  - **可训练参数**：`61,425,408`（`61.43M`，占比 `41.63%`）
  - 冻结参数：`86,132,736`（`86.13M`，占比 `58.37%`）
- **预处理与几何恢复（无裁剪）**：
  - 所有图像（含 `grid`/`screw`/`zipper` 灰度图）统一 `PIL.Image.open(...).convert("RGB")`，整图双线性缩放至 `392×392`（**禁用 `CenterCrop`**）。
  - 像素异常图经 `sigma=4.0`（于 `392×392` 固定尺度平滑）后，通过 `F.interpolate(..., size=orig_hw, mode='bilinear', align_corners=False)` 恢复至每张图原始尺寸；**不二值化、不做逐图 min-max**。
  - 图像异常分数事前锁定为原尺寸连续异常图最大值：$s_i = \max_p A_i(p)$。
- **训练超参数与选权规则**：
  - 仅使用 `<category>/train/good`（`0` 张测试图参与训练）；
  - 每类固定 `steps = 1000`，`batch_size = 8 × grad_accum = 2`（有效批大小 `16`），AMP FP16；
  - 优化器 `StableAdamW`（`lr = 2.0e-3`, `weight_decay = 1.0e-4`, `eps = 1e-10`, `amsgrad = True`），`warmup_steps = 100` 后 Cosine 衰减至 `min_lr_ratio = 0.1`（`2.0e-4`），`grad_clip = 1.0`；
  - 随机种子：`42 + category_index * 100`；
  - 权重选择规则：**`final_step_only`**（仅取第 1000 步末轮权重，严禁保存或使用 `best.pth`）。
- **硬件与计算资源消耗**：
  - 训练 GPU：`2 × NVIDIA Tesla T4`（单卡显存 `14,911.69 MB`，即 `14.56 GB`），双卡按类别进程并行训练；
  - 单卡峰值显存：Allocated `4,293.5 MB` / Reserved `4,662.0 MB`；
  - 训练总耗时：单卡累计 GPU 耗时 `12,493.2 s`（`208.2 GPU-min`），双卡并行实际挂钟耗时约 `104 min`；
  - 评测方式：按类独立子进程 CPU+GPU 顺序评测，总耗时 `816.2 s`（`13.6 min`），最大类 `screw`（`167,772,160` 像素）评测进程峰值 CPU RSS 为 `11,347.6 MB`。
- **合规密码学校验**：
  - 数据集：`ipythonx/mvtec-ad` 与课程原始压缩包 `6,612 / 6,612` PNG 文件尺寸及 SHA-256 **100% 匹配**（`sha256_mismatch = 0`）；
  - 评分器：`course/metrics.py` SHA-256 与课程原版一致（`23c3f1e9150ed02fba8a5f6091d1a974f8417a8af2e647fe96aef3f9512736d7`）。

---

## 二、完整 15 类主结果表（对应报告 4.3 节）

| 方法 | 类别 | 类型/通道 | 训练正常图 | 测试(正常/异常) | 总像素数 | Image AUROC | Pixel AUROC | 训练耗时(s) | 末轮 Loss |
| :--- | :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: |
| Dinomaly (ViT-B/14) | `carpet` | 纹理 / RGB | 280 | 28 / 89 | 122,683,392 | **1.0000** | 0.9946 | 942.3 | 0.05483 |
| Dinomaly (ViT-B/14) | `grid` | 纹理 / 灰度 | 264 | 21 / 57 | 81,788,928 | **1.0000** | 0.9948 | 744.0 | 0.03566 |
| Dinomaly (ViT-B/14) | `leather` | 纹理 / RGB | 245 | 32 / 92 | 130,023,424 | **1.0000** | 0.9937 | 797.5 | 0.04488 |
| Dinomaly (ViT-B/14) | `tile` | 纹理 / RGB | 230 | 33 / 84 | 82,555,200 | **1.0000** | 0.9776 | 758.1 | 0.06626 |
| Dinomaly (ViT-B/14) | `wood` | 纹理 / RGB | 247 | 19 / 60 | 82,837,504 | 0.9956 | 0.9744 | 903.5 | 0.06068 |
| Dinomaly (ViT-B/14) | `bottle` | 物体 / RGB | 209 | 20 / 63 | 67,230,000 | **1.0000** | 0.9914 | 748.4 | 0.02654 |
| Dinomaly (ViT-B/14) | `cable` | 物体 / RGB | 224 | 58 / 92 | 157,286,400 | 0.9985 | 0.9857 | 935.5 | 0.06232 |
| Dinomaly (ViT-B/14) | `capsule` | 物体 / RGB | 219 | 23 / 109 | 132,000,000 | 0.9797 | 0.9902 | 913.7 | 0.03279 |
| Dinomaly (ViT-B/14) | `hazelnut` | 物体 / RGB | 391 | 40 / 70 | 115,343,360 | **1.0000** | **0.9957** | 854.7 | 0.04943 |
| Dinomaly (ViT-B/14) | `metal_nut` | 物体 / RGB | 220 | 22 / 93 | 56,350,000 | **1.0000** | 0.9818 | 761.1 | 0.05040 |
| Dinomaly (ViT-B/14) | `pill` | 物体 / RGB | 267 | 26 / 141 | 106,880,000 | 0.9883 | 0.9779 | 720.0 | 0.04425 |
| Dinomaly (ViT-B/14) | `screw` | 物体 / 灰度 | 320 | 41 / 119 | 167,772,160 | 0.9781 | **0.9960** | 756.5 | 0.04299 |
| Dinomaly (ViT-B/14) | `toothbrush` | 物体 / RGB | 60 | 12 / 30 | 44,040,192 | 0.9861 | 0.9922 | 1006.0 | 0.03872 |
| Dinomaly (ViT-B/14) | `transistor` | 物体 / RGB | 213 | 60 / 40 | 104,857,600 | 0.9933 | 0.9465 | 906.7 | 0.05086 |
| Dinomaly (ViT-B/14) | `zipper` | 物体 / 灰度 | 240 | 32 / 119 | 158,334,976 | **1.0000** | 0.9910 | 745.0 | 0.03474 |
| **Dinomaly (ViT-B/14)** | **纹理 5 类均值** | 5 类纹理 | 1,266 | 133 / 382 | 499,888,448 | **0.9991** | **0.9870** | — | — |
| **Dinomaly (ViT-B/14)** | **物体 10 类均值** | 10 类物体 | 2,363 | 334 / 876 | 1,110,094,688 | **0.9924** | **0.9848** | — | — |
| **Dinomaly (ViT-B/14)** | **15 类完整宏平均** | **全部 15 类** | **3,629** | **467 / 1,258** | **1,609,983,136** | **0.9946** | **0.9856** | 12,493.2 (GPU) | — |

*(注：15 类完整宏平均严格使用未舍入双精度逐类指标计算后再四舍五入展示 4 位小数：`0.9946370707 → 0.9946`，`0.9855620197 → 0.9856`。)*

---

## 三、定性与失败样例素材清单（对应报告 4.4 节与 5 分钟 PPT 第 5 页）

所有类别的并排定性热图（`原图 / 真值 Mask / 叠加异常热图`）已生成至 `figures/gallery_<category>.png`，以下为最值得深入分析的典型成功与困难/失败样例：

1. **典型高分成功定位（TP）**：
   - `bottle/contamination/007.png`（图像分数 `0.41761`，`bottle` Image `1.0000` / Pixel `0.9914`，对应图库 [gallery_bottle.png](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/figures/gallery_bottle.png)）
   - `carpet/hole/008.png`（图像分数 `0.42293`，`carpet` Image `1.0000` / Pixel `0.9946`，对应图库 [gallery_carpet.png](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/figures/gallery_carpet.png)）
   - `screw/scratch_neck/009.png`（图像分数 `0.22932`，灰度旋转微划痕仍实现 `0.9960` 像素定位，对应图库 [gallery_screw.png](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/figures/gallery_screw.png)）

2. **重点失败/困难案例一：`transistor` 逻辑位置异常导致 Pixel AUROC 偏低（`0.9465`）**：
   - 典型样例：`transistor/misplaced/000.png`（异常分 `0.12306`，低于最高正常样本 `transistor/good/056.png` 的 `0.14812`，对应图库 [gallery_transistor.png](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/figures/gallery_transistor.png)）。
   - **机制分析**：`transistor` 中的 `misplaced` 属于全局结构位移，真值 Mask 往往覆盖元件整个新/旧占位区域，而 ViT 在 `28×28` 块级重建时虽能识别轮廓与关键特征异常（图像级达 `0.9933`），但对移位元件内部一致材质区域的块级特征重建误差低于外缘，从而拉低像素级召回率。

3. **重点失败/困难案例二：`capsule` 与 `screw` 极微弱缺陷被正常高分样本重叠（Image `0.9797` / `0.9781`）**：
   - `capsule/faulty_imprint/005.png`（分数 `0.06478`）低于最高正常样本 `capsule/good/012.png`（`0.13596`），对应图库 [gallery_capsule.png](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/figures/gallery_capsule.png)；
   - `screw/manipulated_front/020.png`（分数 `0.07416`）低于最高正常样本 `screw/good/005.png`（`0.10128`），对应图库 [gallery_screw.png](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/figures/gallery_screw.png)。
   - **机制分析**：`392×392` 下 `14×14` patch 步长相当于原图 `~36 px` 感受野粒度（对 `1024px` 的 `screw` 或 `1000px` 的 `capsule` 印刷微瑕而言），局部极小形变或微印字瑕疵在瓶颈特征空间被平滑，而正常样本边缘高光/反光噪点抬高了 `max` 图像分数上限。

4. **重点误报（FP）高分正常样例**：
   - `wood/good/009.png`（正常图最高分 `0.20519`，高于最低异常图 `wood/hole/005.png` 的 `0.14307`，对应图库 [gallery_wood.png](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/figures/gallery_wood.png)）与 `toothbrush/good/006.png`（`0.18038` vs `0.15733`，[gallery_toothbrush.png](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/figures/gallery_toothbrush.png)），体现天然木纹结疤或训练图仅 `60` 张的样本稀疏性导致局部纹理罕见模式产生重建误差。

---

## 四、整体可视化文件索引
- 15 类双指标柱状图：[per_category_auroc.png](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/figures/per_category_auroc.png)
- 15 类训练集收敛曲线（仅 `train/good`）：[training_loss_curves.png](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/figures/training_loss_curves.png)
- 机器可读结果：[results.json](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/results.json)、[results_table.csv](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/results_table.csv)、[eval_manifest.json](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/eval_manifest.json)、[train_summary.json](file:///D:/深度学习导论/大作业/project/runs/main_dinomaly/train_summary.json)
