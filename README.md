# Dinomaly-MVTec-AD: Per-Category Industrial Anomaly Detection & Localization

基于基础视觉模型（DINOv2）瓶颈蒸馏的工业异常检测与像素级缺陷定位实现，针对 **MVTec AD 全 15 个工业类别**按类别独立建模与无泄露原尺寸评测。

<p align="center">
  <img src="runs/report_figures/fig2_architecture.png" alt="Dinomaly Per-Category Architecture" width="92%"/>
</p>

## 核心设计与工程特性

- **按类别独立建模与严格训练隔离**：MVTec AD 的 15 个类别各自独立初始化并单独训练，禁止跨类别混训；训练阶段仅读取 `<category>/train/good`，测试图像、类别标签、缺陷名称与像素掩码不以任何形式参与训练、调参或检查点挑选。
- **冻结自监督表征 + 可训练瓶颈蒸馏**：冻结 `DINOv2-ViT-B/14+reg4`（86.13M 参数）提取第 2–9 层多尺度空间表征；端到端从零训练 `61.43M` 参数的 **Noisy Bottleneck MLP**（Dropout $p=0.2$ 抑制恒等映射）与 **8 层 Linear Attention Decoder**，并在核收缩处以 `float32` 执行防止 FP16 数值溢出。
- **无裁剪原尺寸对齐**：测试与训练全程禁用 `CenterCrop`，统一灰度转 RGB 后整图双线性缩放至 `392×392`；推理阶段先在 `392×392` 施加 $\sigma=4.0$ 高斯平滑，再严格通过 `align_corners=False` 双线性插值恢复至原始分辨率，直接以未二值化、未做逐图 min-max 的连续浮点异常图评测。
- **严格零泄露单次评测**：固定第 1,000 步末轮权重（`final.pth`），由 `eval_manifest.json` 锁定配置、权重及 `course/metrics.py` SHA-256 指纹，并通过单类独立子进程调用未修改的 `course/metrics.py` 计算 Image AUROC 与 Pixel AUROC（15 类未舍入等权宏平均）。

## 实验结果汇总（均严格取固定末轮权重）

### 1. MVTec AD 全 15 类主方案结果（`Dinomaly-ViT-B/14+reg4`, `392×392`）

- **15 类等权宏平均**：**Image AUROC = `0.9946`**，**Pixel AUROC = `0.9856`**（全测试集 1,725 张图、1,609,983,136 个评测像素）
- **5 类纹理均值**：Image `0.9991` / Pixel `0.9870`（`carpet`、`grid`、`leather`、`tile` 均达 Image `1.0000`）
- **10 类物体均值**：Image `0.9924` / Pixel `0.9848`（`bottle`、`hazelnut`、`metal_nut`、`zipper` 达 Image `1.0000`；困难旋转灰度类 `screw` Pixel AUROC 达 `0.9960`）

完整 15 类逐类别指标、训练耗时、损失曲线与原日志见 [runs/main_dinomaly/results_table.csv](runs/main_dinomaly/results_table.csv) 与 [runs/main_dinomaly/results.json](runs/main_dinomaly/results.json)。

### 2. 先验 5 类代表子集对照与消融（`carpet / grid / screw / transistor / cable`）

| 实验配置 | 可训练参数 (M) | T4 峰值显存 (GB) | 5 类 Image AUROC | 5 类 Pixel AUROC |
|---|---:|---:|---:|---:|
| **Dinomaly ViT-B/14 (主方案, `p=0.2`, Linear, HardCos)** | **61.43** | 4.29 | **0.9940** | **0.9835** |
| RD4AD (WRN-50 反向蒸馏, `256px`, 100 epochs) | 129.77 | 2.90 | 0.9865 | 0.9736 |
| SimpleNet (WRN-50 加噪判别, 固定末轮) | 3.94 | 0.58 | 0.8962 | 0.8884 |
| 消融 A1: Bottleneck Dropout `p=0.0` | 61.43 | 4.29 | 0.9905 | 0.9822 |
| 消融 A2: Bottleneck Dropout `p=0.6` | 61.43 | 4.29 | 0.9958 | 0.9841 |
| 消融 B1: Softmax Attention (SDPA) | 61.43 | 3.39 | 0.9945 | 0.9833 |
| 消融 B2: Uniform Cosine (无 Hard-Mining) | 61.43 | 4.29 | 0.9919 | 0.9827 |
| 消融 C: 轻量骨干 `DINOv2-ViT-S/14+reg4` | 15.38 | 1.73 | 0.9834 | 0.9829 |

明细数据见 [runs/ablation_summaries.json](runs/ablation_summaries.json) 与 [runs/report_data_ablations_5cat.md](runs/report_data_ablations_5cat.md)。

## 工程结构

```text
.
├── ad/                         # 核心算法与流水线实现
│   ├── data.py                 # 按 (category, defect_dir, filename) 严格路径配对与训练隔离
│   ├── geometry.py             # 整图无裁剪缩放、σ=4.0 高斯平滑、align_corners=False 原尺寸恢复
│   ├── manifest.py             # 训练配置、权重及 metrics.py SHA-256 锁定清单生成与核验
│   ├── train.py                # 单类独立训练与双卡并行调度（StableAdamW + Hard-Mining Cosine）
│   ├── evaluate.py             # 按类独立子进程原尺寸全像素评测与 15 类宏平均汇总
│   ├── visualize.py            # 训练曲线与定性热图可视化
│   └── models/                 # Dinomaly (DINOv2+Bottleneck+LinearAttn)、RD4AD、SimpleNet
├── configs/
│   ├── protocol.yaml           # 主方案 15 类锁定配置
│   ├── course_dataset_fingerprint.json  # 官方数据集 6,612 个 PNG 尺寸与哈希指纹
│   └── ablations/              # 7 组跨范式对照与消融实验配置文件
├── course/                     # 评测脚本 metrics.py、示例及 8 项一致性自检 check_metrics.py
├── tests/                      # 数据隔离、路径配对、几何恢复及模型冻结前向/反向单元测试
├── kaggle_kernels/             # Kaggle 双 Tesla T4 GPU 云端执行脚本
├── scripts/                    # 报告对比图表生成脚本（generate_report_figures.py）
├── runs/                       # 全量实测 JSON/CSV/Loss 日志及结果图表
└── requirements.txt            # 运行环境依赖（Python 3.12, PyTorch>=2.2, timm>=1.0, sklearn>=1.4）
```

## 快速运行与复现

### 1. 安装依赖与本地自检（无需 GPU）

```bash
pip install -r requirements.txt
python course/check_metrics.py
python course/example_metrics.py
python -m unittest discover -s tests -v
```

### 2. 分步训练、锁定清单、评测与出图（GPU 环境）

```bash
# 仅使用 train/good 按类别独立训练主方案
python -m ad train --config configs/protocol.yaml --train-root <MVTEC_ROOT> --run runs/main_dinomaly

# 锁定配置、course/metrics.py 与全部 15 个 final.pth 哈希指纹
python -m ad manifest --config configs/protocol.yaml --run runs/main_dinomaly

# 单类独立子进程原尺寸全像素评测并汇总 15 类宏平均
python -m ad eval --manifest runs/main_dinomaly/eval_manifest.json --data-root <MVTEC_ROOT>

# 生成训练曲线与定性案例图
python -m ad visualize --run runs/main_dinomaly
```

### 3. 一键复现主方案或对照/消融实验

```bash
# 一键复现主方案 15 类
python -m ad reproduce --config configs/protocol.yaml --train-root <MVTEC_ROOT> --data-root <MVTEC_ROOT> --run runs/main_dinomaly --num-gpus 2

# 一键运行 5 类代表子集对照/消融（例如 RD4AD）
python -m ad reproduce --config configs/ablations/cmp_rd4ad_5cat.yaml --train-root <MVTEC_ROOT> --data-root <MVTEC_ROOT> --run runs/cmp_rd4ad_5cat --num-gpus 2
```

## 开源参考、预训练权重与 AI 辅助声明

- **评测实现**：指标计算直接调用 [course/metrics.py](course/metrics.py)（底层基于 `scikit-learn` `roc_auc_score`），并通过 [course/check_metrics.py](course/check_metrics.py) 全部 8 项校验。
- **通用预训练权重**：主方案及消融使用 `timm` 提供的 DINOv2 with Registers 自监督权重（`vit_base_patch14_reg4_dinov2.lvd142m`、`vit_small_patch14_reg4_dinov2.lvd142m`）；对照组使用 `timm` 提供的 ImageNet-1K 预训练 `wide_resnet50_2`。上述预训练编码器在训练全程均保持 **100% 冻结**，仅从零随机初始化并实际更新瓶颈层、解码器、特征适配器与判别器参数。
- **架构参考文献与仓库**：分别参考 [Dinomaly (CVPR 2025)](https://github.com/guojiajeremy/Dinomaly)、[RD4AD (CVPR 2022)](https://github.com/hq-deng/RD4AD) 与 [SimpleNet (CVPR 2023)](https://github.com/DonaldRR/SimpleNet)，按类独立训练循环、无裁剪原尺寸对齐、FP32 线性注意力收缩及隔离进程评测框架均重新工程实现并通过单元测试验证。
- **AI 辅助声明**：工程脚手架、防泄露单元测试、Kaggle 云端批处理脚本及图表绘制脚本使用了 AI 编程助手辅助生成；核心算法公式、网络架构及全部实测日志均经过人工逐行核验。
