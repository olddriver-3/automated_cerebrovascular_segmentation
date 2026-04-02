# Automated Cerebrovascular Segmentation

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

TOF-MRA（时间飞跃法磁共振血管造影）脑血管自动分割项目，基于论文 *"A comparative analysis framework of 3T and 7T TOF-MRA based on automated cerebrovascular segmentation"* (Computerized Medical Imaging and Graphics, 2021) 实现。

## 功能特点

- **完整的脑血管分割流程** - 从原始MRA图像到血管分割结果
- **直方图匹配** - 将输入图像匹配到参考直方图分布，确保参数一致性
- **NAFSM去噪** - 噪声自适应模糊切换中值滤波器
- **多尺度血管增强** - 支持Frangi方法和改进方法
- **自动骨架提取** - 3D形态学细化算法
- **区域生长分割** - 自动种子点检测
- **骨架图结构转换** - 将血管骨架转换为带权图结构（GraphML格式）
- **血管半径计算** - 基于形态学膨胀+Dice峰值的自适应半径计算
- **GPU加速支持** - 可选的CUDA加速（通过CuPy）
- **质量评估指标** - BBC、CNR、SNR等图像质量指标
- **血管形态学分析** - 血管总体积、宏观/微观平均直径、小血管指标等
- **脑提取** - 支持antspynet脑提取
- **对比分析** - 支持3T/7T/7T-like多组数据对比分析

## 项目结构

```
automated_cerebrovascular_segmentation/
├── cerebrovascular_segmentation.py    # 核心算法模块
├── skeleton_to_graph.py               # 骨架图结构转换模块
├── pipeline.py                        # 完整处理流水线
├── compare_analysis.py                # 对比分析脚本
├── generate_histogram.py              # 直方图生成工具
├── train_data_histogram.pkl           # 参考直方图文件
├── example_usage.py                   # 基本使用示例
├── nrrd_segmentation_example.py       # NRRD文件处理示例
├── test.nrrd                          # 测试数据
├── debug_script/                      # 调试和测试脚本
│   ├── quick_test.py
│   └── test_vessel_segmentation.py
└── output/                            # 输出结果目录
```

## 安装

### 基本依赖

```bash
pip install numpy scipy scikit-image matplotlib networkx
```

### 可选依赖

```bash
# NRRD文件支持
pip install pynrrd

# NIfTI文件支持
pip install nibabel

# GPU加速（需要CUDA）
pip install cupy-cuda12x

# 脑提取（antspynet）
pip install antspyx
pip install antspynet

# 直方图生成
pip install ants tqdm
```

## 快速开始

### 使用Pipeline处理NIfTI文件

```bash
# 处理单个文件（默认启用直方图匹配）
python pipeline.py input.nii.gz output/

# 处理整个文件夹
python pipeline.py test_data test_output

# 禁用直方图匹配
python pipeline.py input.nii.gz output/ --no-histogram-matching

# 使用自定义参考直方图
python pipeline.py input.nii.gz output/ --reference-histogram custom_hist.pkl

# 强制重新处理（跳过已完成的样本）
python pipeline.py test_data test_output --force
```

### Python API使用

```python
from pipeline import run_pipeline

# 默认启用直方图匹配
results = run_pipeline("input.nii.gz", "output/")

# 禁用直方图匹配
results = run_pipeline("input.nii.gz", "output/", histogram_matching=False)

# 使用自定义参考直方图
results = run_pipeline("input.nii.gz", "output/", 
                       reference_histogram_path="custom_hist.pkl")

# 获取处理结果
result = results[0]
print(f"Segmentation: {result['mask_path']}")
print(f"Skeleton: {result['skeleton_path']}")
print(f"Graph: {result['graph_path']}")
print(f"Metrics: {result['metrics_path']}")
print(f"Radius Distribution: {result['radius_distribution_path']}")
```

### 基本分割使用

```python
from cerebrovascular_segmentation import algorithm1_cerebrovascular_segmentation

# 运行脑血管分割（默认启用直方图匹配）
result = algorithm1_cerebrovascular_segmentation(
    mra_data,
    params={
        'denoise': False,
        'sigmas': [1, 3],
        'tau': 0.6,
        'threshold': 0.4,
        'enhancement_method': 'improved',
        'histogram_matching': True,
        'reference_histogram_path': 'train_data_histogram.pkl',
        'verbose': True
    }
)

# 获取分割结果
vessel_segmentation = result['segmentation']
skeleton = result['skeleton']
```

### 骨架图结构转换

```python
from skeleton_to_graph import skeleton_to_graph, compute_graph_statistics

# 将骨架转换为图结构（包含半径计算）
graph = skeleton_to_graph(skeleton, voxel_size=(0.5, 0.5, 0.5), segmentation=vessel_segmentation)

# 获取节点和边
nodes = graph['nodes']  # {坐标: 类型('endpoint'或'branch_point')}
edges = graph['edges']  # [(node1, node2, weight, path, radius), ...]

# 计算图统计信息
stats = compute_graph_statistics(skeleton, voxel_size=(0.5, 0.5, 0.5), segmentation=vessel_segmentation)
print(f"Nodes: {stats['num_nodes']}")
print(f"Edges: {stats['num_edges']}")
print(f"Total length: {stats['total_edge_length']:.2f} mm")
print(f"Microscopic avg radius: {stats['avg_radius']:.4f} mm")
print(f"Min 10% avg radius: {stats['min_10pct_avg_radius_mm']:.4f} mm")
print(f"Max 10% avg radius: {stats['max_10pct_avg_radius_mm']:.4f} mm")
```

### 对比分析

```python
# 运行对比分析（比较3T、7T、7T-like三组数据）
python compare_analysis.py
```

对比分析生成：
- 统计报告（含离群值检测）
- 箱线图、柱状图、配对图
- 综合对比图（期刊标准，中文标注）

## 算法流程

### Algorithm 1: 脑血管自动分割

```
输入TOF-MRA图像
       ↓
  直方图匹配（可选）
       ↓
  NAFSM去噪预处理
       ↓
多尺度Hessian血管增强
       ↓
    阈值二值化
       ↓
    骨架提取
       ↓
  自动种子点检测
       ↓
   区域生长分割
       ↓
  输出分割结果
```

### Algorithm 2: 非血管组织分割

```
输入MRA图像 + 血管分割结果
           ↓
     antspynet脑提取（或阈值处理）
           ↓
  减去血管区域得到非血管脑组织
           ↓
     非脑区域作为噪声区域
           ↓
       输出分割结果
```

### 骨架图结构转换

```
输入3D血管骨架
       ↓
  识别节点（6-连通性分析）
       ↓
    追踪边路径
       ↓
  计算边权重（物理长度）
       ↓
  计算边半径（形态学膨胀+Dice峰值）
       ↓
  输出图结构（GraphML格式）
```

## 参数说明

### Algorithm 1 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `denoise` | False | 是否应用去噪 |
| `denoise_window_size` | 1 | 去噪窗口大小 |
| `denoise_max_iterations` | 0 | 去噪最大迭代次数 |
| `sigmas` | [1, 3] | 多尺度增强的尺度参数 |
| `tau` | 0.6 | 改进增强函数的截止阈值 |
| `threshold` | 0.4 | 二值化阈值 |
| `min_skeleton_area` | 10 | 骨架区域最小面积 |
| `region_threshold_low` | 0.5 | 区域生长下阈值倍数 |
| `region_threshold_high` | 10 | 区域生长上阈值倍数 |
| `region_max_iterations` | 1000000 | 区域生长最大迭代次数 |
| `enhancement_method` | 'improved' | 增强方法 ('improved' 或 'frangi') |
| `frangi_alpha` | 0.5 | Frangi参数alpha |
| `frangi_k` | 500 | Frangi参数k |
| `histogram_matching` | True | 是否应用直方图匹配 |
| `reference_histogram_path` | 'train_data_histogram.pkl' | 参考直方图文件路径 |

### Algorithm 2 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `brain_threshold_low` | 0.0 | 脑组织下阈值（回退方案） |
| `brain_threshold_high` | 1.0 | 脑组织上阈值（回退方案） |
| `use_antspynet` | True | 是否使用antspynet脑提取 |

## 输出文件

Pipeline处理后会生成以下文件：

| 文件 | 说明 |
|------|------|
| `*_segmentation_mask.nii.gz` | 血管分割掩膜 |
| `*_skeleton.nii.gz` | 血管骨架 |
| `*_graph.graphml` | 骨架图结构（GraphML格式） |
| `*_metrics.json` | 处理指标和统计信息 |
| `*_radius_distribution.json` | 血管半径分布数据 |
| `*_radius_distribution.png` | 血管半径分布图 |
| `pipeline_summary.json` | 批量处理汇总（处理文件夹时） |

## 输出指标

### 图像质量指标

| 指标 | 公式 | 说明 |
|------|------|------|
| BBC | (Mean_vessel - Mean_nonvessel) / Mean_nonvessel | 血管背景对比度 |
| CNR | (Mean_vessel - Mean_nonvessel) / Std_noise | 对比噪声比 |
| SNR | Mean_vessel / Std_noise | 信噪比 |

### 血管指标

| 指标 | 说明 |
|------|------|
| 血管总体积 (mm³) | 血管体素数 × 体素体积 |
| 血管宏观平均直径 (mm) | 基于体积和骨架长度计算：D = V / (π × L) |
| 小血管体积 (mm³) | 半径 < 0.64mm 的血管总体积 |
| 小血管表面积 (mm²) | 半径 < 0.64mm 的血管总表面积 |
| 最小10%血管平均半径 (mm) | 半径最小的10%血管段的平均半径 |
| 最大10%血管平均半径 (mm) | 半径最大的10%血管段的平均半径 |
| 血管总长度 (mm) | 所有边的总长度 |
| 微观平均半径 (mm) | 基于形态学膨胀+Dice峰值计算的平均半径 |

### 血管图指标

| 指标 | 说明 |
|------|------|
| num_nodes | 节点总数 |
| num_endpoints | 端点数量 |
| num_branch_points | 分支点数量 |
| num_edges | 边数量 |

## 直方图匹配

### 原理

直方图匹配通过累积分布函数（CDF）将输入图像的灰度分布映射到参考分布，确保不同来源的图像具有相似的灰度特性，从而使算法参数具有更好的泛化性。

### 生成参考直方图

```bash
# 从训练数据生成参考直方图
python generate_histogram.py --input train_data/ --output train_data_histogram.pkl
```

```python
# 或使用Python API
from generate_histogram import generate_histogram_from_directory, save_histogram

hist, files = generate_histogram_from_directory('train_data/', bins=256)
save_histogram(hist, 'train_data_histogram.pkl')
```

## 血管半径计算

### 方法原理

采用形态学膨胀+Dice峰值方法计算每段血管的平均半径：

1. 对骨骼路径创建初始掩码
2. 迭代进行形态学膨胀
3. 每次膨胀后计算与血管分割结果的Dice系数
4. 取Dice系数首次达到峰值时的膨胀体作为血管段体积
5. 根据圆柱体模型计算半径：r = √(V / (π × L))

### 优化策略

为减少计算时间，对每段血管：
1. 计算路径的6方向边界
2. 边界外扩padding个体素
3. 裁剪patch，在patch上进行膨胀和Dice计算

### 宏观 vs 微观平均直径

| 指标 | 计算方法 | 说明 |
|------|---------|------|
| 血管宏观平均直径 | D = V_total / (π × L_total) | 基于总体积和骨架长度 |
| 微观平均半径 | 形态学膨胀+Dice峰值 | 基于每条边的局部半径计算 |

## 节点识别算法

使用6-连通性分析26邻域的连通域数量：

| 连通域数量 | 节点类型 | 说明 |
|-----------|---------|------|
| 1 | 端点 | 路径终点，只有一个方向有血管 |
| 2 | 路径点 | 直线或曲线上的点（不记录） |
| ≥3 | 分支点 | 血管分支处 |

## 对比分析

### 数据组织结构

```
test_compare/
├── 3T/                    # 对照组
│   ├── 41/
│   │   ├── 41_metrics.json
│   │   └── ...
│   └── ...
├── 7T/                    # 真实7T图像
│   └── ...
└── 7T_like/               # 伪7T图像
    └── ...
```

### 分析输出

| 文件 | 说明 |
|------|------|
| `statistical_report.txt` | 统计报告（含离群值检测） |
| `*_boxplot.png` | 箱线图 |
| `*_bar.png` | 柱状图 |
| `*_paired.png` | 配对图 |
| `quality_metrics_combined.png` | 图像质量指标综合图 |
| `vessel_metrics_combined.png` | 血管指标综合图（2×4） |
| `graph_metrics_combined.png` | 血管图指标综合图 |

## 参考文献

J. Liu, F. Chen, X. Wang, X. Zhang, K. Sun, R. Xue, et al., "A comparative analysis framework of 3T and 7T TOF-MRA based on automated cerebrovascular segmentation," *Computerized Medical Imaging and Graphics*, vol. 89, p. 101830, 2021.

**DOI:** [https://doi.org/10.1016/j.compmedimag.2020.101830](https://doi.org/10.1016/j.compmedimag.2020.101830)

```bibtex
@article{liu2021comparative,
  title={A comparative analysis framework of 3T and 7T TOF-MRA based on automated cerebrovascular segmentation},
  author={Liu, Jiaqi and Chen, Fei and Wang, Xin and Zhang, Xiang and Sun, Kai and Xue, Rui and others},
  journal={Computerized Medical Imaging and Graphics},
  volume={89},
  pages={101830},
  year={2021},
  publisher={Elsevier},
  doi={10.1016/j.compmedimag.2020.101830}
}
```
