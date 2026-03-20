# Automated Cerebrovascular Segmentation

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

TOF-MRA（时间飞跃法磁共振血管造影）脑血管自动分割项目，基于论文 *"A comparative analysis framework of 3T and 7T TOF-MRA based on automated cerebrovascular segmentation"* (Computerized Medical Imaging and Graphics, 2021) 实现。

## 功能特点

- **完整的脑血管分割流程** - 从原始MRA图像到血管分割结果
- **NAFSM去噪** - 噪声自适应模糊切换中值滤波器
- **多尺度血管增强** - 支持Frangi方法和改进方法
- **自动骨架提取** - 3D形态学细化算法
- **区域生长分割** - 自动种子点检测
- **骨架图结构转换** - 将血管骨架转换为带权图结构
- **GPU加速支持** - 可选的CUDA加速（通过CuPy）
- **质量评估指标** - BBC、CNR、SNR等图像质量指标
- **血管形态学分析** - 血管直径、长度、分支数计算

## 项目结构

```
automated_cerebrovascular_segmentation/
├── cerebrovascular_segmentation.py    # 核心算法模块
├── skeleton_to_graph.py               # 骨架图结构转换模块
├── pipeline.py                        # 完整处理流水线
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
pip install numpy scipy scikit-image matplotlib
```

### 可选依赖

```bash
# NRRD文件支持
pip install pynrrd

# NIfTI文件支持
pip install nibabel

# GPU加速（需要CUDA）
pip install cupy-cuda12x
```

## 快速开始

### 使用Pipeline处理NIfTI文件

```bash
# 处理单个文件
python pipeline.py input.nii.gz output/

# 处理整个文件夹
python pipeline.py test_data test_output
```

### Python API使用

```python
from pipeline import run_pipeline

# 处理单个文件或文件夹
results = run_pipeline("input.nii.gz", "output/", verbose=True)

# 获取处理结果
result = results[0]
print(f"Segmentation: {result['mask_path']}")
print(f"Skeleton: {result['skeleton_path']}")
print(f"Graph: {result['graph_path']}")
print(f"Metrics: {result['metrics_path']}")
```

### 基本分割使用

```python
from cerebrovascular_segmentation import algorithm1_cerebrovascular_segmentation

# 运行脑血管分割
result = algorithm1_cerebrovascular_segmentation(
    mra_data,
    params={
        'denoise': False,
        'sigmas': [1, 3],
        'tau': 0.5,
        'threshold': 0.3,
        'enhancement_method': 'improved',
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

# 将骨架转换为图结构
graph = skeleton_to_graph(skeleton, voxel_size=(0.5, 0.5, 0.5))

# 获取节点和边
nodes = graph['nodes']  # {坐标: 类型('endpoint'或'branch_point')}
edges = graph['edges']  # [(node1, node2, weight, path), ...]

# 计算图统计信息
stats = compute_graph_statistics(skeleton, voxel_size=(0.5, 0.5, 0.5))
print(f"Nodes: {stats['num_nodes']}")
print(f"Edges: {stats['num_edges']}")
print(f"Total length: {stats['total_edge_length']:.2f} mm")
```

### 完整流程

```python
from cerebrovascular_segmentation import run_complete_pipeline

# 运行完整流程（包含指标计算）
results = run_complete_pipeline(
    mra_data, 
    voxel_size=(0.5, 0.5, 0.5),
    verbose=True
)

# 访问结果
segmentation = results['segmentation']['segmentation']
metrics = results['metrics']
print(f"BBC: {metrics['bbc']:.4f}")
print(f"CNR: {metrics['cnr']:.4f}")
print(f"SNR: {metrics['snr']:.4f}")
```

## 算法流程

### Algorithm 1: 脑血管自动分割

```
输入TOF-MRA图像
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
     阈值处理得到脑区域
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
  识别节点（端点和分支点）
       ↓
    追踪边路径
       ↓
  计算边权重（物理长度）
       ↓
  输出图结构（节点+边+邻接表）
```

## 参数说明

### Algorithm 1 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `denoise` | False | 是否应用去噪 |
| `denoise_window_size` | 1 | 去噪窗口大小 |
| `denoise_max_iterations` | 0 | 去噪最大迭代次数 |
| `sigmas` | [1, 3] | 多尺度增强的尺度参数 |
| `tau` | 0.5 | 改进增强函数的截止阈值 |
| `threshold` | 0.3 | 二值化阈值 |
| `min_skeleton_area` | 10 | 骨架区域最小面积 |
| `region_threshold_low` | 0.4 | 区域生长下阈值倍数 |
| `region_threshold_high` | 10 | 区域生长上阈值倍数 |
| `region_max_iterations` | 1000000 | 区域生长最大迭代次数 |
| `enhancement_method` | 'improved' | 增强方法 ('improved' 或 'frangi') |
| `frangi_alpha` | 0.5 | Frangi参数alpha |
| `frangi_k` | 500 | Frangi参数k |

### Algorithm 2 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `brain_threshold_low` | 0.0 | 脑组织下阈值 |
| `brain_threshold_high` | 1.0 | 脑组织上阈值 |

## GPU加速

项目支持使用CuPy进行GPU加速：

```python
# 自动检测并使用GPU
result = algorithm1_cerebrovascular_segmentation(mra_data)

# 强制使用GPU
result = algorithm1_cerebrovascular_segmentation(mra_data, use_gpu=True)

# 强制使用CPU
result = algorithm1_cerebrovascular_segmentation(mra_data, use_gpu=False)
```

备注：8G的GPU内存对于NAFSM去噪预处理是足够的，但是对于Hessian矩阵增强是不够的，按需在代码中调整。

## 输出文件

Pipeline处理后会生成以下文件：

| 文件 | 说明 |
|------|------|
| `*_segmentation_mask.nii.gz` | 血管分割掩膜 |
| `*_skeleton.nii.gz` | 血管骨架 |
| `*_graph.json` | 骨架图结构（JSON格式） |
| `*_metrics.json` | 处理指标和统计信息 |
| `pipeline_summary.json` | 批量处理汇总（处理文件夹时） |

## 输出指标

### 图像质量指标

| 指标 | 公式 | 说明 |
|------|------|------|
| BBC | (Mean_vessel - Mean_nonvessel) / Mean_nonvessel | 血管背景对比度 |
| CNR | (Mean_vessel - Mean_nonvessel) / Std_noise | 对比噪声比 |
| SNR | Mean_vessel / Std_noise | 信噪比 |

### 血管形态学指标

| 指标 | 说明 |
|------|------|
| Vessel Voxels | 血管体素数量 |
| Skeleton Voxels | 骨架体素数量 |
| Vessel Diameter | 血管平均直径 |
| Vessel Length | 血管总长度 |

### 图结构指标

| 指标 | 说明 |
|------|------|
| num_nodes | 节点总数 |
| num_endpoints | 端点数量 |
| num_branch_points | 分支点数量 |
| num_edges | 边数量 |
| total_edge_length | 边总长度 (mm) |
| avg_edge_length | 平均边长度 (mm) |
| avg_degree | 平均节点度 |

## 图结构JSON格式

```json
{
  "nodes": {
    "num_nodes": 100,
    "coordinates": [[z, y, x], ...],
    "types": ["endpoint", "branch_point", ...]
  },
  "edges": {
    "format": "COO",
    "num_edges": 150,
    "sparse_matrix": [
      {"source": 0, "target": 1, "weight": 5.2},
      ...
    ]
  }
}
```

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
