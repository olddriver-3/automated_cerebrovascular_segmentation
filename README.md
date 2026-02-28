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
- **GPU加速支持** - 可选的CUDA加速（通过CuPy）
- **质量评估指标** - BBC、CNR、SNR等图像质量指标
- **血管形态学分析** - 血管直径、长度、分支数计算

## 项目结构

```
automated_cerebrovascular_segmentation/
├── cerebrovascular_segmentation.py    # 核心算法模块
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

### 基本使用

```python
from cerebrovascular_segmentation import algorithm1_cerebrovascular_segmentation

# 加载MRA数据（3D numpy数组）
# mra_data = ...

# 运行脑血管分割
result = algorithm1_cerebrovascular_segmentation(
    mra_data,
    denoise=True,
    sigmas=[1.0, 2.0],
    tau=0.5,
    threshold=0.3,
    enhancement_method='improved',
    verbose=True
)

# 获取分割结果
vessel_segmentation = result['segmentation']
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

### 从NRRD文件处理

```bash
python nrrd_segmentation_example.py --nrrd path/to/mra_data.nrrd --output ./output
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

## 参数说明

### Algorithm 1 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `denoise` | True | 是否应用去噪 |
| `denoise_window_size` | 10 | 去噪窗口大小 |
| `sigmas` | [1, 5] | 多尺度增强的尺度参数 |
| `tau` | 0.5 | 改进增强函数的截止阈值 |
| `threshold` | 0.5 | 二值化阈值 |
| `enhancement_method` | 'improved' | 增强方法 ('improved' 或 'frangi') |

### Algorithm 2 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `brain_threshold_low` | 0.05 | 脑组织下阈值 |
| `brain_threshold_high` | 0.95 | 脑组织上阈值 |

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
备注：8G的GPU内存对于NAFSM去噪预处理是足够的，但是对于Hessian矩阵增强是不够的，按需在代码中调整
## 输出指标

| 指标 | 说明 |
|------|------|
| BBC | 血管背景对比度 (Blood-Background Contrast) |
| CNR | 对比噪声比 (Contrast-to-Noise Ratio) |
| SNR | 信噪比 (Signal-to-Noise Ratio) |
| Vessel Diameter | 血管平均直径 |
| Vessel Length | 血管总长度 |
| Branches Number | 血管分支数 |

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

