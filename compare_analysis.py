"""
3T vs 7T vs 7T-like 脑血管分割对比分析

对比三组数据的指标差异：
- 3T: 对照组（3T MRA图像）
- 7T: 真实7T MRA图像
- 7T-like: 基于3T生成的伪7T图像
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

def load_all_metrics(base_path):
    """
    加载所有metrics数据
    
    Returns:
    --------
    data : dict
        {'3T': {...}, '7T': {...}, '7T_like': {...}}
    """
    data = {
        '3T': {},
        '7T': {},
        '7T_like': {}
    }
    
    for group in ['3T', '7T', '7T_like']:
        group_path = Path(base_path) / group
        if not group_path.exists():
            continue
            
        for subject_dir in group_path.iterdir():
            if not subject_dir.is_dir():
                continue
            
            subject_name = subject_dir.name
            metrics_files = list(subject_dir.glob('*_metrics.json'))
            
            if metrics_files:
                metrics_path = metrics_files[0]
                try:
                    with open(metrics_path, 'r', encoding='utf-8') as f:
                        metrics = json.load(f)
                    data[group][subject_name] = metrics
                except Exception as e:
                    print(f"Error loading {metrics_path}: {e}")
    
    return data


def extract_metrics_array(data, metric_path):
    """
    提取指定指标为数组
    
    Parameters:
    -----------
    data : dict
        原始数据
    metric_path : str
        指标路径，如 'quality_metrics.bbc'
        
    Returns:
    --------
    values : dict
        {'3T': [...], '7T': [...], '7T_like': [...]}
    subject_names : dict
        {'3T': [...], '7T': [...], '7T_like': [...]}
    """
    values = {'3T': [], '7T': [], '7T_like': []}
    subject_names = {'3T': [], '7T': [], '7T_like': []}
    
    if metric_path == 'vessel_metrics.vessel_volume_mm3':
        for group in ['3T', '7T', '7T_like']:
            for subject_name, metrics in data[group].items():
                try:
                    vessel_voxels = metrics['vessel_metrics']['vessel_voxels']
                    voxel_size = metrics['voxel_size_mm']
                    voxel_volume = voxel_size[0] * voxel_size[1] * voxel_size[2]
                    vessel_volume = vessel_voxels * voxel_volume
                    values[group].append(vessel_volume)
                    subject_names[group].append(subject_name)
                except (KeyError, TypeError):
                    pass
        for group in values:
            values[group] = np.array(values[group])
        return values, subject_names
    
    if metric_path == 'vessel_metrics.avg_diameter_mm':
        for group in ['3T', '7T', '7T_like']:
            for subject_name, metrics in data[group].items():
                try:
                    vessel_voxels = metrics['vessel_metrics']['vessel_voxels']
                    skeleton_voxels = metrics['vessel_metrics']['skeleton_voxels']
                    voxel_size = metrics['voxel_size_mm']
                    voxel_volume = voxel_size[0] * voxel_size[1] * voxel_size[2]
                    avg_voxel_size = (voxel_size[0] + voxel_size[1] + voxel_size[2]) / 3.0
                    
                    V_t = vessel_voxels * voxel_volume
                    L_t = skeleton_voxels * avg_voxel_size
                    
                    if L_t > 0:
                        D_a = V_t / (np.pi * L_t)
                    else:
                        D_a = 0.0
                    
                    values[group].append(D_a)
                    subject_names[group].append(subject_name)
                except (KeyError, TypeError):
                    pass
        for group in values:
            values[group] = np.array(values[group])
        return values, subject_names
    
    path_parts = metric_path.split('.')
    
    for group in ['3T', '7T', '7T_like']:
        for subject_name, metrics in data[group].items():
            try:
                value = metrics
                for part in path_parts:
                    value = value[part]
                values[group].append(value)
                subject_names[group].append(subject_name)
            except (KeyError, TypeError):
                pass
    
    for group in values:
        values[group] = np.array(values[group])
    
    return values, subject_names


def compute_statistics(values):
    """
    计算统计量
    
    Returns:
    --------
    stats_dict : dict
        统计结果
    """
    stats_dict = {}
    
    for group in ['3T', '7T', '7T_like']:
        v = values[group]
        if len(v) > 0:
            stats_dict[group] = {
                'mean': np.mean(v),
                'std': np.std(v),
                'median': np.median(v),
                'min': np.min(v),
                'max': np.max(v),
                'n': len(v)
            }
        else:
            stats_dict[group] = None
    
    return stats_dict


def perform_statistical_tests(values):
    """
    执行统计检验
    
    Returns:
    --------
    results : dict
        统计检验结果
    """
    results = {}
    
    v_3t = values['3T']
    v_7t = values['7T']
    v_7t_like = values['7T_like']
    
    if len(v_3t) > 1 and len(v_7t) > 1:
        stat, p = stats.ttest_rel(v_3t, v_7t)
        results['3T_vs_7T'] = {'statistic': stat, 'p_value': p, 'significant': p < 0.05}
    
    if len(v_3t) > 1 and len(v_7t_like) > 1:
        stat, p = stats.ttest_rel(v_3t, v_7t_like)
        results['3T_vs_7T_like'] = {'statistic': stat, 'p_value': p, 'significant': p < 0.05}
    
    if len(v_7t) > 1 and len(v_7t_like) > 1:
        stat, p = stats.ttest_rel(v_7t, v_7t_like)
        results['7T_vs_7T_like'] = {'statistic': stat, 'p_value': p, 'significant': p < 0.05}
    
    return results


def plot_boxplot_comparison(values, title, ylabel, save_path):
    """
    绘制箱线图对比
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    labels = ['3T', '7T', '7T-like']
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    
    data_to_plot = [values['3T'], values['7T'], values['7T_like']]
    
    bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True, widths=0.6,
                    flierprops={'marker': 'o', 'markerfacecolor': 'none', 
                               'markeredgecolor': 'black', 'markersize': 6})
    
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    for element in ['whiskers', 'caps']:
        for line in bp[element]:
            line.set_color('black')
            line.set_linewidth(1.5)
    
    for median in bp['medians']:
        median.set_color('black')
        median.set_linewidth(2)
    
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  Saved: {save_path}")


def plot_bar_comparison(stats_dict, title, ylabel, save_path):
    """
    绘制柱状图对比（均值±标准差）
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    labels = ['3T', '7T', '7T-like']
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    
    means = []
    stds = []
    for group in ['3T', '7T', '7T_like']:
        if stats_dict[group] is not None:
            means.append(stats_dict[group]['mean'])
            stds.append(stats_dict[group]['std'])
        else:
            means.append(0)
            stds.append(0)
    
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor='black', 
                   linewidth=1.5, alpha=0.7, error_kw={'linewidth': 1.5})
    
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.02*max(means),
                f'{mean:.2f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  Saved: {save_path}")


def plot_paired_comparison(values, title, ylabel, save_path):
    """
    绘制配对对比图
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    
    pairs = [
        ('3T', '7T', '3T vs 7T'),
        ('3T', '7T_like', '3T vs 7T-like'),
        ('7T', '7T_like', '7T vs 7T-like')
    ]
    
    colors_pair = [('#3498db', '#e74c3c'), ('#3498db', '#2ecc71'), ('#e74c3c', '#2ecc71')]
    
    for ax, (g1, g2, pair_title), (c1, c2) in zip(axes, pairs, colors_pair):
        v1 = values[g1]
        v2 = values[g2]
        
        min_len = min(len(v1), len(v2))
        if min_len == 0:
            ax.text(0.5, 0.5, '无数据', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(pair_title)
            continue
        
        v1 = v1[:min_len]
        v2 = v2[:min_len]
        
        for i in range(min_len):
            ax.plot([1, 2], [v1[i], v2[i]], 'o-', color='gray', alpha=0.3, markersize=4)
        
        ax.scatter(np.ones(min_len), v1, color=c1, s=50, alpha=0.7, label=g1, edgecolor='black', zorder=3)
        ax.scatter(np.ones(min_len)*2, v2, color=c2, s=50, alpha=0.7, label=g2, edgecolor='black', zorder=3)
        
        mean1, mean2 = np.mean(v1), np.mean(v2)
        ax.plot([1, 2], [mean1, mean2], 'k--', linewidth=2, marker='D', markersize=8)
        
        ax.set_xticks([1, 2])
        ax.set_xticklabels([g1, g2])
        ax.set_ylabel(ylabel)
        ax.set_title(pair_title)
        ax.grid(True, alpha=0.3, axis='y')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  Saved: {save_path}")


def plot_radar_comparison(stats_dict, metrics_info, title, save_path):
    """
    绘制雷达图对比
    """
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    labels = [info['label'] for info in metrics_info]
    num_vars = len(labels)
    
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    
    colors = {'3T': '#3498db', '7T': '#e74c3c', '7T_like': '#2ecc71'}
    
    for group in ['3T', '7T', '7T_like']:
        if stats_dict[group] is None:
            continue
        
        values = []
        for info in metrics_info:
            metric_path = info['path']
            path_parts = metric_path.split('.')
            
            v = stats_dict[group]
            for part in path_parts:
                v = v[part] if part in v else 0
            
            if info.get('normalize', False):
                max_val = info.get('max_val', 1)
                v = v / max_val * 100
            
            values.append(v)
        
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=group, color=colors[group])
        ax.fill(angles, values, alpha=0.25, color=colors[group])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_title(title, y=1.08)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  Saved: {save_path}")


def plot_combined_comparison(values_dict, title, save_path, ylabels=None, rows=None, cols=None):
    """
    绘制多指标综合对比图
    
    Parameters:
    -----------
    values_dict : dict
        {metric_name: values} 其中values包含ylabel信息
    title : str
        图表标题
    save_path : str
        保存路径
    ylabels : dict, optional
        {metric_name: ylabel} 字典
    rows : int, optional
        行数
    cols : int, optional
        列数
    """
    n_metrics = len(values_dict)
    
    if rows is None or cols is None:
        n_cols = 3
        n_rows = (n_metrics + n_cols - 1) // n_cols
    else:
        n_cols = cols
        n_rows = rows
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    
    if n_rows == 1 and n_cols == 1:
        axes = [axes]
    elif n_rows == 1 or n_cols == 1:
        axes = axes.flatten() if n_metrics > 1 else [axes]
    else:
        axes = axes.flatten()
    
    labels = ['3T', '7T', '7T-like']
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    
    for i, (metric_name, values) in enumerate(values_dict.items()):
        ax = axes[i]
        
        data_to_plot = [values['3T'], values['7T'], values['7T_like']]
        
        bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True, widths=0.6)
        
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        for element in ['whiskers', 'caps']:
            for line in bp[element]:
                line.set_color('black')
                line.set_linewidth(1.5)
        
        for median in bp['medians']:
            median.set_color('black')
            median.set_linewidth(2)
        
        ax.set_title(metric_name)
        
        if ylabels and metric_name in ylabels:
            ax.set_ylabel(ylabels[metric_name])
        
        ax.grid(True, alpha=0.3, axis='y')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    for i in range(n_metrics, len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  Saved: {save_path}")


def detect_outliers(values, subject_names):
    """
    检测离群值（使用IQR方法）
    
    Parameters:
    -----------
    values : array
        数值数组
    subject_names : list
        对应的样本名
        
    Returns:
    --------
    outliers : list
        离群值样本名列表
    """
    if len(values) == 0:
        return []
    
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    outliers = []
    for i, v in enumerate(values):
        if v < lower_bound or v > upper_bound:
            outliers.append((subject_names[i], v))
    
    return outliers


def generate_statistical_report(data, output_path):
    """
    生成统计报告
    """
    metrics_to_analyze = [
        ('quality_metrics.bbc', 'BBC', '血管背景对比度'),
        ('quality_metrics.cnr', 'CNR', '对比噪声比'),
        ('quality_metrics.snr', 'SNR', '信噪比'),
        ('vessel_metrics.vessel_volume_mm3', '血管总体积', '血管总体积 (mm³)'),
        ('vessel_metrics.avg_diameter_mm', '血管宏观平均直径', '血管宏观平均直径 (mm)'),
        ('vessel_metrics.small_vessel_volume_mm3', '小血管体积', '小血管体积 (mm³)'),
        ('vessel_metrics.small_vessel_surface_mm2', '小血管表面积', '小血管表面积 (mm²)'),
        ('graph_metrics.total_edge_length_mm', '总边长度', '总边长度 (mm)'),
        ('graph_metrics.avg_radius_mm', '微观平均半径', '微观平均半径 (mm)'),
        ('graph_metrics.min_10pct_avg_radius_mm', '最小10%血管平均半径', '最小10%血管平均半径 (mm)'),
        ('graph_metrics.max_10pct_avg_radius_mm', '最大10%血管平均半径', '最大10%血管平均半径 (mm)'),
        ('graph_metrics.num_nodes', '节点数', '节点数'),
        ('graph_metrics.num_branch_points', '分支点数', '分支点数'),
        ('graph_metrics.num_edges', '边数', '边数')
    ]
    
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("3T vs 7T vs 7T-like 脑血管分割对比分析报告")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    for group in ['3T', '7T', '7T_like']:
        report_lines.append(f"{group}组样本数: {len(data[group])}")
    report_lines.append("")
    
    for metric_path, metric_name, metric_desc in metrics_to_analyze:
        values, subject_names = extract_metrics_array(data, metric_path)
        stats_dict = compute_statistics(values)
        test_results = perform_statistical_tests(values)
        
        report_lines.append("-" * 60)
        report_lines.append(f"指标: {metric_name} ({metric_desc})")
        report_lines.append("-" * 60)
        
        for group in ['3T', '7T', '7T_like']:
            if stats_dict[group] is not None:
                s = stats_dict[group]
                report_lines.append(f"  {group}: 均值={s['mean']:.4f}, 标准差={s['std']:.4f}, "
                                   f"中位数={s['median']:.4f}, n={s['n']}")
        
        report_lines.append("")
        report_lines.append("  统计检验 (配对t检验):")
        for comparison, result in test_results.items():
            sig_mark = "***" if result['p_value'] < 0.001 else ("**" if result['p_value'] < 0.01 else ("*" if result['p_value'] < 0.05 else ""))
            report_lines.append(f"    {comparison}: t={result['statistic']:.4f}, p={result['p_value']:.4f} {sig_mark}")
        
        report_lines.append("")
        report_lines.append("  离群值检测 (IQR方法):")
        has_outliers = False
        for group in ['3T', '7T', '7T_like']:
            outliers = detect_outliers(values[group], subject_names[group])
            if outliers:
                has_outliers = True
                outlier_str = ", ".join([f"{name}({v:.4f})" for name, v in outliers])
                report_lines.append(f"    {group}: {outlier_str}")
        if not has_outliers:
            report_lines.append("    无离群值")
        
        report_lines.append("")
    
    report_lines.append("=" * 80)
    report_lines.append("注: * p<0.05, ** p<0.01, *** p<0.001")
    report_lines.append("=" * 80)
    
    report_text = "\n".join(report_lines)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"\n统计报告已保存: {output_path}")
    print(report_text)
    
    return report_text


def main():
    base_path = r"D:\project\TOF_3T_2_7T_new\test_compare"
    output_dir = Path(base_path) / "analysis_results2"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("开始加载metrics数据...")
    print("=" * 60)
    
    data = load_all_metrics(base_path)
    
    print(f"3T组: {len(data['3T'])} 个样本")
    print(f"7T组: {len(data['7T'])} 个样本")
    print(f"7T-like组: {len(data['7T_like'])} 个样本")
    
    print("\n" + "=" * 60)
    print("生成统计报告...")
    print("=" * 60)
    
    report_path = output_dir / "statistical_report.txt"
    generate_statistical_report(data, report_path)
    
    print("\n" + "=" * 60)
    print("生成对比图表...")
    print("=" * 60)
    
    metrics_to_plot = [
        ('quality_metrics.bbc', 'BBC (血管背景对比度)', 'BBC'),
        ('quality_metrics.cnr', 'CNR (对比噪声比)', 'CNR'),
        ('quality_metrics.snr', 'SNR (信噪比)', 'SNR'),
        ('vessel_metrics.vessel_volume_mm3', '血管总体积', r'体积 (mm$^3$)'),
        ('vessel_metrics.avg_diameter_mm', '血管宏观平均直径', r'直径 (mm)'),
        ('vessel_metrics.small_vessel_volume_mm3', '小血管体积', r'体积 (mm$^3$)'),
        ('vessel_metrics.small_vessel_surface_mm2', '小血管表面积', r'表面积 (mm$^2$)'),
        ('graph_metrics.min_10pct_avg_radius_mm', '最小10%血管平均半径', r'半径 (mm)'),
        ('graph_metrics.max_10pct_avg_radius_mm', '最大10%血管平均半径', r'半径 (mm)'),
        ('graph_metrics.total_edge_length_mm', '血管总长度', r'长度 (mm)'),
        ('graph_metrics.avg_radius_mm', '微观平均半径', r'半径 (mm)'),
        ('graph_metrics.num_nodes', '节点数', '节点数'),
        ('graph_metrics.num_branch_points', '分支点数', '分支点数'),
        ('graph_metrics.num_edges', '边数', '边数')
    ]
    
    for metric_path, title, ylabel in metrics_to_plot:
        print(f"\n处理指标: {title}")
        
        values, _ = extract_metrics_array(data, metric_path)
        stats_dict = compute_statistics(values)
        
        safe_name = metric_path.replace('.', '_')
        
        boxplot_path = output_dir / f"{safe_name}_boxplot.png"
        plot_boxplot_comparison(values, title, ylabel, boxplot_path)
        
        bar_path = output_dir / f"{safe_name}_bar.png"
        plot_bar_comparison(stats_dict, title, ylabel, bar_path)
        
        paired_path = output_dir / f"{safe_name}_paired.png"
        plot_paired_comparison(values, title, ylabel, paired_path)
    
    print("\n生成综合对比图...")
    
    quality_values = {}
    quality_ylabels = {}
    for metric_path, title, ylabel in metrics_to_plot[:3]:
        values, _ = extract_metrics_array(data, metric_path)
        quality_values[title] = values
        quality_ylabels[title] = ylabel
    
    combined_path = output_dir / "quality_metrics_combined.png"
    plot_combined_comparison(quality_values, "图像质量指标对比", combined_path, 
                             ylabels=quality_ylabels, rows=1, cols=3)
    
    vessel_values = {}
    vessel_ylabels = {}
    for metric_path, title, ylabel in metrics_to_plot[3:11]:
        values, _ = extract_metrics_array(data, metric_path)
        vessel_values[title] = values
        vessel_ylabels[title] = ylabel
    
    combined_path = output_dir / "vessel_metrics_combined.png"
    plot_combined_comparison(vessel_values, "血管指标对比", combined_path,
                             ylabels=vessel_ylabels, rows=2, cols=4)
    
    graph_values = {}
    graph_ylabels = {}
    for metric_path, title, ylabel in metrics_to_plot[11:]:
        values, _ = extract_metrics_array(data, metric_path)
        graph_values[title] = values
        graph_ylabels[title] = ylabel
    
    combined_path = output_dir / "graph_metrics_combined.png"
    plot_combined_comparison(graph_values, "血管图指标对比", combined_path,
                             ylabels=graph_ylabels, rows=1, cols=3)
    
    print("\n" + "=" * 60)
    print("分析完成！")
    print("=" * 60)
    print(f"\n结果保存在: {output_dir}")


if __name__ == "__main__":
    main()
