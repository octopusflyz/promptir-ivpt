"""
简单的 Prototype 可视化工具
只显示测试时每个prototype激活的channel维度（累积统计）
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from matplotlib.colors import ListedColormap, LinearSegmentedColormap


def _create_activation_colormap():
    """
    创建激活强度颜色映射：白色 -> 黄色 -> 橙色 -> 红色 -> 深红色
    """
    # 定义颜色停止点：白色 -> 黄色 -> 橙色 -> 红色 -> 深红色（等分分配）
    colors = [
        (1.0, 1.0, 1.0),      # 白色 (0值)
        (1.0, 1.0, 0.0),      # 黄色
        (1.0, 0.5, 0.0),      # 橙色
        (1.0, 0.0, 0.0),      # 红色
        (0.6, 0.0, 0.0),      # 深红色 (最高激活)
    ]
    n_bins = 256
    cmap = LinearSegmentedColormap.from_list('activation', colors, N=n_bins)
    return cmap


def visualize_prototype_channels_cumulative(similarity_weights, task_name="", save_path=None, vmin=None, vmax=None):
    """
    可视化每个prototype激活的channel维度（累积统计的热力图）
    
    参数:
        similarity_weights: numpy.ndarray, 形状为 (num_prototypes, C)，累积的相似度权重
        task_name: str, 任务名称
        save_path: str, 保存路径
        vmin: float, 颜色范围的最小值（用于全局归一化，便于比较不同任务）
        vmax: float, 颜色范围的最大值（用于全局归一化，便于比较不同任务）
    """
    num_prototypes, num_channels = similarity_weights.shape
    
    # 使用绝对值显示激活强度
    abs_similarity = np.abs(similarity_weights)
    
    # 创建颜色映射：白色 -> 黄色 -> 橙色 -> 深红色
    custom_cmap = _create_activation_colormap()
    
    # 转置矩阵：prototypes在横坐标，channels在纵坐标
    abs_similarity_transposed = abs_similarity.T  # (C, num_prototypes)
    
    # 创建热力图（调整尺寸以适应转置后的布局）
    plt.figure(figsize=(max(8, num_prototypes//2), max(12, num_channels//8)))
    
    # 不使用方格块，整张图展示
    hm = sns.heatmap(
        abs_similarity_transposed,  # 转置后的矩阵
        cmap=custom_cmap,  # 自定义colormap（白色->黄色->橙色->深红色）
        vmin=0 if vmin is None else max(0, vmin),  # 确保最小值至少为0
        vmax=vmax,  # 全局最大值
        annot=False,
        fmt='.2f',
        cbar_kws={'label': 'Cumulative Activation Strength'},
        xticklabels=[f'P{i}' for i in range(num_prototypes)],  # X轴：prototypes
        yticklabels=False  # we'll set yticks explicitly to include the max channel
    )

    # 在左侧坐标轴上标注 channel ticks，并确保包含最大 channel（最后一个）
    try:
        step = 30
        y_ticks = list(range(0, num_channels, step))
        if len(y_ticks) == 0 or y_ticks[-1] != num_channels - 1:
            y_ticks.append(num_channels - 1)
        ax = plt.gca()
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([str(t) for t in y_ticks])
    except Exception:
        pass

    plt.xlabel('Prototype Index', fontsize=12)
    plt.ylabel('Channel Index', fontsize=12)
    plt.title(f'Cumulative Prototype-Channel Activation: {task_name.upper()}', fontsize=14, fontweight='bold')

    # 在左下角标注总通道数
    ax = plt.gca()
    ax.text(0.02, 0.02, f'total channel={num_channels}', transform=ax.transAxes,
            ha='left', va='bottom', fontsize=10, color='black', fontweight='bold')

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to: {save_path}")
    else:
        plt.show()
    plt.close()


def visualize_all_tasks_cumulative(similarity_dict, save_path=None):
    """
    同时可视化5个任务的prototype-channel激活情况（累积统计）
    使用全局归一化，便于比较不同任务的激活程度
    
    参数:
        similarity_dict: dict, {'derain': ..., 'dehaze': ..., 'denoise_15': ..., 'denoise_25': ..., 'denoise_50': ...}
        save_path: str, 保存路径
    """
    tasks = ['derain', 'dehaze', 'denoise_15', 'denoise_25', 'denoise_50']
    task_labels = ['Derain', 'Dehaze', 'Denoise-15', 'Denoise-25', 'Denoise-50']
    
    # ========== 关键：计算全局的min和max ==========
    all_values = []
    for task in tasks:
        if task in similarity_dict and similarity_dict[task] is not None:
            sim_weights = similarity_dict[task]
            if hasattr(sim_weights, 'numpy'):
                sim_weights = sim_weights.numpy()
            all_values.append(np.abs(sim_weights))
    
    if len(all_values) > 0:
        # 计算全局最小值和最大值
        global_min = min(v.min() for v in all_values)
        global_max = max(v.max() for v in all_values)
    else:
        global_min, global_max = 0, 1
    # ============================================
    
    # 创建颜色映射：白色 -> 黄色 -> 橙色 -> 深红色
    custom_cmap = _create_activation_colormap()
    
    # 增加高度以适应转置后的布局（channels在纵坐标）
    fig, axes = plt.subplots(1, 5, figsize=(25, 8))
    
    for idx, (task, task_label) in enumerate(zip(tasks, task_labels)):
        if task not in similarity_dict or similarity_dict[task] is None:
            axes[idx].text(0.5, 0.5, f'No data for {task_label}', 
                          ha='center', va='center', transform=axes[idx].transAxes, fontsize=12)
            axes[idx].set_title(f'{task_label}', fontsize=12, fontweight='bold')
            continue
        
        sim_weights = similarity_dict[task]
        if hasattr(sim_weights, 'numpy'):
            sim_weights = sim_weights.numpy()
        
        num_prototypes, num_channels = sim_weights.shape
        abs_similarity = np.abs(sim_weights)
        
        # 转置矩阵：prototypes在横坐标，channels在纵坐标
        abs_similarity_transposed = abs_similarity.T  # (C, num_prototypes)
        
        # 不使用方格块，整张图展示
        hm = sns.heatmap(
            abs_similarity_transposed,  # 转置后的矩阵
            cmap=custom_cmap,  # 自定义colormap（白色->黄色->橙色->深红色）
            vmin=0 if global_min is None else max(0, global_min),  # 确保最小值至少为0
            vmax=global_max,  # 使用全局最大值
            annot=False,
            fmt='.2f',
            cbar_kws={'label': 'Activation (Global Normalized)'},
            ax=axes[idx],
            xticklabels=[f'P{i}' for i in range(num_prototypes)],  # X轴：prototypes
            yticklabels=False  # set yticks explicitly to include max channel
        )

        # 设置左侧坐标轴 ticks，确保包含最大 channel
        try:
            step = 30
            y_ticks = list(range(0, num_channels, step))
            if len(y_ticks) == 0 or y_ticks[-1] != num_channels - 1:
                y_ticks.append(num_channels - 1)
            axes[idx].set_yticks(y_ticks)
            axes[idx].set_yticklabels([str(t) for t in y_ticks])
        except Exception:
            pass

        axes[idx].set_xlabel('Prototype', fontsize=10)
        axes[idx].set_ylabel('Channel', fontsize=10)
        axes[idx].set_title(f'{task_label}', fontsize=12, fontweight='bold')
        # 在左下角标注总通道数
        axes[idx].text(0.02, 0.02, f'total channel={num_channels}', transform=axes[idx].transAxes,
                      ha='left', va='bottom', fontsize=10, color='black', fontweight='bold')
    
    plt.suptitle('Cumulative Prototype-Channel Activation (All Tasks)', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved comparison visualization to: {save_path}")
    else:
        plt.show()
    plt.close()


def visualize_derain_three_layers(sim_prompt1, sim_prompt2, sim_prompt3, save_path=None, vmin=None, vmax=None):
    """
    将 derain 的三层 prompt 激活（每层为 (num_prototypes, C)）并排绘制在一张图上，
    使用全局归一化便于比较。

    参数:
        sim_prompt1/2/3: numpy array or tensor, 形状 (num_prototypes, C)
        save_path: str or Path, 保存路径
        vmin/vmax: 可选，手动指定颜色范围
    """
    # 将 torch.Tensor 转为 numpy
    sims = []
    for s in (sim_prompt1, sim_prompt2, sim_prompt3):
        if s is None:
            sims.append(None)
        else:
            sims.append(s.numpy() if hasattr(s, 'numpy') else np.array(s))

    # 计算全局 min/max（取绝对值）
    all_vals = []
    for s in sims:
        if s is not None:
            all_vals.append(np.abs(s))
    if len(all_vals) > 0:
        global_min = min(v.min() for v in all_vals)
        global_max = max(v.max() for v in all_vals)
    else:
        global_min, global_max = 0, 1

    custom_cmap = _create_activation_colormap()

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    titles = ['Derain - Prompt1', 'Derain - Prompt2', 'Derain - Prompt3']

    for idx, s in enumerate(sims):
        ax = axes[idx]
        if s is None:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes, fontsize=12)
            ax.set_title(titles[idx], fontsize=12, fontweight='bold')
            continue

        num_prototypes, num_channels = s.shape
        abs_sim = np.abs(s)
        abs_sim_T = abs_sim.T  # (C, num_prototypes)

        hm = sns.heatmap(
            abs_sim_T,
            cmap=custom_cmap,
            vmin=0 if global_min is None else max(0, global_min) if vmin is None else vmin,
            vmax=global_max if vmax is None else vmax,
            annot=False,
            fmt='.2f',
            cbar_kws={'label': 'Activation (Global Normalized)'},
            ax=ax,
            xticklabels=[f'P{i}' for i in range(num_prototypes)],
            yticklabels=False
        )
        # 设置左侧坐标轴 ticks，确保包含最大 channel
        try:
            step = 30
            y_ticks = list(range(0, num_channels, step))
            if len(y_ticks) == 0 or y_ticks[-1] != num_channels - 1:
                y_ticks.append(num_channels - 1)
            ax.set_yticks(y_ticks)
            ax.set_yticklabels([str(t) for t in y_ticks])
        except Exception:
            pass
        ax.set_xlabel('Prototype', fontsize=10)
        ax.set_ylabel('Channel', fontsize=10)
        ax.set_title(titles[idx], fontsize=12, fontweight='bold')
        # 在左下角标注总通道数
        ax.text(0.02, 0.02, f'total channel={num_channels}', transform=ax.transAxes,
                ha='left', va='bottom', fontsize=10, color='black', fontweight='bold')

    plt.suptitle('Derain: Three Prompt Layers (Side-by-side)', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved derain 3-layer visualization to: {save_path}")
    else:
        plt.show()
    plt.close()
