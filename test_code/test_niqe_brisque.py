"""
真实雨数据集 NIQE & BRISQUE 测试脚本

该脚本用于在真实雨数据集上测试图像恢复质量，使用无参考图像质量评估指标：
- NIQE (Natural Image Quality Evaluator)
- BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator)

这些指标不需要 ground truth，非常适合评估真实数据集的去雨效果。
"""
import argparse
import subprocess
from tqdm import tqdm
import numpy as np

import torch
from torch.utils.data import DataLoader
import os
import torch.nn as nn
import torch.nn.functional as F

from utils.dataset_utils import DerainDehazeDataset
from utils.image_io import save_image_tensor
from net.model import PromptIR

import lightning.pytorch as pl
import time


# PromptIR模型类
class PromptIRModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = PromptIR(decoder=True)
        self.loss_fn = nn.L1Loss()
    
    def forward(self, x):
        return self.net(x)


# ==================== NIQE 和 BRISQUE 计算 ====================
def calculate_niqe(img, kernel_size=7, block_size=96, clip=True):
    """
    计算 NIQE 指标
    
    参数:
        img: 输入图像，范围 [0, 1]，形状为 (H, W, C) 或 (C, H, W)
        kernel_size: 高斯模糊核大小
        block_size: 块大小
        clip: 是否裁剪边界
    
    返回:
        niqe_score: NIQE 分数
    """
    # 导入 piq 库
    try:
        from piq import niqe
    except ImportError:
        print("Warning: piq 库未安装，请运行: pip install piq")
        return None
    
    # 转换图像格式
    if isinstance(img, np.ndarray):
        if img.ndim == 3 and img.shape[0] == 3:  # (C, H, W) -> (H, W, C)
            img = np.transpose(img, (1, 2, 0))
        img = torch.from_numpy(img).float()
    
    # 确保在 [0, 1] 范围内
    if img.max() > 1:
        img = img / 255.0
    
    # 添加 batch 维度
    if img.ndim == 3:
        img = img.unsqueeze(0)
    
    # 转换为 3 通道（如果是灰度图）
    if img.shape[1] == 1:
        img = img.repeat(1, 3, 1, 1)
    
    # 计算 NIQE
    try:
        niqe_score = niqe(img, kernel_size=kernel_size, block_size=block_size, clip=clip)
        return niqe_score.item()
    except Exception as e:
        print(f"NIQE 计算错误: {e}")
        return None


def calculate_brisque(img, kernel_size=7, downsample_scale=1):
    """
    计算 BRISQUE 指标
    
    参数:
        img: 输入图像，范围 [0, 1]，形状为 (H, W, C) 或 (C, H, W)
        kernel_size: 高斯模糊核大小
        downsample_scale: 下采样比例
    
    返回:
        brisque_score: BRISQUE 分数
    """
    # 导入 piq 库
    try:
        from piq import brisque
    except ImportError:
        print("Warning: piq 库未安装，请运行: pip install piq")
        return None
    
    # 转换图像格式
    if isinstance(img, np.ndarray):
        if img.ndim == 3 and img.shape[0] == 3:  # (C, H, W) -> (H, W, C)
            img = np.transpose(img, (1, 2, 0))
        img = torch.from_numpy(img).float()
    
    # 确保在 [0, 1] 范围内
    if img.max() > 1:
        img = img / 255.0
    
    # 添加 batch 维度
    if img.ndim == 3:
        img = img.unsqueeze(0)
    
    # 转换为 3 通道
    if img.shape[1] == 1:
        img = img.repeat(1, 3, 1, 1)
    
    # 下采样（如果需要）
    if downsample_scale > 1:
        img = F.avg_pool2d(img, kernel_size=downsample_scale)
    
    # 计算 BRISQUE
    try:
        brisque_score = brisque(img, kernel_size=kernel_size)
        return brisque_score.item()
    except Exception as e:
        print(f"BRISQUE 计算错误: {e}")
        return None


def calculate_multi_scale_brisque(img):
    """
    计算多尺度 BRISQUE 指标（平均多个尺度）
    """
    scores = []
    for scale in [1, 2, 4]:
        score = calculate_brisque(img, downsample_scale=scale)
        if score is not None:
            scores.append(score)
    return np.mean(scores) if scores else None


# ==================== 分块处理函数 ====================
def tile_eval_gaussian(model, input_, tile=128, tile_overlap=32, gaussian_sigma=None):
    """高斯权重混合的分块处理"""
    b, c, h, w = input_.shape
    tile = min(tile, h, w)
    assert tile % 8 == 0, "tile size should be multiple of 8"

    stride = tile - tile_overlap
    h_idx_list = list(range(0, h-tile, stride)) + [h-tile]
    w_idx_list = list(range(0, w-tile, stride)) + [w-tile]
    
    E = torch.zeros(b, c, h, w).type_as(input_)
    W = torch.zeros_like(E)

    if gaussian_sigma is None:
        if tile_overlap >= 64:
            gaussian_sigma = tile_overlap / 2.0
        elif tile_overlap >= 48:
            gaussian_sigma = tile_overlap / 2.5
        elif tile_overlap >= 32:
            gaussian_sigma = tile / 4.0
        else:
            gaussian_sigma = tile / 4.0
    
    y = torch.arange(tile, dtype=torch.float32, device=input_.device)
    x = torch.arange(tile, dtype=torch.float32, device=input_.device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    
    center = tile / 2.0
    dist_squared = (yy - center) ** 2 + (xx - center) ** 2
    gaussian_mask = torch.exp(-dist_squared / (2 * gaussian_sigma ** 2))
    
    dist_to_edge = torch.min(
        torch.min(yy, tile - 1 - yy),
        torch.min(xx, tile - 1 - xx)
    )
    
    overlap_region = dist_to_edge < tile_overlap
    mask = torch.where(
        overlap_region,
        gaussian_mask,
        torch.ones_like(gaussian_mask)
    )
    
    gaussian_mask = mask.view(1, 1, tile, tile).type_as(input_)

    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            in_patch = input_[..., h_idx:h_idx+tile, w_idx:w_idx+tile]
            out_patch = model(in_patch)
            
            weighted_patch = out_patch * gaussian_mask
            weighted_mask = gaussian_mask

            E[..., h_idx:(h_idx+tile), w_idx:(w_idx+tile)].add_(weighted_patch)
            W[..., h_idx:(h_idx+tile), w_idx:(w_idx+tile)].add_(weighted_mask)
    
    restored = E.div_(W.clamp(min=1e-8))
    restored = torch.clamp(restored, 0, 1)
    return restored


# ==================== 测试函数 ====================
def test_real_derain_niqe_brisque(net, dataset, task="real_derain", 
                                   tile_size=256, tile_overlap=64,
                                   calculate_metrics=True):
    """
    在真实雨数据集上测试，计算 NIQE 和 BRISQUE 指标
    
    参数:
        net: 模型
        dataset: 数据集
        task: 任务名称
        tile_size: 分块大小
        tile_overlap: 分块重叠大小
        calculate_metrics: 是否计算 NIQE 和 BRISQUE
    
    返回:
        metrics: 包含各项指标的字典
    """
    output_path = testopt.output_path + task + '_niqe_brisque/'
    subprocess.check_output(['mkdir', '-p', output_path])

    dataset.set_dataset(task)
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)

    # 存储结果
    niqe_scores = []
    brisque_scores = []
    brisque_multi_scores = []
    
    # 预热 GPU
    is_warmup = True

    with torch.no_grad():
        for ([degraded_name], degrad_patch, _) in tqdm(testloader, desc=f"Processing {task}"):
            degrad_patch = degrad_patch.cuda()

            # 预热 GPU
            if is_warmup:
                _ = net(degrad_patch)
                torch.cuda.synchronize()
                is_warmup = False
            
            # 使用分块处理大图
            h, w = degrad_patch.shape[2], degrad_patch.shape[3]
            
            # 如果图像太大，使用分块处理
            if h > tile_size or w > tile_size:
                restored = tile_eval_gaussian(net, degrad_patch, tile=tile_size, tile_overlap=tile_overlap)
            else:
                restored = net(degrad_patch)
            
            # 保存恢复后的图像
            save_image_tensor(restored, output_path + degraded_name[0] + '.png')
            
            # 计算 NIQE 和 BRISQUE
            if calculate_metrics:
                # 转换为 numpy 格式 (H, W, C)
                restored_np = restored[0].cpu().numpy()
                restored_np = np.transpose(restored_np, (1, 2, 0))
                
                # 计算 NIQE
                niqe_score = calculate_niqe(restored_np)
                if niqe_score is not None:
                    niqe_scores.append(niqe_score)
                
                # 计算 BRISQUE
                brisque_score = calculate_brisque(restored_np)
                if brisque_score is not None:
                    brisque_scores.append(brisque_score)
                
                # 计算多尺度 BRISQUE
                brisque_multi_score = calculate_multi_scale_brisque(restored_np)
                if brisque_multi_score is not None:
                    brisque_multi_scores.append(brisque_multi_score)

    # 汇总结果
    metrics = {
        'task': task,
        'num_images': len(testloader),
        'output_path': output_path
    }
    
    if calculate_metrics:
        if niqe_scores:
            metrics['niqe_mean'] = np.mean(niqe_scores)
            metrics['niqe_std'] = np.std(niqe_scores)
            metrics['niqe_median'] = np.median(niqe_scores)
            metrics['niqe_min'] = np.min(niqe_scores)
            metrics['niqe_max'] = np.max(niqe_scores)
            metrics['niqe_all'] = niqe_scores
        
        if brisque_scores:
            metrics['brisque_mean'] = np.mean(brisque_scores)
            metrics['brisque_std'] = np.std(brisque_scores)
            metrics['brisque_median'] = np.median(brisque_scores)
            metrics['brisque_min'] = np.min(brisque_scores)
            metrics['brisque_max'] = np.max(brisque_scores)
            metrics['brisque_all'] = brisque_scores
        
        if brisque_multi_scores:
            metrics['brisque_multi_mean'] = np.mean(brisque_multi_scores)
            metrics['brisque_multi_std'] = np.std(brisque_multi_scores)
    
    return metrics


def print_metrics(metrics):
    """打印评估指标"""
    print("\n" + "=" * 60)
    print(f"测试任务: {metrics['task']}")
    print(f"处理图像数量: {metrics['num_images']}")
    print(f"输出路径: {metrics['output_path']}")
    print("=" * 60)
    
    if 'niqe_mean' in metrics:
        print("\n【NIQE 指标】(越低越好)")
        print(f"  Mean:  {metrics['niqe_mean']:.4f} ± {metrics['niqe_std']:.4f}")
        print(f"  Median: {metrics['niqe_median']:.4f}")
        print(f"  Min:   {metrics['niqe_min']:.4f}")
        print(f"  Max:   {metrics['niqe_max']:.4f}")
    
    if 'brisque_mean' in metrics:
        print("\n【BRISQUE 指标】(越低越好)")
        print(f"  Mean:  {metrics['brisque_mean']:.4f} ± {metrics['brisque_std']:.4f}")
        print(f"  Median: {metrics['brisque_median']:.4f}")
        print(f"  Min:   {metrics['brisque_min']:.4f}")
        print(f"  Max:   {metrics['brisque_max']:.4f}")
    
    if 'brisque_multi_mean' in metrics:
        print("\n【多尺度 BRISQUE 指标】(越低越好)")
        print(f"  Mean:  {metrics['brisque_multi_mean']:.4f} ± {metrics['brisque_multi_std']:.4f}")
    
    print("=" * 60 + "\n")


def save_metrics_to_json(metrics, filepath):
    """保存指标到 JSON 文件"""
    import json
    
    # 转换为可 JSON 序列化的格式
    metrics_to_save = {}
    for key, value in metrics.items():
        if key == 'niqe_all' or key == 'brisque_all':
            continue  # 跳过列表，节省空间
        if isinstance(value, np.ndarray):
            metrics_to_save[key] = value.tolist()
        elif isinstance(value, (np.floating, np.integer)):
            metrics_to_save[key] = float(value)
        else:
            metrics_to_save[key] = value
    
    with open(filepath, 'w') as f:
        json.dump(metrics_to_save, f, indent=4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='真实雨数据集 NIQE & BRISQUE 测试')
    parser.add_argument('--cuda', type=int, default=0, help='CUDA 设备 ID')
    parser.add_argument('--derain_path', type=str, default="test/derain/", 
                        help='去雨测试图像路径')
    parser.add_argument('--output_path', type=str, default="output/", 
                        help='输出保存路径')
    parser.add_argument('--ckpt_name', type=str, default="model.ckpt", 
                        help='checkpoint 文件名')
    
    # 分块参数
    parser.add_argument('--tile_size', type=int, default=256, 
                        help='分块大小 (默认: 256)')
    parser.add_argument('--tile_overlap', type=int, default=64, 
                        help='分块重叠大小 (默认: 64)')
    
    # 数据集选项
    parser.add_argument('--dataset', type=str, default='IVIPC_DQA',
                        help='数据集名称 (默认: IVIPC_DQA)')
    
    # 是否计算指标
    parser.add_argument('--no_metrics', action='store_true', 
                        help='不计算 NIQE 和 BRISQUE 指标（仅恢复图像）')
    
    # 是否加载 ground truth（真实数据集测试时设为 False）
    parser.add_argument('--load_gt', type=str, default='False',
                        help='是否加载 ground truth (True/False, 默认False)')
    
    # 将字符串参数转换为布尔值
    def str_to_bool(s):
        return s.lower() in ('true', '1', 'yes', 'on')
    
    testopt = parser.parse_args()
    
    # 转换 load_gt 为布尔值
    testopt.load_gt = str_to_bool(testopt.load_gt)
    
    # 设置随机种子
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(testopt.cuda)

    # 检查点路径
    ckpt_path = "ckpt/" + testopt.ckpt_name
    
    print("=" * 60)
    print("真实雨数据集 NIQE & BRISQUE 测试")
    print("=" * 60)
    print(f"Checkpoint: {ckpt_path}")
    print(f"数据集: {testopt.dataset}")
    print(f"分块大小: {testopt.tile_size}, 重叠: {testopt.tile_overlap}")
    print("=" * 60)
    
    # 检查 piq 库是否安装
    try:
        import piq
        print("piq 库已安装")
    except ImportError:
        print("Warning: piq 库未安装，请运行: pip install piq")
        print("将跳过 NIQE 和 BRISQUE 计算")
    
    # 加载模型
    net = PromptIRModel().load_from_checkpoint(ckpt_path).cuda()
    net.eval()
    
    # 准备数据集
    derain_base_path = testopt.derain_path
    
    # 支持绝对路径和相对路径
    # 如果 dataset 是绝对路径，直接使用
    # 如果 dataset 是相对路径，附加到 derain_path 后面
    if os.path.isabs(testopt.dataset):
        # 绝对路径
        testopt.derain_path = testopt.dataset
        dataset_name = os.path.basename(testopt.dataset)
    else:
        # 相对路径
        testopt.derain_path = os.path.join(derain_base_path, testopt.dataset)
        dataset_name = testopt.dataset
    
    print(f"测试图像路径: {testopt.derain_path}")
    print(f"加载 Ground Truth: {testopt.load_gt}")
    
    # 创建数据集
    derain_set = DerainDehazeDataset(testopt, addnoise=False, sigma=15, load_gt=testopt.load_gt)
    
    # 运行测试
    metrics = test_real_derain_niqe_brisque(
        net, 
        derain_set, 
        task=f"real_derain_{dataset_name}",
        tile_size=testopt.tile_size,
        tile_overlap=testopt.tile_overlap,
        calculate_metrics=not testopt.no_metrics
    )
    
    # 打印结果
    print_metrics(metrics)
    
    # 保存结果到 JSON
    json_path = os.path.join(testopt.output_path, f"metrics_{dataset_name}.json")
    save_metrics_to_json(metrics, json_path)
    print(f"指标已保存到: {json_path}")
