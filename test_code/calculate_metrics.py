"""
NIQE & BRISQUE 指标计算脚本

该脚本用于在已恢复的图像上计算无参考图像质量评估指标：
- NIQE (Natural Image Quality Evaluator)
- BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator)

使用方法：
    python calculate_metrics.py \
        --input_dir "output/niqe_brisque/real_derain_DNN-SIRR_niqe_brisque/" \
        --output_path "output/niqe_brisque/metrics_DNN-SIRR.json"
"""
import argparse
import os
import json
import numpy as np
from tqdm import tqdm
from PIL import Image


def calculate_niqe(img, kernel_size=7, block_size=96, clip=True):
    """计算 NIQE 指标"""
    try:
        from piq import niqe
    except ImportError:
        print("Error: piq 库未安装，请运行: pip install piq")
        return None
    
    # 转换图像格式
    if isinstance(img, Image.Image):
        img = np.array(img).astype(np.float32) / 255.0
    
    if img.ndim == 3 and img.shape[2] == 3:  # (H, W, C) -> (C, H, W)
        img = np.transpose(img, (2, 0, 1))
    
    img = torch.from_numpy(img).float()
    
    # 添加 batch 维度
    if img.ndim == 3:
        img = img.unsqueeze(0)
    
    # 转换为 3 通道
    if img.shape[1] == 1:
        img = img.repeat(1, 3, 1, 1)
    
    # 计算 NIQE
    try:
        niqe_score = niqe(img, kernel_size=kernel_size, block_size=block_size, clip=clip)
        return niqe_score.item()
    except Exception as e:
        print(f"NIQE 计算错误: {e}")
        return None


def calculate_brisque(img, kernel_size=7):
    """计算 BRISQUE 指标"""
    try:
        from piq import brisque
    except ImportError:
        print("Error: piq 库未安装，请运行: pip install piq")
        return None
    
    # 转换图像格式
    if isinstance(img, Image.Image):
        img = np.array(img).astype(np.float32) / 255.0
    
    if img.ndim == 3 and img.shape[2] == 3:  # (H, W, C) -> (C, H, W)
        img = np.transpose(img, (2, 0, 1))
    
    img = torch.from_numpy(img).float()
    
    # 添加 batch 维度
    if img.ndim == 3:
        img = img.unsqueeze(0)
    
    # 转换为 3 通道
    if img.shape[1] == 1:
        img = img.repeat(1, 3, 1, 1)
    
    # 计算 BRISQUE
    try:
        brisque_score = brisque(img, kernel_size=kernel_size)
        return brisque_score.item()
    except Exception as e:
        print(f"BRISQUE 计算错误: {e}")
        return None


def calculate_multi_scale_brisque(img):
    """计算多尺度 BRISQUE 指标"""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return None
    
    scores = []
    for scale in [1, 2, 4]:
        if isinstance(img, Image.Image):
            img_np = np.array(img).astype(np.float32) / 255.0
        else:
            img_np = img
        
        if img_np.ndim == 3 and img_np.shape[2] == 3:
            img_np = np.transpose(img_np, (2, 0, 1))
        
        img_tensor = torch.from_numpy(img_np).float().unsqueeze(0)
        
        if img_tensor.shape[1] == 1:
            img_tensor = img_tensor.repeat(1, 3, 1, 1)
        
        # 下采样
        if scale > 1:
            h, w = img_tensor.shape[2], img_tensor.shape[3]
            new_h, new_w = h // scale, w // scale
            if new_h < 8 or new_w < 8:
                continue
            img_tensor = F.interpolate(img_tensor, size=(new_h, new_w), mode='area')
        
        try:
            from piq import brisque
            score = brisque(img_tensor, kernel_size=7)
            scores.append(score.item())
        except:
            continue
    
    return np.mean(scores) if scores else None


if __name__ == '__main__':
    import torch
    
    parser = argparse.ArgumentParser(description='计算 NIQE 和 BRISQUE 指标')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='输入图像目录（已恢复的图像）')
    parser.add_argument('--output_path', type=str, default='metrics.json',
                        help='输出 JSON 文件路径')
    parser.add_argument('--extensions', type=str, default='png,jpg,jpeg',
                        help='图像文件扩展名，用逗号分隔')
    
    args = parser.parse_args()
    
    # 获取图像文件列表
    extensions = args.extensions.split(',')
    image_files = []
    for f in os.listdir(args.input_dir):
        ext = f.split('.')[-1].lower()
        if ext in extensions:
            image_files.append(os.path.join(args.input_dir, f))
    
    image_files.sort()
    
    print(f"找到 {len(image_files)} 张图像")
    
    if len(image_files) == 0:
        print("未找到图像文件！")
        exit(1)
    
    # 计算指标
    niqe_scores = []
    brisque_scores = []
    brisque_multi_scores = []
    failed_files = []
    
    for img_path in tqdm(image_files, desc="计算指标"):
        try:
            img = Image.open(img_path).convert('RGB')
            
            # 计算 NIQE
            niqe_score = calculate_niqe(img)
            if niqe_score is not None:
                niqe_scores.append(niqe_score)
            
            # 计算 BRISQUE
            brisque_score = calculate_brisque(img)
            if brisque_score is not None:
                brisque_scores.append(brisque_score)
            
            # 计算多尺度 BRISQUE
            brisque_multi_score = calculate_multi_scale_brisque(img)
            if brisque_multi_score is not None:
                brisque_multi_scores.append(brisque_multi_score)
                
        except Exception as e:
            failed_files.append((img_path, str(e)))
            print(f"\n处理失败: {os.path.basename(img_path)} - {e}")
    
    # 汇总结果
    metrics = {
        'num_images': len(image_files),
        'num_failed': len(failed_files),
        'input_dir': args.input_dir
    }
    
    if niqe_scores:
        metrics['niqe_mean'] = float(np.mean(niqe_scores))
        metrics['niqe_std'] = float(np.std(niqe_scores))
        metrics['niqe_median'] = float(np.median(niqe_scores))
        metrics['niqe_min'] = float(np.min(niqe_scores))
        metrics['niqe_max'] = float(np.max(niqe_scores))
    
    if brisque_scores:
        metrics['brisque_mean'] = float(np.mean(brisque_scores))
        metrics['brisque_std'] = float(np.std(brisque_scores))
        metrics['brisque_median'] = float(np.median(brisque_scores))
        metrics['brisque_min'] = float(np.min(brisque_scores))
        metrics['brisque_max'] = float(np.max(brisque_scores))
    
    if brisque_multi_scores:
        metrics['brisque_multi_mean'] = float(np.mean(brisque_multi_scores))
        metrics['brisque_multi_std'] = float(np.std(brisque_multi_scores))
    
    # 打印结果
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"处理图像数量: {len(image_files)}")
    if len(failed_files) > 0:
        print(f"失败图像数量: {len(failed_files)}")
    
    if 'niqe_mean' in metrics:
        print(f"\n【NIQE 指标】(越低越好)")
        print(f"  Mean:   {metrics['niqe_mean']:.4f} ± {metrics['niqe_std']:.4f}")
        print(f"  Median: {metrics['niqe_median']:.4f}")
        print(f"  Min:    {metrics['niqe_min']:.4f}")
        print(f"  Max:    {metrics['niqe_max']:.4f}")
    
    if 'brisque_mean' in metrics:
        print(f"\n【BRISQUE 指标】(越低越好)")
        print(f"  Mean:   {metrics['brisque_mean']:.4f} ± {metrics['brisque_std']:.4f}")
        print(f"  Median: {metrics['brisque_median']:.4f}")
        print(f"  Min:    {metrics['brisque_min']:.4f}")
        print(f"  Max:    {metrics['brisque_max']:.4f}")
    
    if 'brisque_multi_mean' in metrics:
        print(f"\n【多尺度 BRISQUE 指标】(越低越好)")
        print(f"  Mean:   {metrics['brisque_multi_mean']:.4f} ± {metrics['brisque_multi_std']:.4f}")
    
    print("=" * 60)
    
    # 保存结果
    with open(args.output_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"\n结果已保存到: {args.output_path}")
