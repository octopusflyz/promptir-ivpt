#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
图片预处理脚本：统一图片尺寸
支持resize、crop、padding等多种方式
"""

import os
import argparse
from PIL import Image
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import shutil


def resize_image(image_path, output_path, target_size, method='resize', base=16):
    """
    处理单张图片
    
    Args:
        image_path: 输入图片路径
        output_path: 输出图片路径
        target_size: 目标尺寸 (width, height) 或单个整数（正方形）
        method: 处理方式
            - 'resize': 直接resize到目标尺寸
            - 'crop': 裁剪到目标尺寸（居中裁剪）
            - 'crop_base': 先裁剪到base的倍数，再resize到目标尺寸
            - 'pad': 保持宽高比，padding到目标尺寸
        base: 如果method='crop_base'，先裁剪到base的倍数
    """
    try:
        # 打开图片
        img = Image.open(image_path).convert('RGB')
        original_size = img.size  # (width, height)
        
        # 如果target_size是单个整数，转换为正方形
        if isinstance(target_size, int):
            target_size = (target_size, target_size)
        target_w, target_h = target_size
        
        if method == 'resize':
            # 直接resize到目标尺寸
            img_resized = img.resize(target_size, Image.BICUBIC)
            
        elif method == 'crop':
            # 居中裁剪到目标尺寸
            w, h = original_size
            # 计算裁剪区域
            if w > target_w:
                left = (w - target_w) // 2
                right = left + target_w
            else:
                left = 0
                right = w
                
            if h > target_h:
                top = (h - target_h) // 2
                bottom = top + target_h
            else:
                top = 0
                bottom = h
                
            img_resized = img.crop((left, top, right, bottom))
            # 如果裁剪后尺寸小于目标尺寸，需要resize
            if img_resized.size != target_size:
                img_resized = img_resized.resize(target_size, Image.BICUBIC)
                
        elif method == 'crop_base':
            # 先裁剪到base的倍数，再resize到目标尺寸
            w, h = original_size
            # 裁剪到base的倍数
            crop_w = w - (w % base)
            crop_h = h - (h % base)
            # 居中裁剪
            left = (w - crop_w) // 2
            top = (h - crop_h) // 2
            img_cropped = img.crop((left, top, left + crop_w, top + crop_h))
            # resize到目标尺寸
            img_resized = img_cropped.resize(target_size, Image.BICUBIC)
            
        elif method == 'pad':
            # 保持宽高比，padding到目标尺寸
            w, h = original_size
            # 计算缩放比例（保持宽高比）
            scale = min(target_w / w, target_h / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            # resize
            img_resized = img.resize((new_w, new_h), Image.BICUBIC)
            # 创建目标尺寸的白色背景
            img_padded = Image.new('RGB', target_size, (255, 255, 255))
            # 居中粘贴
            paste_x = (target_w - new_w) // 2
            paste_y = (target_h - new_h) // 2
            img_padded.paste(img_resized, (paste_x, paste_y))
            img_resized = img_padded
            
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 保存图片
        img_resized.save(output_path, quality=95)
        return True, None
        
    except Exception as e:
        return False, str(e)


def process_single_image(args):
    """处理单张图片的包装函数（用于多进程）"""
    image_path, output_path, target_size, method, base = args
    success, error = resize_image(image_path, output_path, target_size, method, base)
    return image_path, success, error


def find_images(root_dir, extensions=None, recursive=True):
    """
    查找目录下的所有图片文件
    
    Args:
        root_dir: 根目录
        extensions: 图片扩展名列表，如 ['.jpg', '.png']
        recursive: 是否递归查找
        
    Returns:
        图片路径列表
    """
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']
    
    image_paths = []
    
    if recursive:
        for root, dirs, files in os.walk(root_dir):
            for file in files:
                if any(file.endswith(ext) for ext in extensions):
                    image_paths.append(os.path.join(root, file))
    else:
        for file in os.listdir(root_dir):
            if any(file.endswith(ext) for ext in extensions):
                image_paths.append(os.path.join(root_dir, file))
    
    return image_paths


def preprocess_dataset(input_dir, output_dir, target_size, method='crop_base', base=16, 
                       num_workers=None, overwrite=False, keep_structure=True):
    """
    预处理整个数据集
    
    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        target_size: 目标尺寸 (width, height) 或单个整数
        method: 处理方式
        base: 如果method='crop_base'，先裁剪到base的倍数
        num_workers: 多进程数量，None表示使用CPU核心数
        overwrite: 是否覆盖已存在的文件
        keep_structure: 是否保持目录结构
    """
    # 查找所有图片
    print(f"正在查找图片文件: {input_dir}")
    image_paths = find_images(input_dir)
    print(f"找到 {len(image_paths)} 张图片")
    
    if len(image_paths) == 0:
        print("未找到任何图片文件！")
        return
    
    # 准备输出路径
    tasks = []
    skipped = 0
    
    for img_path in image_paths:
        if keep_structure:
            # 保持目录结构
            rel_path = os.path.relpath(img_path, input_dir)
            out_path = os.path.join(output_dir, rel_path)
        else:
            # 扁平化结构
            filename = os.path.basename(img_path)
            out_path = os.path.join(output_dir, filename)
        
        # 检查是否已存在
        if not overwrite and os.path.exists(out_path):
            skipped += 1
            continue
            
        tasks.append((img_path, out_path, target_size, method, base))
    
    if skipped > 0:
        print(f"跳过 {skipped} 个已存在的文件（使用 --overwrite 可覆盖）")
    
    if len(tasks) == 0:
        print("所有文件都已处理完成！")
        return
    
    # 多进程处理
    if num_workers is None:
        num_workers = min(cpu_count(), 8)  # 最多8个进程
    
    print(f"使用 {num_workers} 个进程处理图片...")
    print(f"目标尺寸: {target_size}, 方法: {method}")
    
    failed = []
    with Pool(num_workers) as pool:
        results = list(tqdm(
            pool.imap(process_single_image, tasks),
            total=len(tasks),
            desc="处理进度"
        ))
    
    # 统计结果
    success_count = 0
    for img_path, success, error in results:
        if success:
            success_count += 1
        else:
            failed.append((img_path, error))
    
    print(f"\n处理完成！")
    print(f"成功: {success_count}/{len(tasks)}")
    if failed:
        print(f"失败: {len(failed)}")
        print("失败的文件:")
        for img_path, error in failed[:10]:  # 只显示前10个
            print(f"  {img_path}: {error}")
        if len(failed) > 10:
            print(f"  ... 还有 {len(failed) - 10} 个失败的文件")


def main():
    parser = argparse.ArgumentParser(description='图片预处理：统一图片尺寸')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='输入图片目录')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出图片目录')
    parser.add_argument('--target_size', type=int, default=256,
                        help='目标尺寸（整数表示正方形，如256表示256x256）')
    parser.add_argument('--method', type=str, default='crop_base',
                        choices=['resize', 'crop', 'crop_base', 'pad'],
                        help='处理方式: resize(直接resize), crop(居中裁剪), crop_base(先裁剪到base倍数再resize), pad(保持宽高比padding)')
    parser.add_argument('--base', type=int, default=16,
                        help='如果method=crop_base，先裁剪到base的倍数')
    parser.add_argument('--num_workers', type=int, default=None,
                        help='多进程数量（默认使用CPU核心数）')
    parser.add_argument('--overwrite', action='store_true',
                        help='覆盖已存在的文件')
    parser.add_argument('--keep_structure', action='store_true', default=True,
                        help='保持目录结构（默认True）')
    
    args = parser.parse_args()
    
    # 执行预处理
    preprocess_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        target_size=args.target_size,
        method=args.method,
        base=args.base,
        num_workers=args.num_workers,
        overwrite=args.overwrite,
        keep_structure=args.keep_structure
    )


if __name__ == '__main__':
    main()

