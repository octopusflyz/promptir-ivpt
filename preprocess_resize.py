#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简单图片预处理脚本：将文件夹下所有图片resize到256x256
保存到新文件夹（原文件夹名_256）
"""

import os
import argparse
from PIL import Image
from tqdm import tqdm
from multiprocessing import Pool, cpu_count


def resize_single_image(args):
    """
    处理单张图片
    
    Args:
        args: (input_path, output_path)
    """
    input_path, output_path = args
    try:
        # 打开图片
        img = Image.open(input_path).convert('RGB')
        # Resize到256x256
        img_resized = img.resize((256, 256), Image.BICUBIC)
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 保存图片
        img_resized.save(output_path, quality=95)
        return input_path, True, None
    except Exception as e:
        return input_path, False, str(e)


def find_images(root_dir, extensions=None, recursive=True):
    """
    查找目录下的所有图片文件
    
    Args:
        root_dir: 根目录
        extensions: 图片扩展名列表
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


def preprocess_folder(input_dir, num_workers=None, overwrite=False):
    """
    预处理文件夹：将所有图片resize到256x256，保存到新文件夹
    
    Args:
        input_dir: 输入目录
        num_workers: 多进程数量，None表示使用CPU核心数
        overwrite: 是否覆盖已存在的文件
    """
    # 生成输出目录名（原目录名_256）
    input_dir = os.path.abspath(input_dir)
    parent_dir = os.path.dirname(input_dir)
    folder_name = os.path.basename(input_dir)
    output_dir = os.path.join(parent_dir, f"{folder_name}_256")
    
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    
    # 查找所有图片
    print(f"正在查找图片文件...")
    image_paths = find_images(input_dir)
    print(f"找到 {len(image_paths)} 张图片")
    
    if len(image_paths) == 0:
        print("未找到任何图片文件！")
        return
    
    # 准备输出路径（保持目录结构）
    tasks = []
    skipped = 0
    
    for img_path in image_paths:
        # 保持相对路径结构
        rel_path = os.path.relpath(img_path, input_dir)
        out_path = os.path.join(output_dir, rel_path)
        
        # 检查是否已存在
        if not overwrite and os.path.exists(out_path):
            skipped += 1
            continue
            
        tasks.append((img_path, out_path))
    
    if skipped > 0:
        print(f"跳过 {skipped} 个已存在的文件（使用 --overwrite 可覆盖）")
    
    if len(tasks) == 0:
        print("所有文件都已处理完成！")
        return
    
    # 多进程处理
    if num_workers is None:
        num_workers = min(cpu_count(), 8)  # 最多8个进程
    
    print(f"使用 {num_workers} 个进程处理图片...")
    print(f"目标尺寸: 256x256")
    
    failed = []
    with Pool(num_workers) as pool:
        results = list(tqdm(
            pool.imap(resize_single_image, tasks),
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
    
    print(f"\n处理后的图片保存在: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='图片预处理：将文件夹下所有图片resize到256x256')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='输入图片目录（例如: /path/to/RainTrainL）')
    parser.add_argument('--num_workers', type=int, default=None,
                        help='多进程数量（默认使用CPU核心数）')
    parser.add_argument('--overwrite', action='store_true',
                        help='覆盖已存在的文件')
    
    args = parser.parse_args()
    
    # 检查输入目录是否存在
    if not os.path.exists(args.input_dir):
        print(f"错误: 输入目录不存在: {args.input_dir}")
        return
    
    # 执行预处理
    preprocess_folder(
        input_dir=args.input_dir,
        num_workers=args.num_workers,
        overwrite=args.overwrite
    )


if __name__ == '__main__':
    main()

