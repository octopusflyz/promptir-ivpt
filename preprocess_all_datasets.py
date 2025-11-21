#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量预处理所有数据集
统一图片尺寸，便于训练
"""

import os
import argparse
from utils.preprocess_images import preprocess_dataset


def preprocess_derain_dataset(input_dir, output_dir, target_size=256, method='crop_base', base=16):
    """
    预处理去雨数据集
    去雨数据集通常包含 rainy/ 和 gt/ 两个子目录
    """
    print("=" * 60)
    print("预处理去雨数据集")
    print("=" * 60)
    
    # 处理rainy目录
    rainy_input = os.path.join(input_dir, 'rainy')
    rainy_output = os.path.join(output_dir, 'rainy')
    if os.path.exists(rainy_input):
        print(f"\n处理rainy图片: {rainy_input} -> {rainy_output}")
        preprocess_dataset(
            input_dir=rainy_input,
            output_dir=rainy_output,
            target_size=target_size,
            method=method,
            base=base,
            overwrite=False,
            keep_structure=True
        )
    else:
        print(f"警告: 未找到 {rainy_input}")
    
    # 处理gt目录
    gt_input = os.path.join(input_dir, 'gt')
    gt_output = os.path.join(output_dir, 'gt')
    if os.path.exists(gt_input):
        print(f"\n处理gt图片: {gt_input} -> {gt_output}")
        preprocess_dataset(
            input_dir=gt_input,
            output_dir=gt_output,
            target_size=target_size,
            method=method,
            base=base,
            overwrite=False,
            keep_structure=True
        )
    else:
        print(f"警告: 未找到 {gt_input}")


def preprocess_denoise_dataset(input_dir, output_dir, target_size=256, method='crop_base', base=16):
    """
    预处理去噪数据集
    """
    print("=" * 60)
    print("预处理去噪数据集")
    print("=" * 60)
    
    if os.path.exists(input_dir):
        print(f"\n处理图片: {input_dir} -> {output_dir}")
        preprocess_dataset(
            input_dir=input_dir,
            output_dir=output_dir,
            target_size=target_size,
            method=method,
            base=base,
            overwrite=False,
            keep_structure=True
        )
    else:
        print(f"警告: 未找到 {input_dir}")


def preprocess_dehaze_dataset(input_dir, output_dir, target_size=256, method='crop_base', base=16):
    """
    预处理去雾数据集
    去雾数据集通常包含 input/ 和 target/ 两个子目录
    """
    print("=" * 60)
    print("预处理去雾数据集")
    print("=" * 60)
    
    # 处理input目录
    input_subdir = os.path.join(input_dir, 'input')
    output_subdir = os.path.join(output_dir, 'input')
    if os.path.exists(input_subdir):
        print(f"\n处理input图片: {input_subdir} -> {output_subdir}")
        preprocess_dataset(
            input_dir=input_subdir,
            output_dir=output_subdir,
            target_size=target_size,
            method=method,
            base=base,
            overwrite=False,
            keep_structure=True
        )
    else:
        print(f"警告: 未找到 {input_subdir}")
    
    # 处理target目录
    target_subdir = os.path.join(input_dir, 'target')
    output_target = os.path.join(output_dir, 'target')
    if os.path.exists(target_subdir):
        print(f"\n处理target图片: {target_subdir} -> {output_target}")
        preprocess_dataset(
            input_dir=target_subdir,
            output_dir=output_target,
            target_size=target_size,
            method=method,
            base=base,
            overwrite=False,
            keep_structure=True
        )
    else:
        print(f"警告: 未找到 {target_subdir}")


def main():
    parser = argparse.ArgumentParser(description='批量预处理所有数据集')
    parser.add_argument('--derain_dir', type=str, default=None,
                        help='去雨数据集目录（包含rainy/和gt/子目录）')
    parser.add_argument('--derain_output', type=str, default=None,
                        help='去雨数据集输出目录')
    parser.add_argument('--denoise_dir', type=str, default=None,
                        help='去噪数据集目录')
    parser.add_argument('--denoise_output', type=str, default=None,
                        help='去噪数据集输出目录')
    parser.add_argument('--dehaze_dir', type=str, default=None,
                        help='去雾数据集目录（包含input/和target/子目录）')
    parser.add_argument('--dehaze_output', type=str, default=None,
                        help='去雾数据集输出目录')
    parser.add_argument('--target_size', type=int, default=256,
                        help='目标尺寸（整数表示正方形，如256表示256x256）')
    parser.add_argument('--method', type=str, default='crop_base',
                        choices=['resize', 'crop', 'crop_base', 'pad'],
                        help='处理方式')
    parser.add_argument('--base', type=int, default=16,
                        help='如果method=crop_base，先裁剪到base的倍数')
    
    args = parser.parse_args()
    
    # 处理去雨数据集
    if args.derain_dir and args.derain_output:
        preprocess_derain_dataset(
            input_dir=args.derain_dir,
            output_dir=args.derain_output,
            target_size=args.target_size,
            method=args.method,
            base=args.base
        )
    
    # 处理去噪数据集
    if args.denoise_dir and args.denoise_output:
        preprocess_denoise_dataset(
            input_dir=args.denoise_dir,
            output_dir=args.denoise_output,
            target_size=args.target_size,
            method=args.method,
            base=args.base
        )
    
    # 处理去雾数据集
    if args.dehaze_dir and args.dehaze_output:
        preprocess_dehaze_dataset(
            input_dir=args.dehaze_dir,
            output_dir=args.dehaze_output,
            target_size=args.target_size,
            method=args.method,
            base=args.base
        )
    
    print("\n" + "=" * 60)
    print("所有数据集预处理完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()

