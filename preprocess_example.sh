#!/bin/bash
# 图片预处理示例脚本

# 方式1: 使用简单的resize脚本（推荐，最简单）
# 将RainTrainL文件夹下所有图片resize到256x256，保存到RainTrainL_256
python preprocess_resize.py \
    --input_dir /mnt/netdisk2/zhangyf/datasets/RainTrainL \
    --overwrite

# # 处理rainy子文件夹
# python preprocess_resize.py \
#     --input_dir /mnt/netdisk2/zhangyf/datasets/RainTrainL/rainy \
#     --overwrite

# # 处理gt子文件夹
# python preprocess_resize.py \
#     --input_dir /mnt/netdisk2/zhangyf/datasets/RainTrainL/gt \
#     --overwrite

# # 方式2: 使用单个目录预处理脚本（支持多种处理方式）
# # 预处理去雨数据集的rainy目录
# python utils/preprocess_images.py \
#     --input_dir /mnt/netdisk2/zhangyf/datasets/RainTrainL/rainy \
#     --output_dir /mnt/netdisk2/zhangyf/datasets/RainTrainL_processed/rainy \
#     --target_size 256 \
#     --method crop_base \
#     --base 16 \
#     --overwrite

# # 方式3: 使用批量预处理脚本
# # 一次性处理所有数据集
# python preprocess_all_datasets.py \
#     --derain_dir /mnt/netdisk2/zhangyf/datasets/RainTrainL \
#     --derain_output /mnt/netdisk2/zhangyf/datasets/RainTrainL_processed \
#     --denoise_dir /mnt/netdisk2/zhangyf/datasets/Denoise/train \
#     --denoise_output /mnt/netdisk2/zhangyf/datasets/Denoise_processed/train \
#     --target_size 256 \
#     --method crop_base \
#     --base 16

