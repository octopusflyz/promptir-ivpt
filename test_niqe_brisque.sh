#!/bin/bash
# 真实雨数据集 NIQE & BRISQUE 测试脚本

# 设置 CUDA 设备
export CUDA_VISIBLE_DEVICES=0

# 参数设置
CKPT_NAME="v14-H-final.ckpt"  # checkpoint 文件名
DATASET="/mnt/netdisk2/zhangyf/datasets/IVIPC_DQA"       # 数据集名称 (注意：传入父目录，不是 input 子目录)
TILE_SIZE=256             # 分块大小
TILE_OVERLAP=64           # 分块重叠大小

# 输出路径
OUTPUT_PATH="output/real"

echo "=========================================="
echo "真实雨数据集 NIQE & BRISQUE 测试"
echo "=========================================="
echo "Checkpoint: ${CKPT_NAME}"
echo "数据集: ${DATASET}"
echo "分块大小: ${TILE_SIZE}, 重叠: ${TILE_OVERLAP}"
echo "=========================================="

# 运行测试
python test_niqe_brisque.py \
    --cuda 0 \
    --ckpt_name ${CKPT_NAME} \
    --dataset ${DATASET} \
    --tile_size ${TILE_SIZE} \
    --tile_overlap ${TILE_OVERLAP} \
    --output_path ${OUTPUT_PATH}

echo "测试完成!"
echo "输出保存在: ${OUTPUT_PATH}"
