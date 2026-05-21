# 真实雨数据集 NIQE & BRISQUE 测试脚本
# 使用无参考图像质量评估指标，适用于没有 ground truth 的真实数据集

# 示例：测试 DNN-SIRR 数据集
# CUDA_VISIBLE_DEVICES=4 python test_niqe_brisque.py \
#  --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
#  --dataset "DNN-SIRR" \
#  --ckpt_name "v14-H-final.ckpt" \
#  --output_path "output/niqe_brisque/" \
#  --tile_size 256 \
#  --tile_overlap 64 \
#  --load_gt False

# 示例：测试其他真实雨数据集
# CUDA_VISIBLE_DEVICES=4 python test_niqe_brisque.py \
#  --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
#  --dataset "RainDrop" \
#  --ckpt_name "v14-H-final.ckpt" \
#  --output_path "output/niqe_brisque/" \
#  --tile_size 256 \
#  --tile_overlap 64 \
#  --load_gt False

# 示例：只生成恢复图像，不计算指标（速度快）
# CUDA_VISIBLE_DEVICES=4 python test_niqe_brisque.py \
#  --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
#  --dataset "DNN-SIRR" \
#  --ckpt_name "v14-H-final.ckpt" \
#  --output_path "output/niqe_brisque/" \
#  --tile_size 256 \
#  --tile_overlap 64 \
#  --no_metrics

# 实际运行命令
CUDA_VISIBLE_DEVICES=4 python test_niqe_brisque.py \
 --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
 --dataset "DNN-SIRR/" \
 --ckpt_name "v14-H-final.ckpt" \
 --output_path "output/niqe_brisque/" \
 --tile_size 256 \
 --tile_overlap 72 \
 --load_gt False
