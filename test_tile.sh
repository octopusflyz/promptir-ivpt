# 使用分块方法测试脚本
# 示例：测试去噪任务（使用分块方法）
# CUDA_VISIBLE_DEVICES=0 python test_tile.py \
#  --mode 0 \
#  --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
#  --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
#  --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
#  --ckpt_name "model.ckpt" \
#  --output_path "output/tile/" \
#  --tile_size 128 \
#  --tile_overlap 32

# 真实雨数据集测试（没有 target）示例
# 添加 --load_gt False 参数来跳过加载 ground truth
# CUDA_VISIBLE_DEVICES=4 python test_tile.py \
#  --mode 1 \
#  --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
#  --derain_path "/mnt/netdisk2/zhangyf/datasets/DNN-SIRR/" \
#  --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
#  --ckpt_name "v14-H-final.ckpt" \
#  --output_path "output/test/" \
#  --tile_size 128 \
#  --tile_overlap  72 \
#  --stitch_method gaussian \
#  --load_gt False

# 示例：测试所有任务（使用分块方法）
# CUDA_VISIBLE_DEVICES=1 python test_tile.py \
#  --mode 3 \
#  --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
#  --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
#  --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
#  --ckpt_name "epoch=119-step=1068240.ckpt" \
#  --output_path "output/tile/all/" \
#  --tile_size 128 \
#  --tile_overlap 32--output_path "output/review/IVIPC_DQA/tile" \

# 实际运行命令（真实雨数据集测试，没有 target）
# 添加 --load_gt False 参数来跳过加载 ground truth
CUDA_VISIBLE_DEVICES=7 python test_tile.py \
 --mode 1 \
 --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
 --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
 --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
 --ckpt_name "v14-H-final.ckpt" \
 --output_path "output/test" \
 --tile_size 128 \
 --tile_overlap  72 \
 --stitch_method gaussian \
 --load_gt True
 
 
 

 

