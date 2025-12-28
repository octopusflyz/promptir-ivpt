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

# 示例：测试去雨任务（使用分块方法）
# CUDA_VISIBLE_DEVICES=1 python test_tile.py \
#  --mode 1 \
#  --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
#  --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
#  --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
#  --ckpt_name "rainH_1v1_dot.ckpt" \
#  --output_path "output/tile/derain/" \
#  --tile_size 128 \
#  --tile_overlap 32

# 示例：测试所有任务（使用分块方法）
# CUDA_VISIBLE_DEVICES=1 python test_tile.py \
#  --mode 3 \
#  --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
#  --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
#  --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
#  --ckpt_name "epoch=119-step=1068240.ckpt" \
#  --output_path "output/tile/all/" \
#  --tile_size 128 \
#  --tile_overlap 32

# 实际运行命令（根据你的需求取消注释并修改）
CUDA_VISIBLE_DEVICES=7 python test_tile.py \
 --mode 1 \
 --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
 --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
 --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
 --ckpt_name "v8-L-cosine.ckpt" \
 --output_path "output/mambair_ss2d/v8_tile_visualize/" \
 --tile_size 128 \
 --tile_overlap  64 \
 --stitch_method gaussian
 
 
 

 

