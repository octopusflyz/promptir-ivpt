# CUDA_VISIBLE_DEVICES=5 python testall.py \
#  --mode 3 \
#  --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
#  --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
#  --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
#  --output_path "output/t-estimate/compare/90-119/" \
#  --start_epoch 90 \
#  --end_epoch  119 \
#  --output_txt "output/t-estimate.txt"

 CUDA_VISIBLE_DEVICES=2 python testall.py \
 --mode 3 \
 --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
 --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
 --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
 --output_path "output/dual2/110-119/" \
 --start_epoch 110 \
 --end_epoch  119 \
 --output_txt "output/110-119-dual-2-01.txt"