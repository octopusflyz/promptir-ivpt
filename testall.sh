CUDA_VISIBLE_DEVICES=5 python testall.py \
 --mode 3 \
 --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
 --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
 --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
 --output_path "output/all3/compare/90-119/" \
 --start_epoch 90 \
 --end_epoch  119 \
 --output_txt "output/90-119test_results.txt"