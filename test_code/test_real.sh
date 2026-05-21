
 CUDA_VISIBLE_DEVICES=7 python test_real.py \
 --mode 1 \
 --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
 --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
 --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
 --ckpt_name "v14-H-final.ckpt" \
 --output_path "output/rain-H/IVIPC_DQA/tile/" \
 --tile_size 128 \
 --tile_overlap 72 \
 --stitch_method gaussian