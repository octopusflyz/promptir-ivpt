# CUDA_VISIBLE_DEVICES=7 python test.py \
#  --mode 3 \
#  --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
#  --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
#  --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
#  --ckpt_name "epoch=119-step=1068240.ckpt" \
#  --output_path "output/all/"

# CUDA_VISIBLE_DEVICES=1 python test.py \
#  --mode 3 \
#  --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
#  --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
#  --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
#  --ckpt_name "epoch=85-step=765572.ckpt" \
#  --output_path "output/all/origin/85"

#  CUDA_VISIBLE_DEVICES=2 python test.py \
#  --mode 3 \
#  --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
#  --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
#  --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
#  --ckpt_name "all3_1v1_dot.ckpt" \
#  --output_path "output/all3_rec/L_1v1_dot/" 

 CUDA_VISIBLE_DEVICES=5 python test.py \
 --mode 1 \
 --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
 --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
 --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
 --ckpt_name "normalize_proto.ckpt" \
 --output_path "output/normalize_proto_rain/rainH/notile/" 