# CUDA_VISIBLE_DEVICES="7,3,4,6" python train.py \
#  --derain_dir "/mnt/netdisk2/zhangyf/datasets/RainTrainL/" \
#  --denoise_dir "/mnt/netdisk2/zhangyf/datasets/Denoise/train/" \
#  --dehaze_dir "/mnt/netdisk2/zhangyf/datasets/OTS/" \
#  --ckpt_dir "train_ckpt/my_all3"\
#  --resume_from_checkpoint "train_ckpt/my_all3/"\
#  --batch_size 4
 
CUDA_VISIBLE_DEVICES="0,1,2,3,4,5" python train.py \
 --derain_dir "/mnt/netdisk2/zhangyf/datasets/RainTrainL_256/" \
 --ckpt_dir "train_ckpt/feature_add/rain_256"\
 --resume_from_checkpoint "train_ckpt/feature_add/rain_256/"\
 --batch_size 4 \
 --de_type derain \
 --num_gpus 6 