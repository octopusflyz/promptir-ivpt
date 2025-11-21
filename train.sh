# CUDA_VISIBLE_DEVICES="1,3,4" python train.py \
#  --derain_dir "/mnt/netdisk2/zhangyf/datasets/RainTrainL/" \
#  --denoise_dir "/mnt/netdisk2/zhangyf/datasets/Denoise/train/" \
#  --dehaze_dir "/mnt/netdisk2/zhangyf/datasets/OTS/" \
#  --ckpt_dir "train_ckpt/vipt/rain"\
#  --resume_from_checkpoint "train_ckpt/my_all3/"\
#  --batch_size 4
 
#  CUDA_VISIBLE_DEVICES="1,3,4" python train.py \
#  --dehaze_dir "/mnt/netdisk2/zhangyf/datasets/OTS/" \
#  --ckpt_dir "train_ckpt/dehaze" \
#  --resume_from_checkpoint "train_ckpt/dehaze/" \
#  --batch_size 4 \
#  --de_type dehaze \
#  --num_gpus 3

CUDA_VISIBLE_DEVICES="0,1,2,3,4,5" python train.py \
 --derain_dir "/mnt/netdisk2/zhangyf/datasets/RainTrainL_256/" \
 --ckpt_dir "train_ckpt/vipt/rain_256"\
 --resume_from_checkpoint "train_ckpt/vipt/rain_256/"\
 --batch_size 4 \
 --de_type derain \
 --num_gpus 6 