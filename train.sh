# CUDA_VISIBLE_DEVICES="7,3,4,6" python train.py \
#  --derain_dir "/mnt/netdisk2/zhangyf/datasets/RainTrainL/" \
#  --denoise_dir "/mnt/netdisk2/zhangyf/datasets/Denoise/train/" \
#  --dehaze_dir "/mnt/netdisk2/zhangyf/datasets/OTS/" \
#  --ckpt_dir "train_ckpt/my_all3"\
#  --resume_from_checkpoint "train_ckpt/my_all3/"\
#  --batch_size 4
 
 CUDA_VISIBLE_DEVICES="5,0" python train.py \
 --dehaze_dir "/mnt/netdisk2/zhangyf/datasets/OTS/" \
 --ckpt_dir "train_ckpt/dehaze" \
 --resume_from_checkpoint "train_ckpt/dehaze/" \
 --batch_size 4 \
 --de_type dehaze \
 --num_gpus 2