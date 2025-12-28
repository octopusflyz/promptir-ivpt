# CUDA_VISIBLE_DEVICES="7,5,6,4,3,2" python train.py \
#  --derain_dir "/mnt/netdisk2/zhangyf/datasets/RainTrainL/" \
#  --denoise_dir "/mnt/netdisk2/zhangyf/datasets/Denoise/train/" \
#  --dehaze_dir "/mnt/netdisk2/zhangyf/datasets/OTS/" \
#  --ckpt_dir "train_ckpt/15proto_all3_1v1_dot/"\
#  --resume_from_checkpoint "train_ckpt/15proto_all3_1v1_dot/"\
#  --batch_size 4 \
#  --num_gpus 6

 
CUDA_VISIBLE_DEVICES="9,8,7,6,5,4,0,2" python train.py \
 --derain_dir "/mnt/netdisk2/zhangyf/datasets/RainTrainH/" \
 --ckpt_dir "train_ckpt/mambair_ss2d/v14_H_final/"\
 --resume_from_checkpoint "train_ckpt/mambair_ss2d/v14_H_final/"\
 --batch_size 1 \
 --de_type derain \
 --num_gpus 8