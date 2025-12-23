# CUDA_VISIBLE_DEVICES="7,5,6,4,3,2" python train.py \
#  --derain_dir "/mnt/netdisk2/zhangyf/datasets/RainTrainL/" \
#  --denoise_dir "/mnt/netdisk2/zhangyf/datasets/Denoise/train/" \
#  --dehaze_dir "/mnt/netdisk2/zhangyf/datasets/OTS/" \
#  --ckpt_dir "train_ckpt/15proto_all3_1v1_dot/"\
#  --resume_from_checkpoint "train_ckpt/15proto_all3_1v1_dot/"\
#  --batch_size 4 \
#  --num_gpus 6

 
CUDA_VISIBLE_DEVICES="2,1,5,6,3,4" python train.py \
 --derain_dir "/mnt/netdisk2/zhangyf/datasets/RainTrainL/" \
 --ckpt_dir "train_ckpt/mambair_ss2d/v2_L/"\
 --resume_from_checkpoint "train_ckpt/mambair_ss2d/v2_L/"\
 --batch_size 4 \
 --de_type derain \
 --num_gpus 6