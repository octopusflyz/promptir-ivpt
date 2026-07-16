# unset LD_LIBRARY_PATH 
# source ~/miniconda3/etc/profile.d/conda.sh 
CUDA_VISIBLE_DEVICES="0,4,5,7" python train.py \
 --derain_dir "/mnt/netdisk2/zhangyf/datasets/RainTrainL/" \
 --denoise_dir "/mnt/netdisk2/zhangyf/datasets/Denoise/train/" \
 --dehaze_dir "/mnt/netdisk2/zhangyf/datasets/OTS/" \
 --ckpt_dir "train_ckpt/dual_5proto_all3_cos_2_0.1/"\
 --resume_from_checkpoint "train_ckpt/dual_5proto_all3_cos_2_0.1/"\
 --batch_size 4 \
 --num_gpus 4 \
 --epochs 150

 
# CUDA_VISIBLE_DEVICES="0,1,2,3" python train.py \
#  --derain_dir "/mnt/netdisk2/zhangyf/datasets/RainTrainH/" \
#  --ckpt_dir "train_ckpt/mambair_ss2d/v14_H_final/"\
#  --resume_from_checkpoint "train_ckpt/mambair_ss2d/v14_H_final/"\
#  --batch_size 2 \
#  --de_type derain \
#  --num_gpus 4