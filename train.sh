CUDA_VISIBLE_DEVICES="7,6,5,1" python train.py \
 --derain_dir "/mnt/netdisk2/zhangyf/datasets/RainTrainL/" \
 --denoise_dir "/mnt/netdisk2/zhangyf/datasets/Denoise/train/" \
 --dehaze_dir "/mnt/netdisk2/zhangyf/datasets/OTS/" \
 --ckpt_dir "train_ckpt/all3_1v1_dot"\
 --resume_from_checkpoint "train_ckpt/all3_1v1_dot/"\
 --batch_size 4 \
 --num_gpus 4

 
# CUDA_VISIBLE_DEVICES="0,5,6,7" python train.py \
#  --derain_dir "/mnt/netdisk2/zhangyf/datasets/RainTrainH/" \
#  --ckpt_dir "train_ckpt/feature_add/rainH_1v1_cosine"\
#  --resume_from_checkpoint "train_ckpt/feature_add/rainH_1v1_cosine/"\
#  --similarity_weight 1 \
#  --batch_size 4 \
#  --de_type derain \
#  --num_gpus 4