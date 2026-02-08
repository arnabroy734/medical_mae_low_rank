export CUDA_VISIBLE_DEVICES=0,1
export DATASET_DIR='data_splits/chestxray/images'
export TRAIN_LIST='data_splits/chestxray/train_official.txt'
export VAL_LIST='data_splits/chestxray/val_official.txt'
export TEST_LIST='data_splits/chestxray/test_official.txt'
# export FINETUNE_MODEL='models/vit-b_CXR_0.5M_mae_pre.pth'
# # export FINETUNE_MODEL='train_outputs/vit-s-CXR-overparam_8_partial_linear/checkpoint-best.pth'
# # export FINETUNE_MODEL='models/vit-s_CXR_0.3M_mae_pretrained.pth'

# export SAVE_DIR='train_outputs/vit-b-ChextXray-baseline'
# OMP_NUM_THREADS=1 python -m torch.distributed.launch \
#     --master_port=29500 \
#     --nproc_per_node=2 \
#     --use_env main_finetune_chestxray.py \
#     --dataset 'chestxray' \
#     --batch_size 64 \
#     --finetune ${FINETUNE_MODEL} \
#     --epochs 75 \
#     --accum_iter 4 \
#     --input_size 224 \
#     --blr 2.5e-4 --layer_decay 0.55 --weight_decay 0.05 \
#     --min_lr 1e-5 \
#     --lr 0.001 \
#     --global_pool \
#     --seed 0 \
#     --optimizer 'adamw' \
#     --smoothing 0.1 \
#     --remode pixel \
#     --recount 1 \
#     --model vit_base_patch16 \
#     --warmup_epochs 5 \
#     --drop_path 0.3 --mixup 0 --cutmix 0 --reprob 0 --vit_dropout_rate 0 \
#     --data_path ${DATASET_DIR} \
#     --output_dir ${SAVE_DIR} \
#     --log_dir ${SAVE_DIR} \
#     --train_list ${TRAIN_LIST} \
#     --val_list ${VAL_LIST} \
#     --test_list ${TEST_LIST} \
#     --num_workers 10 \
#     --nb_classes 14 \
#     --eval_interval 20 \
#     --build_timm_transform \
#     --aa 'rand-m10-mstd0.5-inc1' 
#     # --overparam \
#     # --depth 2


export FINETUNE_MODEL='train_outputs/vit-b-ChextXray-baseline/checkpoint-best.pth'
# export FINETUNE_MODEL='train_outputs/vit-s-CXR-overparam_8_partial_linear/checkpoint-best.pth'
# export FINETUNE_MODEL='models/vit-s_CXR_0.3M_mae_pretrained.pth'

export SAVE_DIR='train_outputs/vit-b-ChextXray-overparam-8'
OMP_NUM_THREADS=1 python -m torch.distributed.launch \
    --master_port=29520 \
    --nproc_per_node=2 \
    --use_env main_finetune_chestxray.py \
    --dataset 'chestxray' \
    --batch_size 64 \
    --finetune ${FINETUNE_MODEL} \
    --epochs 150 \
    --accum_iter 4 \
    --input_size 224 \
    --blr 2.5e-4 --layer_decay 0.55 --weight_decay 0.05 \
    --min_lr 1e-5 \
    --lr 0.001 \
    --global_pool \
    --seed 0 \
    --optimizer 'adamw' \
    --smoothing 0.1 \
    --remode pixel \
    --recount 1 \
    --model vit_base_patch16 \
    --warmup_epochs 5 \
    --drop_path 0.3 --mixup 0 --cutmix 0 --reprob 0 --vit_dropout_rate 0 \
    --data_path ${DATASET_DIR} \
    --output_dir ${SAVE_DIR} \
    --log_dir ${SAVE_DIR} \
    --train_list ${TRAIN_LIST} \
    --val_list ${VAL_LIST} \
    --test_list ${TEST_LIST} \
    --num_workers 10 \
    --nb_classes 14 \
    --eval_interval 20 \
    --build_timm_transform \
    --aa 'rand-m10-mstd0.5-inc1' \
    --overparam \
    --depth 8 \
    --clip_grad 0.1