export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export DATASET_DIR='data_splits/chestxray/images/'
export TRAIN_LIST='data_splits/chestxray/train_official.txt'
export VAL_LIST='data_splits/chestxray/val_official.txt'
export TEST_LIST='data_splits/chestxray/test_official.txt'
export FINETUNE_MODEL='models/vit-s_CXR_0.3M_mae.pth'
# export FINETUNE_MODEL='train_outputs/vit-s-CXR-overparam_8_partial_linear/checkpoint-best.pth'


export SAVE_DIR='train_outputs/vit-s-CXR-overparam_2_partial_linear'
OMP_NUM_THREADS=1 python -m torch.distributed.launch \
    --master_port=29502 \
    --nproc_per_node=6 \
    --use_env main_finetune_chestxray.py \
    --dataset 'chestxray' \
    --batch_size 128 \
    --finetune ${FINETUNE_MODEL} \
    --epochs 150 \
    --accum_iter 2 \
    --input_size 224 \
    --blr 2.5e-4 --layer_decay 0.55 --weight_decay 0.0 \
    --min_lr 1e-5 \
    --lr 0.001 \
    --global_pool \
    --seed 0 \
    --optimizer 'adamw' \
    --smoothing 0.1 \
    --remode pixel \
    --recount 1 \
    --model vit_small_patch16 \
    --warmup_epochs 5 \
    --drop_path 0.2 --mixup 0 --cutmix 0 --reprob 0 --vit_dropout_rate 0 \
    --data_path ${DATASET_DIR} \
    --output_dir ${SAVE_DIR} \
    --log_dir ${SAVE_DIR} \
    --num_workers 10 \
    --train_list ${TRAIN_LIST} \
    --val_list ${VAL_LIST} \
    --test_list ${TEST_LIST} \
    --nb_classes 14 \
    --eval_interval 15 \
    --build_timm_transform \
    --aa 'rand-m6-mstd0.5-inc1' \
    --overparam \
    --depth 2 


# export SAVE_DIR='train_outputs/vit-s-CXR-overparam_8_partial_linear'
# OMP_NUM_THREADS=1 python -m torch.distributed.launch \
#     --master_port=29502 \
#     --nproc_per_node=6 \
#     --use_env main_finetune_chestxray.py \
#     --dataset 'chestxray' \
#     --batch_size 128 \
#     --finetune ${FINETUNE_MODEL} \
#     --epochs 50 \
#     --accum_iter 2 \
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
#     --model vit_small_patch16 \
#     --warmup_epochs 5 \
#     --drop_path 0.2 --mixup 0 --cutmix 0 --reprob 0 --vit_dropout_rate 0 \
#     --data_path ${DATASET_DIR} \
#     --output_dir ${SAVE_DIR} \
#     --log_dir ${SAVE_DIR} \
#     --num_workers 10 \
#     --train_list ${TRAIN_LIST} \
#     --val_list ${VAL_LIST} \
#     --test_list ${TEST_LIST} \
#     --nb_classes 14 \
#     --eval_interval 15 \
#     --build_timm_transform \
#     --aa 'rand-m6-mstd0.5-inc1' \
#     --overparam \
#     --depth 8


# export SAVE_DIR='train_outputs/vit-s-CXR-overparam_12_partial_linear'
# OMP_NUM_THREADS=1 python -m torch.distributed.launch \
#     --master_port=29502 \
#     --nproc_per_node=6 \
#     --use_env main_finetune_chestxray.py \
#     --dataset 'chestxray' \
#     --batch_size 128 \
#     --finetune ${FINETUNE_MODEL} \
#     --epochs 50 \
#     --accum_iter 2 \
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
#     --model vit_small_patch16 \
#     --warmup_epochs 5 \
#     --drop_path 0.2 --mixup 0 --cutmix 0 --reprob 0 --vit_dropout_rate 0 \
#     --data_path ${DATASET_DIR} \
#     --output_dir ${SAVE_DIR} \
#     --log_dir ${SAVE_DIR} \
#     --num_workers 10 \
#     --train_list ${TRAIN_LIST} \
#     --val_list ${VAL_LIST} \
#     --test_list ${TEST_LIST} \
#     --nb_classes 14 \
#     --eval_interval 15 \
#     --build_timm_transform \
#     --aa 'rand-m6-mstd0.5-inc1' \
#     --overparam \
#     --depth 12




# export SAVE_DIR='train_outputs/vit-s-CXR-overparam_16_partial_linear'
# OMP_NUM_THREADS=1 python -m torch.distributed.launch \
#     --master_port=29502 \
#     --nproc_per_node=6 \
#     --use_env main_finetune_chestxray.py \
#     --dataset 'chestxray' \
#     --batch_size 128 \
#     --finetune ${FINETUNE_MODEL} \
#     --epochs 50 \
#     --accum_iter 2 \
#     --input_size 224 \
#     --blr 2.5e-4 --layer_decay 0.55 --weight_decay 0.05 \
#     --min_lr 1e-5 \
#     --lr 0.0005 \
#     --global_pool \
#     --seed 0 \
#     --optimizer 'adamw' \
#     --smoothing 0.1 \
#     --remode pixel \
#     --recount 1 \
#     --model vit_small_patch16 \
#     --warmup_epochs 5 \
#     --drop_path 0.2 --mixup 0 --cutmix 0 --reprob 0 --vit_dropout_rate 0 \
#     --data_path ${DATASET_DIR} \
#     --output_dir ${SAVE_DIR} \
#     --log_dir ${SAVE_DIR} \
#     --num_workers 10 \
#     --train_list ${TRAIN_LIST} \
#     --val_list ${VAL_LIST} \
#     --test_list ${TEST_LIST} \
#     --nb_classes 14 \
#     --eval_interval 15 \
#     --build_timm_transform \
#     --aa 'rand-m6-mstd0.5-inc1' \
#     --overparam \
#     --depth 16 \
#     --clip_grad 1.0