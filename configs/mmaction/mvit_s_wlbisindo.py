"""
MViTv2-S configuration for WL-BISINDO 32 classes.
Inherits from mmaction2/configs/recognition/mvit/mvit-small-p244_32xb16-16x4x1-200e_kinetics400-rgb.py.
"""
import os

_base_ = [
    '../../mmaction2/configs/recognition/mvit/mvit-small-p244_32xb16-16x4x1-200e_kinetics400-rgb.py'
]

# 1. Number of classes & Pretrained checkpoint
num_classes = 32

model = dict(
    cls_head=dict(
        num_classes=num_classes
    ),
    data_preprocessor=dict(
        blending=dict(
            type='RandomBatchAugment',
            augments=[
                dict(type='MixupBlending', alpha=0.8, num_classes=num_classes),
                dict(type='CutmixBlending', alpha=1, num_classes=num_classes)
            ]
        )
    )
)

# Pretrained MViTv2-S checkpoint on Kinetics-400 from mmaction2 v1.2.0 metafile.yml
# Head weights are automatically discarded and reinitialized due to shape mismatch (400 -> 32)
load_from = (
    'https://download.openmmlab.com/mmaction/v1.0/recognition/mvit/'
    'mvit-small-p244_32xb16-16x4x1-200e_kinetics400-rgb/'
    'mvit-small-p244_32xb16-16x4x1-200e_kinetics400-rgb_20230201-23284ff3.pth'
)

# 2. Data paths and split annotation lists (WAJIB via environment variable SPLIT)
VALID_SPLITS = {'A', 'B1', 'B2', 'B3', 'B4', 'B5'}
split = os.environ.get('SPLIT')
if not split:
    raise ValueError(
        "Variabel lingkungan 'SPLIT' wajib diset! Contoh: export SPLIT=B1. "
        f"Pilihan split yang valid: {sorted(list(VALID_SPLITS))}"
    )
if split not in VALID_SPLITS:
    raise ValueError(
        f"Nilai variabel lingkungan SPLIT='{split}' tidak valid! "
        f"Pilihan split yang valid: {sorted(list(VALID_SPLITS))}"
    )

data_root = 'data/videos_256'
data_root_val = 'data/videos_256'
ann_file_train = f'data/mmaction_ann/{split}_train.txt'
ann_file_val = f'data/mmaction_ann/{split}_val.txt'
ann_file_test = f'data/mmaction_ann/{split}_test.txt'

# 3. Dataloaders: batch_size=6 per GPU with repeat_sample=2 -> 12 clips/step forward+backward
# Peak memory: ~17.4 GB (measured), safe for TITAN RTX 24 GB (23.5 GB usable)
# num_workers=4 balances I/O with 6 CPU cores
train_dataloader = dict(
    batch_size=6,
    num_workers=4,
    dataset=dict(
        ann_file=ann_file_train,
        data_prefix=dict(video=data_root)
    )
)

val_dataloader = dict(
    batch_size=6,
    num_workers=4,
    dataset=dict(
        ann_file=ann_file_val,
        data_prefix=dict(video=data_root_val)
    )
)

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    dataset=dict(
        ann_file=ann_file_test,
        data_prefix=dict(video=data_root_val)
    )
)

# 4. Evaluator: AccMetric with top_k_accuracy (top 1 & 5) and mean_class_accuracy (mean1)
val_evaluator = dict(
    type='AccMetric',
    metric_list=('top_k_accuracy', 'mean_class_accuracy'),
    metric_options=dict(top_k_accuracy=dict(topk=(1, 5)))
)
test_evaluator = val_evaluator

# Validation loop every epoch
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=200,
    val_begin=1,
    val_interval=1
)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# 5. Checkpoint hook: save_best on mean class accuracy (rule greater), save_last for resume, max_keep_ckpts=3
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='acc/mean1',
        rule='greater',
        save_last=True,
        max_keep_ckpts=3
    ),
    logger=dict(type='LoggerHook', interval=20)
)

# 6. Fixed seed for reproducibility (seed=0 for run_id {split}_mvit_s0)
randomness = dict(seed=0, deterministic=False)
