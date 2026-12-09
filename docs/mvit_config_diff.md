# Perbedaan Konfigurasi MViTv2-S (WL-BISINDO vs Asli Kinetics-400)

Dokumen ini mencatat seluruh perbedaan antara konfigurasi dasar resmi MMAction2 v1.2.0:
`mmaction2/configs/recognition/mvit/mvit-small-p244_32xb16-16x4x1-200e_kinetics400-rgb.py`
dengan konfigurasi penelitian WL-BISINDO:
`configs/mmaction/mvit_s_wlbisindo.py`.

Sesuai instruksi Tahap 8, **HANYA** parameter yang diperintahkan yang diubah. Semua pengaturan lain (augmentasi termasuk horizontal flip, optimizer AdamW, scheduler linear warmup + cosine annealing, 200 epoch, pipeline evaluasi) dipertahankan persis sama seperti aslinya.

---

## Ringkasan Perbedaan

| Parameter / Komponen | Config Asli (Kinetics-400) | Config WL-BISINDO (`mvit_s_wlbisindo.py`) | Alasan / Rujukan |
| :--- | :--- | :--- | :--- |
| **`model.cls_head.num_classes`** | `400` | `32` | Jumlah kelas kosakata BISINDO (32 kelas kata). |
| **`model.data_preprocessor.blending`** | `MixupBlending(num_classes=400)`, `CutmixBlending(num_classes=400)` | `MixupBlending(num_classes=32)`, `CutmixBlending(num_classes=32)` | Target augmentasi Mixup/CutMix harus sesuai dengan jumlah kelas output (32). |
| **`load_from`** | `None` | URL checkpoint resmi Kinetics-400 dari `metafile.yml` mmaction2 v1.2.0 | Bobot backbone dimuat dari model pra-latih, kepala klasifikasi dibuang & diinisialisasi ulang karena ketidakcocokan dimensi (400 vs 32). |
| **`data_root` & `data_root_val`** | `data/kinetics400/videos_train`, `..._val` | `data/videos_256` | Video BISINDO dengan sisi pendek 256 px. |
| **`ann_file_train`, `ann_file_val`, `ann_file_test`** | `data/kinetics400/..._videos.txt` | `data/mmaction_ann/{split}_{train,val,test}.txt` | File anotasi per split (A, B1–B5) yang WAJIB ditentukan melalui variabel lingkungan `SPLIT` (tanpa default). Jika `SPLIT` tidak ada atau tidak valid, config melempar `ValueError`. |
| **`train_dataloader.batch_size`** | `8` (pada 32 GPU = 512 total) | `6` (pada 1 GPU TITAN RTX 24 GB) | Uji server menunjukkan `batch_size=8` (16 klip) mengalami OOM (22,7 GB dari 23,5 GB). Pengukuran memori puncak backbone (presisi penuh): 8 klip = 11,7 GB, 12 klip = 17,4 GB. Maka `batch_size=6` (12 klip dengan `repeat_sample=2`) dipilih agar aman dengan sisa VRAM ~6 GB. |
| **`num_workers`** | `8` | `4` | Server memiliki 6 core CPU; 4 pekerja per dataloader menjaga efisiensi I/O tanpa menyebabkan perebutan CPU (contention). |
| **`val_evaluator` & `test_evaluator`** | `dict(type='AccMetric')` (default hanya top-1/top-5) | `dict(type='AccMetric', metric_list=('top_k_accuracy', 'mean_class_accuracy'), metric_options=dict(top_k_accuracy=dict(topk=(1, 5))))` | Mengaktifkan metrik `top_k_accuracy` (top-1, top-5) dan `mean_class_accuracy` (`acc/mean1`). |
| **`default_hooks.checkpoint`** | `interval=3, max_keep_ckpts=5` | `interval=1, save_best='acc/mean1', rule='greater', save_last=True, max_keep_ckpts=3` | Validasi & evaluasi best checkpoint setiap epoch berdasarkan mean class accuracy; menyimpan checkpoint terakhir (`last.pth`) untuk keperluan resume pelatihan; membatasi checkpoint tersimpan agar hemat ruang disk. |
| **`default_hooks.logger`** | `interval=100` | `interval=20` | Log dicatat setiap 20 iterasi untuk memonitor progres batch secara detail. |
| **`randomness`** | Tidak didefinisikan secara eksplisit di leaf config | `dict(seed=0, deterministic=False)` | Reproduksibilitas eksperimen dengan seed 0 sesuai penamaan `run_id` (`{split}_mvit_s0`). |
| **`auto_scale_lr`** | `enable=True, base_batch_size=256` | `enable=True, base_batch_size=256` (diwariskan) | Penskalaan otomatis: $\text{lr} = 0.0016 \times 6 / 256 = 3.75\times 10^{-5}$ ($3.75\text{e-}5$), dengan iterasi 1 warmup ($0.01\times$) $\approx 3.75\times 10^{-7}$. |

---

## Parameter yang Dipertahankan Persis Sama (Tanpa Perubahan)

1. **Arsitektur Backbone & Head**:
   - `MViT(arch='small', drop_path_rate=0.2)`
   - `MViTHead(in_channels=768, label_smooth_eps=0.1, average_clips='prob')`
2. **Augmentasi Pelatihan**:
   - `DecordInit`, `SampleFrames(clip_len=16, frame_interval=4, num_clips=1)`
   - `DecordDecode`, `Resize(scale=(-1, 256))`
   - `PytorchVideoWrapper(op='RandAugment', magnitude=7, num_layers=4)`
   - `RandomResizedCrop`, `Resize(scale=(224, 224), keep_ratio=False)`
   - `Flip(flip_ratio=0.5)`
   - `RandomErasing(erase_prob=0.25, mode='rand')`
   - `RepeatAugDataset(num_repeats=2, sample_once=True)`
3. **Pipeline Validasi & Uji**:
   - Validasi: `SampleFrames(clip_len=16, frame_interval=4, num_clips=1)`, `Resize(scale=(-1, 256))`, `CenterCrop(crop_size=224)`
   - Uji: `SampleFrames(clip_len=16, frame_interval=4, num_clips=5)`, `Resize(scale=(-1, 224))`, `CenterCrop(crop_size=224)`
4. **Optimasi & Pelatihan**:
   - Optimizer: `AdamW(lr=1.6e-3, betas=(0.9, 0.999), weight_decay=0.05)`
   - `paramwise_cfg=dict(norm_decay_mult=0.0, bias_decay_mult=0.0)`
   - `clip_grad=dict(max_norm=1, norm_type=2)`
   - Scheduler: `LinearLR` (epoch 0–30, start_factor=0.01) dilanjutkan `CosineAnnealingLR` (epoch 30–200, eta_min=1.6e-5)
   - Total Epoch: `200`
