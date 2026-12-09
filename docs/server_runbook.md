# Server Runbook: MViTv2-S MMAction2 (Tahap 8)

Panduan operasional langkah demi langkah untuk menjalankan pelatihan dan evaluasi model video **MViTv2-S** dengan **MMAction2** di server Linux milik pembimbing.

---

## 1. Spesifikasi Lingkungan Server

Lingkungan server sudah terpasang dan teruji:
- **Folder Kerja**: `/path/to/wlbisindo-sign-language-recognition` (semua file hanya berada di dalam folder ini).
- **Environment Conda**: `env-mma310` (Python 3.10.12).
- **Dependencies Kunci**:
  - `torch==2.1.2+cu121`
  - `mmcv==2.1.0`
  - `mmengine==0.10.7`
  - `mmaction2==1.2.0` (editable di `/path/to/wlbisindo-sign-language-recognition/mmaction2`, tag v1.2.0)
  - `decord==0.6.0`
  - `numpy==1.26.4` (dikunci `<2`)
- **Hardware**:
  - GPU: 1x NVIDIA TITAN RTX 24 GB
  - CPU: 6 core
  - FFmpeg: 4.4.2
- **Data Asli**:
  - `data/raw_videos/` berisi 1600 file `.mp4` asli.

---

## 2. Langkah Demi Langkah Eksekusi

### Langkah 2.1: Buat Paket di Mesin Lokal
Di laptop/mesin lokal:
```bash
python src/make_server_package.py
```
Perintah ini akan menghasilkan file `server_pkg.zip` yang berisi kode sumber, konfigurasi, anotasi, metadata, dan dokumentasi tanpa menyertakan video atau file binary besar.

### Langkah 2.2: Unggah Paket ke Server
Gunakan SCP / SFTP untuk mengunggah `server_pkg.zip` ke akun pembimbing:
```bash
scp server_pkg.zip <user>@<host>:/path/to/wlbisindo-sign-language-recognition/
```

### Langkah 2.3: Ekstraksi Paket di Server
Masuk ke server via SSH:
```bash
ssh <user>@<host>
cd /path/to/wlbisindo-sign-language-recognition
unzip -o server_pkg.zip
chmod +x scripts/server/*.sh
```

Struktur folder di server setelah ekstraksi:
```text
/path/to/wlbisindo-sign-language-recognition/
├── COMMIT
├── configs/
│   └── mmaction/
│       └── mvit_s_wlbisindo.py
├── data/
│   ├── keypoints/
│   │   └── meta.csv
│   ├── mmaction_ann/
│   │   ├── A_{train,val,test}.txt
│   │   └── B1-B5_{train,val,test}.txt
│   └── raw_videos/          # 1600 video asli (sudah ada di server)
├── docs/
│   ├── mvit_config_diff.md
│   └── server_runbook.md
├── mmaction2/               # Repository MMAction2 v1.2.0 (sudah ada di server)
├── scripts/
│   └── server/
│       ├── 01_resize_and_verify.sh
│       ├── 02_test_one_epoch.sh
│       ├── 03_train_one_split.sh
│       └── 04_train_all_splits.sh
└── src/
    ├── mmaction/
    │   ├── convert_results.py
    │   └── make_ann_lists.py
    └── video/
        ├── resize_videos.py
        └── verify_videos.py
```

### Langkah 2.4: Buka Sesi Screen
Pelatihan membutuhkan waktu beberapa jam. Gunakan `screen` agar proses tidak terputus jika koneksi SSH terputus:
```bash
screen -S mvit_tahap8
conda activate env-mma310
```

---

## 3. Eksekusi Skrip Pelatihan

### Langkah 3.1: Resize dan Verifikasi Video (1600 Video)
Menjalankan resize ke sisi pendek 256 px dan memverifikasi kesesuaian jumlah frame dengan `meta.csv`:
```bash
bash scripts/server/01_resize_and_verify.sh
```
- **Durasi estimasi**: ~15–25 menit (5 proses paralel).
- Skrip ini otomatis memeriksa kecocokan jumlah frame menggunakan **Decord** dan **PyAV**.
- Jika ada satu pun frame yang tidak cocok, skrip akan berhenti dengan galat.

### Langkah 3.2: Uji Jalan 1 Epoch pada Split B1
Sebelum menjalankan seluruh 200 epoch, lakukan uji jalan cepat 1 epoch:
```bash
bash scripts/server/02_test_one_epoch.sh
```
- Memverifikasi alokasi VRAM GPU TITAN RTX (~12–14 GB).
- Memverifikasi proses forward GPU, backward pass, dan validasi epoch.
- Memeriksa audit pemuatan bobot pretrained (hanya `cls_head` yang boleh tidak termuat karena perubahan 400 -> 32 kelas).
- Memeriksa audit penskalaan learning rate (`--auto-scale-lr` menghasilkan lr dasar $5 \times 10^{-5}$ dan iterasi 1 sebesar $5 \times 10^{-7}$).
- Memverifikasi pengujian checkpoint dengan `test.py --dump` dan konversi metrik ke format standar.

### Langkah 3.3: Jalankan Seluruh Keenam Run Berurutan
Setelah uji 1 epoch berhasil, jalankan keenam run (B1, B2, B3, B4, B5, dan A):
```bash
bash scripts/server/04_train_all_splits.sh
```

**Fitur Ketahanan Run Panjang (Long-Run Resilience)**:
- **Auto-Resume**: Jika server reboot, mati listrik, atau proses terhenti di tengah jalan, cukup jalankan kembali `bash scripts/server/04_train_all_splits.sh`. Skrip `03_train_one_split.sh` otomatis mendeteksi checkpoint terakhir (`last.pth` atau `epoch_*.pth`) dan melanjutkan via opsi `--resume` dari `tools/train.py`.
- **Skip Run Lengkap**: Jika suatu split telah selesai sempurna (`summary.json`, `predictions.csv`, `history.csv` ada), split tersebut akan otomatis dilewati dalam hitungan detik.
- **Log Waktu Mulai & Selesai**: Dicatat secara terpusat di `logs/run_timings.log`.
- **Monitoring Suhu GPU**: Setiap run otomatis menjalankan pemantau suhu GPU latar belakang (background process) yang mencatat output `nvidia-smi` setiap 10 menit ke `logs/gpu_temp_{RUN_ID}.log`.
- **Validasi Silang Otomatis**: Saat evaluasi uji selesai, `convert_results.py` otomatis menghitung ulang seluruh metrik dari `test_dump.pkl` dan membandingkannya dengan cetakan log `tools/test.py` (toleransi `< 5e-5` sesuai presisi 4 desimal log MMAction2).

Untuk keluar dari screen tanpa mematikan proses (detach):
Tekan: `Ctrl + A` lalu `D`.

### Langkah 3.4: Menjalankan HANYA Konversi Hasil Secara Manual (Contoh: B1)
Jika pelatihan dan pengujian suatu split (seperti `B1_mvit_s0`) sudah selesai dan file `test_dump.pkl` serta log sudah tersedia di server, jalankan perintah persis berikut untuk memproses ulang atau memperbaiki hasil konversi tanpa perlu melatih atau menguji ulang model:

```bash
cd /path/to/wlbisindo-sign-language-recognition
conda activate env-mma310

python src/mmaction/convert_results.py \
    --run-id B1_mvit_s0 \
    --split B1 \
    --dump-path results/mvit/B1_mvit_s0/test_dump.pkl \
    --work-dir work_dirs/mvit/B1_mvit_s0 \
    --test-log work_dirs/mvit/B1_mvit_s0/test.log \
    --out-dir results/mvit/B1_mvit_s0 \
    --seed 0
```

*Catatan*: Jika file log uji berada di `logs/train_B1_mvit_s0_*.log` atau `logs/test_*.log`, Anda dapat mengarahkan opsi `--test-log` ke file log tersebut. Perintah ini akan memvalidasi metrik silang, membuat `predictions.csv`, `history.csv`, dan `summary.json`. Setelah `summary.json` terbentuk, skrip `04_train_all_splits.sh` akan secara otomatis mengenali bahwa `B1` sudah selesai dan melanjutkan ke split berikutnya.

---

## 4. Pemantauan & Manajemen Proses

Untuk kembali masuk ke sesi screen:
```bash
screen -r mvit_tahap8
```

Memantau log pelatihan:
```bash
# Pantau log keseluruhan
tail -f logs/04_train_all_splits_*.log

# Atau pantau log per run (misal B1)
tail -f logs/train_B1_mvit_s0_*.log

# Pantau waktu mulai/selesai semua run
cat logs/run_timings.log

# Pantau riwayat suhu GPU tiap 10 menit
cat logs/gpu_temp_B1_mvit_s0.log
```

Memantau GPU secara langsung:
```bash
watch -n 5 nvidia-smi
```

---

## 5. Mengunduh Hasil ke Laptop Lokal

Setelah seluruh 6 run selesai, berkas hasil tersimpan di:
`/path/to/wlbisindo-sign-language-recognition/results/mvit/`

Setiap folder run (`{split}_mvit_s0`) berisi:
- `predictions.csv`
- `history.csv`
- `summary.json`
- `test_dump.pkl`

Unduh folder hasil dari mesin lokal:
```bash
scp -r <user>@<host>:/path/to/wlbisindo-sign-language-recognition/results/mvit ./results/
```

Setelah diunduh ke direktori lokal, `src/aggregate.py` dapat langsung memproses hasilnya tanpa perubahan kode.
