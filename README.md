# Đồ án môn Sinh trắc học – Nhóm 2 (HCMUS, 2026)

> Kho mã nguồn phục vụ **Seminar 2** và **Đồ án cuối kỳ** môn Sinh trắc học – Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM.

---

## 1. Mô tả ngắn và trích dẫn bài báo gốc

### 1.1. Mô tả ngắn bài toán và phương pháp

* **Bài toán:** Phát hiện giọng hát giả mạo (*Singing Voice Deepfake Detection – SVDD*) trên bộ dữ liệu **CtrSVDD** (*SVDD Challenge 2024*), phân loại mẫu đầu vào thành giọng thật (*bona fide*, nhãn `1`) và giọng giả (*spoof / deepfake*, nhãn `0`).
* **Kiến trúc `WavLM + Nes2Net / Nes2Net-X`:**
  * **Front-end SSL (`WavLM-Large`):** trích xuất 25 tầng đặc trưng ẩn (`1024` kênh) và tổng hợp bằng cơ chế **SEA** (*Squeeze-and-Excitation Aggregation*; đồng thời hỗ trợ `WeightedSum` và `AttM`) tạo tensor `(B, 1024, T)`.
  * **Back-end không dùng tầng giảm chiều (`DR-free Nested Res2Net-TDNN`):** chia trực tiếp `1024` kênh thành $s_1 = 8$ nhóm (`128` kênh/nhóm), cho đi nối tầng qua `7` khối lồng nhau `Bottle2neck` ($s_2 = 8$, tích hợp `SEModule`), gộp theo thời gian (`mean` hoặc `ASTP`) và xuất `1` logit qua tầng `Linear`:
    * **`Nes2Net`:** cộng dồn nhánh liền kề + `Conv1d(kernel_size=3)` — **510.769** tham số (`mean`) / **775.089** tham số (`ASTP`).
    * **`Nes2Net-X` & `Nes2Net-X-SeLU`:** nối kênh tích lũy (`torch.cat`) + `Conv2d(kernel_size=(3, 1))` + `weighted_sum` học được — **511.014** tham số (`mean`) / **775.334** tham số (`ASTP`).
* **Huấn luyện & Đánh giá:** khi huấn luyện áp dụng **RawBoost** (`algo = 8`, cắt/lặp `4s` = `64.000` mẫu @ `16 kHz`), làm mượt nhãn `0.05 / 0.95`, hàm mất mát **Binary Focal Loss** (`gamma = 2.0`, `alpha = 0.25`), optimizer `AdamW` kết hợp lịch học `CosineAnnealingLR` (`T_max = 5`); khi đánh giá giữ nguyên độ dài gốc (`test_mode = "full"`, `batch_size = 1`) và đo bằng **EER**, **minDCF**, **TAR@FAR** cùng đường cong **DET**.

### 1.2. Trích dẫn bài báo gốc và tài liệu nền tảng (chuẩn IEEE)

* **[1] Nes2Net (bài báo chính):** T. Liu, D.-T. Truong, R. K. Das, K. A. Lee, and H. Li, *"Nes2Net: A lightweight nested architecture for foundation model driven speech anti-spoofing,"* *IEEE Transactions on Information Forensics and Security*, vol. 20, pp. 12005–12018, 2025, doi: [10.1109/TIFS.2025.3626963](https://doi.org/10.1109/TIFS.2025.3626963) (arXiv: [2504.05657](https://arxiv.org/abs/2504.05657)).
* **[2] WavLM:** S. Chen *et al.*, *"WavLM: Large-scale self-supervised pre-training for full stack speech processing,"* *IEEE Journal of Selected Topics in Signal Processing*, vol. 16, no. 6, pp. 1505–1518, Oct. 2022.
* **[3] CtrSVDD:** Y. Zang *et al.*, *"CtrSVDD: A benchmark dataset and baseline analysis for controlled singing voice deepfake detection,"* in *Proc. INTERSPEECH*, 2024, pp. 4783–4787.
* **[4] RawBoost:** H. Tak, M. Kamble, J. Patino, M. Todisco, and N. Evans, *"RawBoost: A raw data boosting and augmentation method applied to automatic speaker verification anti-spoofing,"* in *Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 2022, pp. 6382–6386.
* **[5] Focal Loss:** T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, *"Focal loss for dense object detection,"* in *Proc. IEEE International Conference on Computer Vision (ICCV)*, 2017, pp. 2980–2988.

### 1.3. Kho mã nguồn gốc tham chiếu (Apache-2.0 License)

* CtrSVDD & WavLM front-end: https://github.com/Liu-Tianchi/Nes2Net
* ASVspoof 2019/2021, ASVspoof 5, In-the-Wild: https://github.com/Liu-Tianchi/Nes2Net_ASVspoof_ITW

### 1.4. Phân định mã tự viết và mã kế thừa

* **Mã kế thừa / đối chiếu từ `Liu-Tianchi/Nes2Net` (Apache-2.0):** kiến trúc back-end (`models/WavLM_Nes2Net*.py`), tiền xử lý & tăng cường RawBoost (`datasetsrawboost_TC.py`, `RawBoost.py`), công thức Binary Focal Loss và lịch huấn luyện (`train.py`, `utils.py`), quy trình suy luận (`easy_inference_demo.py`, `eval.py`) và chỉ số EER/minDCF (`EER_minDCF.py`).
* **Mã do nhóm tự thiết kế và cài đặt:**
  * Khung pipeline 6 stage chuẩn `ABC`/Factory và cấu hình JSON tự chứa (`src/pipeline.py`, `config/*.json`, `main.py`).
  * Hợp nhất 3 biến thể back-end gọn sạch và xử lý an toàn trường hợp `T = 1` trong `src/stage4_model/nes2net_backend.py` & `nes2net_model.py` (khớp mã gốc `max_diff = 0.00e+00`, nạp checkpoint `strict=True`).
  * `WavLMSSLFrontend` (đảo trục `(B, 1024, T)`, sửa lỗi bật `.train()` lúc eval, shim `s3prl` / fallback `torchaudio`) và `src/stage4_model/infer.py` (ánh xạ khóa checkpoint minh bạch, ghi file điểm sạch chống trùng lặp).
  * `BinaryFocalLossImpl` (`src/stage5_loss/focal_loss.py`), `Nes2NetTrainer` tích hợp `WandbLogger` (`src/train.py`, `src/wandb_logger.py`).
  * Mô-đun đọc, lọc và kiểm tra dữ liệu CtrSVDD (`src/data/`).
  * Mô-đun đánh giá bằng NumPy thuần, chọn ngưỡng trên `dev` và vẽ đường DET (`src/stage6_evaluation/`).
  * Toàn bộ bộ kiểm thử unit/smoke (`tests/`), CI bản CPU (`.github/workflows/ci.yml`) và 5 notebook kiểm chứng (`notebooks/01_model.ipynb`–`05_demo.ipynb`).

---

## 2. Cấu trúc thư mục

Xem thêm đặc tả kiến trúc và hợp đồng dữ liệu tại [source_structure.md](source_structure.md), [pipeline.md](pipeline.md), [structure.md](structure.md) và quy ước phát triển tại [SKILL.md](SKILL.md).

```text
Biometrics_Project/
├── .github/workflows/
│   ├── ci.yml                               # CI/CD kiểm thử đơn vị & smoke test bản CPU
│   └── latex-tinytex-synctex-seminar2.yml   # Biên dịch LaTeX báo cáo Seminar 2
├── config/                    # Các file cấu hình JSON tự chứa cho từng biến thể
│   ├── default.json           # Cấu hình mock nhẹ cho smoke test & CI
│   ├── nes2net.json           # Cấu hình WavLM + Nes2Net
│   ├── nes2net_x.json         # Cấu hình WavLM + Nes2Net-X (chính)
│   └── nes2net_x_selu.json    # Cấu hình WavLM + Nes2Net-X-SeLU
├── docs/                      # Bài báo gốc và đề Seminar 1, Seminar 2, Đồ án cuối kỳ
├── notebooks/                 # Notebook kiểm chứng Kaggle/Colab (đã xóa output trước khi commit)
│   ├── 01_model.ipynb         # [HM1] Đếm 511.014 tham số & đối chiếu 1-1 mã gốc tác giả
│   ├── 02_train.ipynb         # [HM2] Chạy thử huấn luyện, focal loss, label smoothing & resume
│   ├── 03_data.ipynb          # [HM3] Thống kê CtrSVDD và tạo tập mẫu nhỏ dùng chung
│   ├── 04_eval.ipynb          # [HM4] Đối chiếu EER/minDCF và vẽ đường DET từ file điểm tác giả
│   └── 05_demo.ipynb          # [HM5] Demo nạp checkpoint WavLM + Nes2Net-X và xuất file điểm cho HM4
├── Report/Seminar2/           # Mã nguồn LaTeX báo cáo Seminar 2 (khớp template Seminar 1)
├── src/
│   ├── data/                  # [HM3] Đọc/lọc nhãn CtrSVDD (protocol.py), dataset.py, check_data.py
│   ├── pipeline.py            # Kết nối tổng thể Stage 1 -> Stage 6 (train / eval / infer)
│   ├── train.py               # [HM2] Vòng lặp huấn luyện đầy đủ (AdamW, Cosine LR, resume, W&B)
│   ├── wandb_logger.py        # [HM2] Tiện ích ghi log Weights & Biases (lazy import, tùy chọn)
│   ├── stage1_input/          # [HM3] audio_reader.py: đọc & chuẩn hóa âm thanh 16 kHz mono
│   ├── stage2_preprocess/     # [HM3] preprocessor.py, rawboost.py: RawBoost (algo=8) & cắt/lặp 4s
│   ├── stage3_batching/       # [HM2/HM3] batch_collator.py: gom batch & label smoothing (0.05/0.95)
│   ├── stage4_model/          # [HM1 + HM5] ssl_frontend.py, nes2net_backend.py, nes2net_model.py, infer.py
│   ├── stage5_loss/           # [HM2] focal_loss.py: Binary Focal Loss (gamma=2.0, alpha=0.25)
│   └── stage6_evaluation/     # [HM4] metrics.py (NumPy thuần), evaluate.py (EER, minDCF, TAR@FAR, DET)
├── tests/                     # Bộ kiểm thử CPU (unit test từng stage, test_data, test_train_and_wandb, test_smoke)
├── main.py                    # Entrypoint CLI thống nhất (train / --full_train / eval / infer)
├── requirements.txt           # Phụ thuộc đầy đủ (Train / Eval / Infer)
├── requirements-ci.txt        # Phụ thuộc nhẹ bản CPU cho CI/CD và unit test cục bộ
├── structure.md               # Phân tích cấu trúc lớp từ mã nguồn gốc tác giả
├── pipeline.md                # Đặc tả Input/Output (shape/dtype) qua từng stage
├── source_structure.md        # Bản đồ kiến trúc mã nguồn mô-đun của nhóm
└── SKILL.md                   # Quy ước thiết kế ABC/Factory, JSON và kiểm thử dùng chung
```

---

## 3. Hướng dẫn cài đặt *(HM5)*

* **Phiên bản Python khuyến nghị:** Python **3.10** hoặc **3.11** (tương thích tốt nhất với `s3prl`, Kaggle GPU và GitHub Actions CI). Khi chỉ chạy unit test trên máy cá nhân (CPU, dùng backbone mock), có thể dùng Python **3.10–3.13**.

### 3.1. Cài đặt nhanh trên máy cá nhân (CPU – viết mã và chạy unit test)

```bash
git clone https://github.com/Thang2005HCMUS/Biometrics_Project.git
cd Biometrics_Project

# Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Hoặc trên Linux / macOS:
# python3 -m venv .venv && source .venv/bin/activate

# Cài bản nhẹ (PyTorch CPU + NumPy + pytest)
pip install --upgrade pip
pip install -r requirements-ci.txt
```

### 3.2. Cài đặt đầy đủ (Huấn luyện / Đánh giá / Suy luận với WavLM thật)

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Lưu ý:** Nếu dùng máy có GPU NVIDIA cục bộ, cài trước phiên bản `torch` và `torchaudio` khớp CUDA của máy theo hướng dẫn tại https://pytorch.org/get-started/locally/, sau đó mới chạy `pip install -r requirements.txt`.

### 3.3. Cài đặt trên Kaggle (GPU T4 / P100)

Kaggle đã cài sẵn `torch` và `torchaudio` hỗ trợ CUDA. Trong notebook Kaggle (bật **GPU** và **Internet ON**), chỉ cần cài bổ sung các gói còn thiếu mà không ghi đè PyTorch CUDA:

```bash
pip install -q gdown soundfile librosa s3prl>=0.4.15
```

> **Xác minh thực tế trên Kaggle (`GPU T4`, `Python 3.13.16`, `torch/torchaudio 2.11.0+cu130`, `s3prl 0.4.18`):** `torchaudio >= 2.2` đã loại bỏ `set_audio_backend` và `torchaudio.sox_effects`, còn `torch >= 2.6` đổi mặc định `weights_only=True`. `WavLMSSLFrontend` đã tích hợp sẵn cơ chế nạp trực tiếp `s3prl.upstream.wavlm.hubconf.wavlm_large`, shim tương thích `ensure_torchaudio_s3prl_compat()` và context `weights_only=False` nên nạp khớp 100% checkpoint tác giả trên Kaggle mà không cần hạ phiên bản PyTorch. Nếu `s3prl` vẫn không khả dụng, `backbone_provider="auto"` sẽ tự chuyển sang dự phòng `TorchaudioWavLMWrapper` (`torchaudio.pipelines.WAVLM_LARGE`).

---

## 4. Cách tải và chuẩn bị dữ liệu

### 4.1. Nguồn tải & Giấy phép

Dự án sử dụng bộ dữ liệu **CtrSVDD** (*SVDD Challenge 2024 – Controlled Singing Voice Deepfake Detection*), phát hành theo giấy phép **CC BY-NC-ND 4.0** (chỉ dùng cho nghiên cứu phi thương mại; **tuyệt đối không commit file âm thanh lên GitHub**).

| Tập | Nguồn Zenodo | File nhãn | Kích thước (bytes) | MD5 | File âm thanh |
| :--- | :--- | :--- | ---: | :--- | :--- |
| Train | [Zenodo 10467648](https://zenodo.org/records/10467648) | `train.txt` | `5019516` | `f1e7e1cb297f6128e3f072703dfeb473` | `train_set.zip` |
| Dev | [Zenodo 10467648](https://zenodo.org/records/10467648) | `dev.txt` | `2595588` | `5f713185a1189e85a16630cf6691a8d8` | `dev_set.zip` |
| Test | [Zenodo 12703261](https://zenodo.org/records/12703261) | `test.txt` | `5491332` | `2d6d99bc2e1f4d1be662c75e112a2cd8` | `test_set.zip` |

Thống kê chuẩn theo file nhãn gốc (ba tập **rời nhau hoàn toàn về ca sĩ**):

| Tập | Số ca sĩ | Tổng mẫu | Bona fide | Spoof |
| :--- | ---: | ---: | ---: | ---: |
| Train | 59 | 84.404 | 12.169 | 72.235 |
| Dev | 55 | 43.625 | 6.547 | 37.078 |
| Test (gồm tấn công A14) | 51 | 92.769 | 13.596 | 79.173 |
| Test, có ACESinger (bỏ A14) | 22 | 67.579 | 13.596 | 53.983 |
| Test, không có ACESinger (bỏ A14 — **chính**) | 12 | 64.734 | 10.751 | 53.983 |

### 4.2. Lưu ý thiếu 4 bộ âm thanh trong Train/Dev trên Zenodo & Cách bổ sung

Do ràng buộc bản quyền, gói `train_set.zip` và `dev_set.zip` trên Zenodo `10467648` không bao gồm âm thanh của 4 bộ dữ liệu tiếng Nhật (**Oniku**, **Ofuton**, **Kiritan**, **JVS-MuSiC**):

- **Train**: có sẵn trên Zenodo **73.643 / 84.404** mẫu (`m4singer`: 43.389, `opencpop`: 30.254); thiếu **10.761** mẫu (`oniku`: 4.406, `ofuton`: 3.584, `jvsmusic`: 2.771).
- **Dev**: có sẵn trên Zenodo **32.048 / 43.625** mẫu (`m4singer`: 32.048); thiếu **11.577** mẫu (`kiritan`: 8.818, `jvsmusic`: 2.759).
- **Test**: `test_set.zip` (Zenodo `12703261`) có **đủ 100% — 92.769 / 92.769** mẫu (`m4singer`: 60.426, `kising`: 26.653, `acesinger`: 5.690).

Khi cần huấn luyện đầy đủ toàn bộ tập Train/Dev, tải riêng 4 bộ dữ liệu gốc theo giấy phép tương ứng và cắt đoạn theo timestamp bằng công cụ chính thức [`SVDDChallenge/SVDD_Utils`](https://github.com/SVDDChallenge/SVDD_Utils).

### 4.3. Cấu trúc thư mục dữ liệu & Lệnh kiểm tra (`src/data/check_data.py`)

Cấu trúc thư mục cục bộ khớp với trường `dataset.base_dir` trong `config/nes2net_x.json`:

```text
SVDD2024/
├── train.txt
├── dev.txt
├── test.txt
├── train_set/   # các file *.flac (tải từ train_set.zip)
├── dev_set/     # các file *.flac (tải từ dev_set.zip)
└── test_set/    # các file *.flac (tải từ test_set.zip)
```

Script `src/data/check_data.py` chỉ dùng thư viện chuẩn Python (không cần cài `torch`/`numpy`/`librosa`), hỗ trợ kiểm tra thống kê 5 dòng bảng mục 5, kiểm tra trùng ca sĩ, quét file thiếu và xuất manifest tập mẫu nhỏ:

```bash
python -m src.data.check_data \
  --train_labels /path/to/SVDD2024/train.txt \
  --dev_labels /path/to/SVDD2024/dev.txt \
  --test_labels /path/to/SVDD2024/test.txt \
  --audio_root /path/to/SVDD2024 \
  --output_json out/ctrsvdd_summary.json \
  --subset_manifest out/test_mini.txt
```

### 4.4. Chuẩn bị tập mẫu nhỏ dùng chung trên Kaggle Dataset riêng tư (`notebooks/03_data.ipynb`)

Chạy `notebooks/03_data.ipynb` trên máy cá nhân hoặc Kaggle để:
1. Tải & xác minh MD5 3 file nhãn gốc từ Zenodo (hỗ trợ tái sử dụng file offline trong `/kaggle/input`).
2. Đối chiếu bảng thống kê mục 5 và khẳng định 3 tập không trùng ca sĩ.
3. Sinh **tập mẫu nhỏ dùng chung** (`seed = 42`, chỉ lấy từ các nguồn có sẵn trên Zenodo) tại `ctrsvdd_mini_shared/`:
   - `train.txt`: **68 mẫu** (34 bona fide + 34 spoof = 2 batch `batch_size = 34`) cho HM2 chạy thử `02_train.ipynb`.
   - `dev.txt`: **40 mẫu** (20 bona fide + 20 spoof) cho validation nhanh.
   - `test.txt`: **100 mẫu** (50 bona fide + 50 spoof, giao thức chính `wo_acesinger`) cho HM4/HM5 chạy thử `05_demo.ipynb`.
4. Nếu đặt biến môi trường `CTRSVDD_AUDIO_ROOT` (hoặc gắn dataset chứa `train_set/`/`dev_set/`/`test_set/` trong `/kaggle/input`), notebook tự động copy các file âm thanh tương ứng và tạo sẵn `dataset-metadata.json`.

Upload thư mục `ctrsvdd_mini_shared/` thành **Kaggle Dataset ở chế độ Private** và chia sẻ quyền xem cho cả 5 thành viên nhóm. **Lưu ý:** luôn xóa sạch output notebook trước khi commit và không đưa file âm thanh, trọng số mô hình hay `kaggle.json` lên GitHub.

### 4.5. Nguồn mã kế thừa (Hạng mục Dữ liệu – HM3)

- **Kế thừa từ mã gốc (ghi rõ nguồn & giấy phép ở đầu từng file):**
  - [`Liu-Tianchi/Nes2Net`](https://github.com/Liu-Tianchi/Nes2Net) (Apache-2.0 License): `datasetsrawboost_TC.py` và `RawBoost.py` được tham chiếu/kế thừa trong `src/stage1_input/audio_reader.py` (`LibrosaAudioReader`), `src/stage2_preprocess/rawboost.py` (`RawBoostConfig`, các hàm nhiễu RawBoost, `algo = 8` song song `1||2`), `src/stage2_preprocess/preprocessor.py` (`RawBoostPreprocessor`), và `src/data/dataset.py` (`CtrSVDDDataset`).
  - [`TakHemlata/RawBoost-antispoofing`](https://github.com/TakHemlata/RawBoost-antispoofing) (Hemlata Tak et al., ICASSP 2022): thuật toán tăng cường dữ liệu RawBoost gốc.
- **Nhóm tự cài đặt:** kiến trúc `ABC`/Factory theo `SKILL.md` cho Stage 1–2 (bao gồm lazy import `librosa`/`scipy` phục vụ CI nhẹ), sửa tương thích NumPy 2.x và bảo vệ biên zero-signal/file rỗng, `src/data/protocol.py`, `src/data/check_data.py`, `tests/test_data.py` và `notebooks/03_data.ipynb`.

---

## 5. Lệnh chạy dự kiến và Random Seed

### 5.1. Huấn luyện và Random Seed *(HM2)*

* **Random Seed và tái lập:**
  * Seminar 2 cố định `seed = 42` (`train.seed` trong `config/*.json`); dự kiến đồ án cuối kỳ chạy lặp với 3 seed `{4, 42, 420}` và báo cáo theo định dạng *tốt nhất (trung bình)*.
  * Hàm `set_seed` và `seed_worker` trong `src/train.py` cố định đồng thời `random`, `numpy`, `torch`, CUDA và từng worker của `DataLoader`.
* **Siêu tham số mặc định** (trong `config/nes2net.json`, `config/nes2net_x.json`, `config/nes2net_x_selu.json`): `BinaryFocalLoss` (`gamma = 2.0`, `alpha = 0.25`, `use_logits = true`), làm mượt nhãn `0.05 / 0.95`, `AdamW` (`lr = 1e-6`, `weight_decay = 1e-4`, `betas = (0.9, 0.999)`), `CosineAnnealingLR` (`T_max = 5`, `eta_min = 1e-9`), `ssl_freeze_epoch = -1` (fine-tune toàn bộ WavLM từ epoch 1).

#### a) Huấn luyện đầy đủ trên CtrSVDD (tùy chọn ghi log Weights & Biases)

```bash
# Chạy qua entrypoint chung main.py (hoặc tương đương: python -m src.train)
python main.py \
  --config config/nes2net_x.json \
  --mode train \
  --full_train \
  --base_dir /path/to/SVDD2024 \
  --epochs 75 \
  --device cuda \
  --wandb \
  --wandb_mode online \
  --wandb_project Nes2Net-CtrSVDD \
  --wandb_name nes2net_x_seed42
```

*(Nếu không dùng W&B, bỏ 4 cờ `--wandb*`; có thể đổi `--wandb_mode` sang `offline` hoặc `disabled`. Lưu ý trên Kaggle GPU T4 15 GB nên chỉnh giảm `batching.train_batch_size` trong file cấu hình JSON khi tự huấn luyện để tránh tràn VRAM.)*

#### b) Tiếp tục huấn luyện từ checkpoint (Resume)

```bash
python main.py \
  --config config/nes2net_x.json \
  --mode train \
  --full_train \
  --base_dir /path/to/SVDD2024 \
  --epochs 75 \
  --device cuda \
  --resume logs/<run_name>/checkpoints/newest_checkpoint_for_resume.pth
```

`newest_checkpoint_for_resume.pth` lưu cuối mỗi epoch (gồm `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `epoch`, `global_step`, `best_val_eer`). Mỗi khi `val_eer` cải thiện, mô hình tốt nhất được lưu tại `logs/<run_name>/checkpoints/best_model.pt`.

#### c) Chạy thử nhanh (Debug / Smoke test trên CPU) & kiểm thử đơn vị HM2

```bash
# Chế độ debug: tối đa 2 step/epoch, validate mỗi epoch, backbone SSL giả lập nhẹ
python -m src.train \
  --config config/nes2net_x.json \
  --base_dir /path/to/ctrsvdd_mini_shared \
  --epochs 2 \
  --device cpu \
  --dummy_ssl_backbone \
  --debug

# Smoke test nhanh với cấu hình mock (không cần dữ liệu thật)
python main.py --config config/default.json --mode train

# Unit test HM2 (offline, không yêu cầu token W&B)
pytest -v tests/test_stage5_loss.py tests/test_train_and_wandb.py
```

* **Notebook chạy thử trên Kaggle / Colab:** mở [notebooks/02_train.ipynb](notebooks/02_train.ipynb) để kiểm tra đơn vị (`set_seed`, label smoothing `0.05/0.95`, `BinaryFocalLoss`, `CosineAnnealingLR`), chạy huấn luyện mẫu nhỏ qua `!python main.py --mode train --full_train`, xác minh nạp lại `best_model.pt` (`strict=True`) và kiểm chứng resume checkpoint.
### 5.2. Đánh giá *(HM4)*

#### a) Đánh giá đầy đủ trên CtrSVDD có hiệu chuẩn ngưỡng trên phần `dev` sẵn có từ Zenodo *(khuyên dùng cho đồ án)*

Do Zenodo `10467648` chỉ có sẵn **32.048 / 43.625** mẫu `dev` (toàn bộ thuộc `m4singer`, xem mục 4.2), **không dùng `--allow_partial`** vì cờ này sẽ tắt luôn kiểm tra thiếu mẫu của tập `test`. Thay vào đó, lọc riêng các dòng `m4singer` từ `dev.txt` trước rồi chấm điểm và hiệu chuẩn ngưỡng qua 3 bước:

```bash
# Bước 1: Lọc các dòng m4singer trong dev.txt -> out/dev_m4singer.txt (UTF-8 không BOM, chạy được trên Windows & Linux)
python -c "from pathlib import Path; src = Path('/path/to/CtrSVDD/dev.txt'); dst = Path('out/dev_m4singer.txt'); dst.parent.mkdir(parents=True, exist_ok=True); dst.write_text(''.join(l for l in src.read_text(encoding='utf-8').splitlines(True) if l.startswith('m4singer ')), encoding='utf-8')"

# Bước 2: Chấm điểm phần dev có sẵn bằng module suy luận HM5
python -m src.stage4_model.infer \
  --config config/nes2net_x.json \
  --checkpoint /path/to/WavLM_Nes2Net_X_seed42.pt \
  --audio_dir /path/to/CtrSVDD/dev_set \
  --protocol_file out/dev_m4singer.txt \
  --output_scores scores/nes2net_x_seed42_dev_m4singer.txt \
  --test_mode full

# Bước 3: Đánh giá đủ 100% tập test với ngưỡng hiệu chuẩn trên out/dev_m4singer.txt
python -m src.stage6_evaluation.evaluate \
  --scores scores/nes2net_x_seed42_test.txt \
  --labels /path/to/CtrSVDD/test.txt \
  --dev_scores scores/nes2net_x_seed42_dev_m4singer.txt \
  --dev_labels out/dev_m4singer.txt \
  --model_label "WavLM_Nes2Net_X (seed 42)" \
  --det_out out/det_nes2net_x_seed42.png \
  --json_out out/eval_nes2net_x_seed42.json
```

*(Nếu đã tải bổ sung đủ 4 bộ dữ liệu tiếng Nhật bằng `SVDD_Utils`, thay `out/dev_m4singer.txt` bằng `dev.txt` gốc.)*

#### b) Đối chiếu nhanh trên file điểm tác giả hoặc tập con từ HM3/HM5

```bash
# Đối chiếu 100% file test.txt (mặc định báo lỗi nếu thiếu mẫu; không truyền dev -> chế độ oracle)
python -m src.stage6_evaluation.evaluate \
  --scores out/ctrsvdd_eval/nes2net_x_seed42.txt \
  --labels out/ctrsvdd_eval/test.txt \
  --model_label "WavLM_Nes2Net_X (seed 42)" \
  --det_out out/ctrsvdd_eval/det_nes2net_x_seed42.png

# Đánh giá trên tập con (ví dụ 10 mẫu xuất từ notebooks/05_demo.ipynb của HM5): bật --allow_partial (không so sánh với baseline AASIST)
python -m src.stage6_evaluation.evaluate \
  --scores out/hm5_demo_run/scores/hm5_demo_scores.txt \
  --labels /path/to/CtrSVDD/test.txt \
  --allow_partial
```

#### c) Chạy bộ kiểm thử đơn vị Stage 6

```bash
pytest -v tests/test_stage6_evaluation.py
```

* **Chức năng và kiểm soát dữ liệu:** `src/stage6_evaluation/evaluate.py` tái sử dụng trực tiếp bộ đọc nhãn 6 cột `src/data/protocol.py` của HM3; tính đồng thời EER, minDCF, FAR/FRR tại ngưỡng `dev`, TAR@FAR (`5%`, `1%`, `0.1%`), EER theo từng loại tấn công (`A09`–`A13` trên `test.txt` hoặc tự dò `A01`–`A08` trên `dev.txt`), tách rõ hai giao thức (`wo_acesinger` bỏ `A14` và `w_acesinger` bỏ `A14`), đối chiếu baseline **AASIST (`C = 32`)** (chỉ khi đủ 100% mẫu test) và vẽ đường cong DET trên trục probit (`--det_out`). Script từ chối `NaN`/`Inf`, báo lỗi khi có dòng trùng xung đột điểm và yêu cầu truyền đủ cả hai tham số `--dev_scores` và `--dev_labels`.
* **Notebook đối chiếu 4 chữ số thập phân:** mở [notebooks/04_eval.ipynb](notebooks/04_eval.ipynb) (Local hoặc Kaggle) để tải & xác minh MD5 cho `test.txt` và 3 file điểm tác giả, kiểm chứng khớp **6/6 mốc EER đến 4 chữ số thập phân** với `EER_minDCF.py`, vẽ đường DET so sánh 3 mô hình và (tùy chọn) chấm trực tiếp file điểm `hm5_demo_scores.txt` của HM5 trên tập mẫu nhỏ HM3.
* **Nguồn mã kế thừa (HM4):** công thức EER (`drop_intermediate=True`) và `minDCF` đối chiếu theo `EER_minDCF.py` của [`Liu-Tianchi/Nes2Net`](https://github.com/Liu-Tianchi/Nes2Net) (Apache-2.0 License). Phần cài đặt ROC/EER/minDCF bằng NumPy thuần (tương thích CI nhẹ không cần `scikit-learn`/`matplotlib`), chọn ngưỡng trên `dev` áp cố định sang `test`, `TAR@FAR`, vẽ DET trục probit, bộ kiểm soát file điểm và `notebooks/04_eval.ipynb` do HM4 phụ trách, có sử dụng công cụ AI hỗ trợ, khai báo trong phụ lục báo cáo.

### 5.3. Kiểm thử đơn vị và Suy luận / Demo *(HM5)*

#### a) Kiểm tra cú pháp và chạy toàn bộ unit test (CPU)

```bash
python -m compileall -q src tests main.py
pytest -v tests/
# Hoặc chạy riêng bộ kiểm thử HM5 (WavLMSSLFrontend + infer.py + tích hợp Stage 4b & HM4):
pytest -v tests/test_stage4_infer_hm5.py
```

#### b) Suy luận 1 file âm thanh (tương tự `easy_inference_demo.py`)

```bash
python -m src.stage4_model.infer \
  --config config/nes2net_x.json \
  --checkpoint /path/to/WavLM_Nes2Net_X_seed42.pt \
  --file_to_test /path/to/sample.flac \
  --test_mode full \
  --threshold 0.40
```

#### c) Chấm điểm hàng loạt và xuất file điểm cho HM4 (`batch_size = 1`, giữ toàn bộ độ dài)

```bash
python -m src.stage4_model.infer \
  --config config/nes2net_x.json \
  --checkpoint /path/to/WavLM_Nes2Net_X_seed42.pt \
  --audio_dir /path/to/CtrSVDD/test_set \
  --protocol_file /path/to/CtrSVDD/test.txt \
  --output_scores scores/nes2net_x_seed42_test.txt \
  --test_mode full
```

* **Định dạng file điểm xuất ra (khớp trực tiếp `src/stage6_evaluation/evaluate.py` của HM4):** mỗi dòng gồm `<tên_file_không_đuôi> <điểm>` cách nhau 1 dấu cách; điểm càng cao càng giống giọng thật (*bona fide*). Theo hướng dẫn của tác giả trên CtrSVDD: `score > 0.8` thường là giọng thật, `score < 0` thường là giọng giả; vùng trung gian áp ngưỡng EER chọn trên tập `dev`.
* **Chạy thử nhanh với cấu hình mock (không cần checkpoint):**
  ```bash
  python main.py --config config/default.json --mode infer --file_to_test sample.flac
  ```
* **Chạy demo trên Kaggle GPU:** mở [notebooks/05_demo.ipynb](notebooks/05_demo.ipynb) trên Kaggle (GPU T4/P100, Internet ON) để nạp checkpoint thật vào `WavLMSSLFrontend` + `Nes2NetXBackend` (511.014 tham số), chấm điểm mẫu `bona fide` / `spoof` và xác minh file điểm trực tiếp qua `load_score_file()` của HM4.

---

## 6. Trạng thái hiện tại và các việc còn lại

*(HM4 tổng hợp trạng thái thực tế của toàn nhóm tính đến ngày 30/12/2026.)*

* **[HM1 – Mô hình (`Đoàn Quang Thắng – 23122051`)]:** Đã hoàn thành và gộp vào `main`: khung modular 6 stage, GitHub Actions CI, các back-end tự cài đặt (`Nes2NetBackend`, `Nes2NetXBackend` đúng 511.014 tham số, `Nes2NetXSeLUBackend`), `WavLMNes2NetModel`, 3 file cấu hình (`config/nes2net.json`, `config/nes2net_x.json`, `config/nes2net_x_selu.json`), `notebooks/01_model.ipynb`, bảng Khai báo AI trong `appendix.tex`, unit/smoke test, 3 mục LaTeX (`setup_hm1.tex`, `code_hm1.tex`, `plan_hm1.tex`) và hoàn thiện Mục 1 & Mục 7 trong `README.md`. *Việc còn lại:* xóa hai file workflow rỗng `.github/workflows/latex-ci.yml` và `latex-tinytex.yml`.
* **[HM2 – Huấn luyện (`Đoàn Hải Nam – 23122011`)]:** Đã hoàn thành và gộp vào `main`: `BinaryFocalLoss` thật (`src/stage5_loss/focal_loss.py`), vòng huấn luyện `src/train.py`, `src/wandb_logger.py`, cấu hình JSON, `notebooks/02_train.ipynb`, bộ kiểm thử (`tests/test_stage5_loss.py`, `tests/test_train_and_wandb.py`), xóa file nháp `test.txt` ở thư mục gốc và hoàn thiện 3 mục LaTeX (`setup_hm2.tex`, `code_hm2.tex`, `plan_hm2.tex`). *Việc còn lại:* hoàn thiện Mục 2 & 5.1 trong `README.md`.
* **[HM3 – Dữ liệu (`Lê Thái Ngọc – 23122012`)]:** Đã hoàn thành toàn bộ hạng mục Seminar 2 và gộp vào `main`: `LibrosaAudioReader`, `RawBoostPreprocessor` (`rawboost.py` tương thích NumPy 2.x), `src/data/` (`protocol.py`, `dataset.py`, `check_data.py`), `tests/test_data.py`, `notebooks/03_data.ipynb` (sinh tập mẫu nhỏ `ctrsvdd_mini_shared/` cho Kaggle Private Dataset), Mục 4 trong `README.md` và 3 mục LaTeX (`setup_hm3.tex`, `code_hm3.tex`, `plan_hm3.tex`).
* **[HM4 – Đánh giá (`Kpuih Thuing – 23122054`)]:** Đã hoàn thành toàn bộ hạng mục Seminar 2: `EERMinDCFMetrics` (NumPy thuần cho CI nhẹ), `src/stage6_evaluation/evaluate.py` (tái sử dụng `src/data/protocol.py` của HM3, chọn ngưỡng trên `dev` áp sang `test`, kiểm soát file điểm, vẽ DET trục probit), 19 unit test trong `tests/test_stage6_evaluation.py`, `notebooks/04_eval.ipynb` (đối chiếu khớp 6/6 mốc EER 4 chữ số thập phân với tác giả + tùy chọn chấm file điểm HM5), Mục 5.2 & Mục 6 `README.md`, 3 mục LaTeX (`setup_hm4.tex`, `code_hm4.tex`, `plan_hm4.tex`), đồng thời rà soát, tổng hợp và chuẩn hóa báo cáo `Report/Seminar2/` (gộp bảng đối chiếu `code_mapping.tex`, thêm Mục lục, sửa trích dẫn `tak2022rawboost` và rút gọn nội dung chính về đúng giới hạn 4–6 trang).
* **[HM5 – Suy luận (`Nguyễn Tấn Tài – 23122050`)]:** Đã hoàn thành toàn bộ hạng mục Seminar 2 và gộp vào `main`: khung LaTeX Seminar 2 (`Report/Seminar2/`), cập nhật `requirements.txt`, cài đặt `WavLMSSLFrontend` (`SEA`/`WeightedSum`/`AttM` + shim tương thích `s3prl` trên PyTorch/torchaudio 2.11 + fallback `torchaudio`), mô-đun suy luận `src/stage4_model/infer.py`, bộ test đơn vị & tích hợp End-to-End HM5 ↔ `Nes2NetXBackend` (511.014 tham số) ↔ HM4 `evaluate.py` trong `tests/test_stage4_infer_hm5.py`, Mục 3 & 5.3 trong `README.md`, báo cáo `titlepage.tex`, `code_hm5.tex`, `plan_hm5.tex` (đã sửa tràn trang bìa, tiêu đề Tài liệu tham khảo và loại bỏ nhãn nội bộ), và kiểm chứng thành công `notebooks/05_demo.ipynb` trên Kaggle GPU Tesla T4.
* **Việc chung còn lại của cả nhóm:**
  * *Trước hạn nộp Seminar 2:* Dọn hai file workflow rỗng `.github/workflows/latex-ci.yml`, `.github/workflows/latex-tinytex.yml` (hiện 0 byte nên GitHub Actions báo đỏ mỗi lần push); điền nốt Mục 2 & 5.1 của `README.md`; trưởng nhóm nộp file `Nhom02_23122011_23122012_23122050_23122051_23122054_Seminar2.pdf` kèm đường dẫn GitHub trên Moodle.
  * *Giai đoạn Đồ án cuối kỳ:* Chạy huấn luyện tái lập (đa seed `4`, `42`, `420`), đánh giá chuẩn chọn ngưỡng trên `dev` áp cố định sang `test`, triển khai các thí nghiệm kiểm chứng hạn chế (cắt tầng Transformer của WavLM, phân tích lỗi tấn công `A12`, ablation và *cross-dataset* trên In-the-Wild), hoàn thiện báo cáo cuối kỳ và quay video demo 1080p (5–10 phút).

---

## 7. Phân công thành viên

| Thành viên | MSSV | Hạng mục | Nhánh Git | Review chéo | Tỷ lệ dự kiến |
|---|---|---|---|---|---|
| Đoàn Quang Thắng | 23122051 | HM1 – Mô hình (`Nes2Net`, `Nes2Net-X`) | `23122051-Dev` | HM5 | 20% |
| Đoàn Hải Nam | 23122011 | HM2 – Huấn luyện (`train`, `focal_loss`) | `23122011-Dev` | HM1 | 20% |
| Lê Thái Ngọc | 23122012 | HM3 – Dữ liệu (`CtrSVDD`, `RawBoost`) | `23122012-data` | HM2 | 20% |
| Kpuih Thuing | 23122054 | HM4 – Đánh giá (`EER`, `TAR@FAR`, `DET`) | `23122054-hm4-eval` | HM3 | 20% |
| Nguyễn Tấn Tài | 23122050 | HM5 – Suy luận (`WavLM + SEA`, `infer`) | `23122050-hm5-infer` | HM4 | 20% |
