# Đồ án môn Sinh trắc học – Nhóm 2 (HCMUS, 2026)

> Kho mã nguồn phục vụ **Seminar 2** và **Đồ án cuối kỳ** môn Sinh trắc học – Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM.

---

## 1. Mô tả ngắn và trích dẫn bài báo gốc

*(HM1 phụ trách hoàn thiện phần mô tả chi tiết phương pháp và trích dẫn đầy đủ.)*

* **Bài báo gốc:** T. Liu, D.-T. Truong, R. K. Das, K. A. Lee, and H. Li, *"Nes2Net: A lightweight nested architecture for foundation model driven speech anti-spoofing,"* IEEE Transactions on Information Forensics and Security, vol. 20, pp. 12005–12018, 2025, doi: [10.1109/TIFS.2025.3626963](https://doi.org/10.1109/TIFS.2025.3626963) (arXiv: [2504.05657](https://arxiv.org/abs/2504.05657)).
* **Kho mã nguồn gốc tham chiếu (Apache-2.0 License):**
  * CtrSVDD & WavLM front-end: https://github.com/Liu-Tianchi/Nes2Net
  * ASVspoof 2019/2021, ASVspoof 5, In-the-Wild: https://github.com/Liu-Tianchi/Nes2Net_ASVspoof_ITW
* **Phân định mã tự viết và mã kế thừa:**
  * Phần khung pipeline 6 stage, unit test, `WavLMSSLFrontend` (đảo trục đầu ra `(B, 1024, T)`, sửa lỗi bật `.train()` lúc eval, thêm fallback `torchaudio`), và mô-đun suy luận `src/stage4_model/infer.py` (ánh xạ khóa checkpoint minh bạch, ghi file điểm sạch chống trùng lặp) do nhóm tự xây dựng theo thiết kế của bài báo và đối chiếu mã gốc `Liu-Tianchi/Nes2Net` (`models/WavLM_Nes2Net_X.py`, `easy_inference_demo.py`, `eval.py`, Apache-2.0).

---

## 2. Cấu trúc thư mục

*(HM2 phụ trách rà soát và cập nhật chi tiết cấu trúc tổng thể; xem thêm tài liệu kiến trúc tại [source_structure.md](source_structure.md).)*

```text
Biometrics_Project/
├── config/                    # Cấu hình JSON (default.json cho mock/CI, nes2net_x.json cho mô hình thật)
├── docs/                      # Bài báo gốc và đề Seminar 1, Seminar 2, Đồ án cuối kỳ
├── notebooks/                 # Notebook chạy thử trên Kaggle GPU (đã xóa output trước khi commit)
│   └── 05_demo.ipynb          # [HM5] Demo nạp checkpoint WavLM + Nes2Net-X và xuất file điểm cho HM4
├── Report/Seminar2/           # Mã nguồn LaTeX báo cáo Seminar 2 (khớp template Seminar 1)
├── src/
│   ├── pipeline.py            # Kết nối tổng thể Stage 1 -> Stage 6
│   ├── stage1_input/          # [HM3] Đọc & chuẩn hóa âm thanh 16 kHz mono
│   ├── stage2_preprocess/     # [HM3] RawBoost & cắt/lặp 4s (train) / giữ nguyên độ dài (dev, test)
│   ├── stage3_batching/       # [HM2/HM3] Gom batch & làm mượt nhãn (0.05 / 0.95)
│   ├── stage4_model/          # [HM1 + HM5] WavLM + SEA (ssl_frontend.py), Nes2Net-X, suy luận (infer.py)
│   ├── stage5_loss/           # [HM2] Binary Focal Loss (gamma=2, alpha=0.25)
│   └── stage6_evaluation/     # [HM4] EER, minDCF, FAR/FRR, TAR@FAR, đường DET
├── tests/                     # Unit test & smoke test chạy trên CPU (GitHub Actions CI)
├── main.py                    # Entrypoint CLI (train / eval / infer)
├── requirements.txt           # Phụ thuộc đầy đủ (Train / Eval / Infer)
└── requirements-ci.txt        # Phụ thuộc nhẹ bản CPU cho CI/CD và unit test cục bộ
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

*(HM3 phụ trách hoàn thiện hướng dẫn tải CtrSVDD từ Zenodo `10467648` và `12703261`, xử lý 4 bộ thiếu Oniku/Ofuton/Kiritan/JVS-MuSiC và cách gắn Kaggle Dataset dùng chung.)*

---

## 5. Lệnh chạy dự kiến và Random Seed

### 5.1. Huấn luyện và Random Seed *(HM2)*

*(HM2 phụ trách hoàn thiện lệnh huấn luyện chi tiết. Random seed cố định ở Seminar 2 là `42`; dự kiến đồ án cuối kỳ chạy 3 seed `4`, `42`, `420`.)*

### 5.2. Đánh giá *(HM4)*

*(HM4 phụ trách hoàn thiện lệnh chạy `evaluate.py` tính EER, minDCF, FAR/FRR, TAR@FAR và vẽ đường DET từ file điểm.)*

### 5.3. Kiểm thử đơn vị và Suy luận / Demo *(HM5)*

#### a) Kiểm tra cú pháp và chạy toàn bộ unit test (CPU)

```bash
python -m compileall -q src tests main.py
pytest -v tests/
# Hoặc chạy riêng bộ kiểm thử HM5 (WavLMSSLFrontend + infer.py):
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

* **Định dạng file điểm xuất ra (khớp `evaluate.py` của HM4):** mỗi dòng gồm `<tên_file_không_đuôi> <điểm>` cách nhau 1 dấu cách; điểm càng cao càng giống giọng thật (*bona fide*). Theo hướng dẫn của tác giả trên CtrSVDD: `score > 0.8` thường là giọng thật, `score < 0` thường là giọng giả; vùng trung gian áp ngưỡng EER chọn trên tập `dev`.
* **Chạy thử nhanh với cấu hình mock (không cần checkpoint):**
  ```bash
  python main.py --config config/default.json --mode infer --file_to_test sample.flac
  ```
* **Chạy demo trên Kaggle GPU:** mở [notebooks/05_demo.ipynb](notebooks/05_demo.ipynb) trên Kaggle (GPU T4/P100, Internet ON) và chạy từ trên xuống dưới để kiểm chứng nạp checkpoint thật và xuất file điểm.

---

## 6. Trạng thái hiện tại và các việc còn lại

*(HM4 phụ trách tổng hợp trạng thái toàn nhóm trước khi nộp.)*

* **[HM5 – Suy luận]:** Đã hoàn thành toàn bộ hạng mục Seminar 2: khung LaTeX Seminar 2 (`Report/Seminar2/`), cập nhật `requirements.txt`, cài đặt `WavLMSSLFrontend` (`SEA`/`WeightedSum`/`AttM` + shim tương thích `s3prl` trên PyTorch/torchaudio 2.11 + fallback `torchaudio`), mô-đun suy luận `src/stage4_model/infer.py`, 12 unit test trong `tests/test_stage4_infer_hm5.py`, phần hướng dẫn cài đặt + lệnh demo trong `README.md`, báo cáo `code_hm5.tex` & `plan_hm5.tex`, và đã kiểm chứng thành công `notebooks/05_demo.ipynb` trên Kaggle GPU Tesla T4 (nạp khớp `1.050/1.050` khóa checkpoint `WavLM_Nes2Net_X_seed42.pt`, chấm điểm 5 mẫu `bona fide` + 5 mẫu `spoof` `A09`–`A13`, xuất file điểm đạt `[PASS]` chuẩn cho HM4). Việc còn lại (Ngày 9–10): review chéo PR của HM4, ghép back-end tự viết của HM1 và ghép báo cáo PDF hoàn chỉnh khi đủ 5 thành viên.

---

## 7. Phân công thành viên

*(HM1 phụ trách rà soát và cập nhật tỷ lệ thực tế trước khi nộp.)*

| Thành viên | MSSV | Hạng mục | Nhánh Git | Review chéo | Tỷ lệ dự kiến |
|---|---|---|---|---|---|
| Đoàn Hải Nam | 23122011 | HM1 – Mô hình (`Nes2Net`, `Nes2Net-X`) | `hm1-model` | HM5 | 20% |
| Đoàn Quang Thắng | 23122051 | HM2 – Huấn luyện (`train`, `focal_loss`) | `hm2-train` | HM1 | 20% |
| Lê Thái Ngọc | 23122012 | HM3 – Dữ liệu (`CtrSVDD`, `RawBoost`) | `hm3-data` | HM2 | 20% |
| Kpuih Thuing | 23122054 | HM4 – Đánh giá (`EER`, `TAR@FAR`, `DET`) | `23122054-hm4-eval` | HM3 | 20% |
| Nguyễn Tấn Tài | 23122050 | HM5 – Suy luận (`WavLM + SEA`, `infer`) | `23122050-hm5-infer` | HM4 | 20% |
