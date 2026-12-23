# Đồ án môn sinh trắc học HCMUS-2026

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