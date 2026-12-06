# PJME — Dự báo phụ tải điện day-ahead

Đồ án môn **CS114 – Machine Learning**. Bài toán: dự báo 24 giờ tải điện của ngày hôm sau cho vùng PJM East (PJME). Đồ án so sánh hai cách tiếp cận trên cùng nguồn thông tin đầu vào (168 giờ quá khứ + lịch):
- **XGBoost** với feature tự thiết kế.
- **LSTM** tự học đặc trưng từ chuỗi.

## Thành viên

| Thành viên | Phụ trách |
|---|---|
| Thanh Tùng | Kiểm tra dữ liệu, EDA, code chung, baseline, XGBoost (A) và XGBoost-raw (B) |
| Hồng Bảo | LSTM (C) |

## Tài liệu

| File | Nội dung | Dành cho |
|---|---|---|
| [`CLAUDE.md`](CLAUDE.md) | Context, quy tắc làm việc và quy ước repo | Coding agent (đọc đầu mỗi phiên) và cả nhóm |
| [`docs/ke-hoach-thuc-nghiem.md`](docs/ke-hoach-thuc-nghiem.md) | Đặc tả đầy đủ: dữ liệu, tiền xử lý, split, feature, mô hình, đánh giá, việc cần làm. Đây là **nguồn sự thật** | Cả nhóm; agent đọc khi cần chi tiết |
| [`docs/huong-dan-lam-viec.md`](docs/huong-dan-lam-viec.md) | Hướng dẫn ngắn: cài đặt, chạy trên Kaggle, dùng code chung, quy tắc cho LSTM, làm việc với git | Thành viên mới vào repo |

## Bài toán tóm tắt

| | |
|---|---|
| Dữ liệu | Kaggle "Hourly Energy Consumption" (robikscube), file `PJME_hourly.csv`, 2002 – 08/2018, đơn vị MW |
| Dự báo | Tại cuối ngày D−1, dự báo 24 giờ của ngày D |
| Input | 168 giờ quá khứ + thông tin lịch |
| Split | Train 2002–2015 · Val 2016 · Test 01/2017 – 08/2018 |
| Metric | MAPE (chính), MAE, RMSE |
| Mô hình | Seasonal naive (baseline) · A: XGBoost + feature (chốt feature bằng ablation trên val) · C: LSTM · B: XGBoost-raw (không đưa vào so sánh cuối) |
| Số cấu hình | Từ 05/12/2026: khai báo trước không gian tìm kiếm và số cấu hình cho từng model, ghi lại mọi lần chạy trên val. A đã dùng 20 (luật cũ), B khai báo 16 |

## Cấu trúc thư mục

```
PJME/
├── CLAUDE.md
├── README.md
├── requirements.txt         # Code chung, biểu đồ, test (phiên bản tạm thời)
├── requirements-dev.txt     # Thêm thư viện chạy notebook trên máy local
├── requirements-xgb.txt     # Thêm xgboost, chỉ cần khi làm A hoặc B
├── requirements-lstm.txt    # Thêm tensorflow, keras, scikit-learn, chỉ cần khi làm C
├── pytest.ini
├── config/                  # settings.py: cấu hình chung · xgb_settings.py: model A · xgb_raw_settings.py: model B
├── data/
│   ├── 01-raw/              # PJME_hourly.csv gốc (không sửa)
│   └── 02-preprocessed/     # Chuỗi sạch do preprocess tạo
├── docs/
│   ├── ke-hoach-thuc-nghiem.md
│   └── huong-dan-lam-viec.md
├── entrypoint/              # Script chạy từ dòng lệnh
├── notebooks/
│   ├── 00_data_audit.ipynb  # Kiểm tra dữ liệu gốc → bằng chứng cho tiền xử lý
│   ├── 01_eda.ipynb         # Khám phá chuỗi sạch → feature ứng viên, hình cho báo cáo
│   └── xgboost_results.ipynb   # Kết quả của A trên val: chỉ đọc file và vẽ hình
├── src/                     # Code chung: preprocess, calendar_features, make_samples, evaluate
│   └── pipelines/           # Pipeline train/predict của từng model
├── tests/
├── predictions/             # <model>_<split>[_seed<k>].csv
└── results/
    ├── <model>.csv          # Kết quả của từng model (cùng bộ cột)
    ├── xgb_*.csv            # File phụ của A (mục 5A của docs)
    ├── xgb-raw_*.csv        # File phụ của B (mục 5B của docs)
    └── figures/             # Biểu đồ cho báo cáo
```

## Bắt đầu

1. Dữ liệu gốc `PJME_hourly.csv` đã có trong `data/01-raw/`. Nếu máy bạn thiếu file này, tải từ Kaggle dataset `robikscube/hourly-energy-consumption` rồi đặt vào đúng thư mục đó. Khi chạy trên Kaggle thì không cần tải: nếu repo không có sẵn file này, `config/` sẽ tự tìm trong `/kaggle/input`.
2. Cài thư viện (phiên bản hiện tại là tạm thời, sẽ chốt theo Kaggle):
   - Máy local: `pip install -r requirements-dev.txt`.
   - **Chỉ ai làm A hoặc B** mới cần cài thêm: `pip install -r requirements-xgb.txt`.
   - **Chỉ ai làm C** (hoặc chạy `entrypoint/run_lstm_final.py`) mới cần cài thêm: `pip install -r requirements-lstm.txt` (TensorFlow 2.21.0 và Keras 3.13.2, đúng phiên bản lúc train C).
   - Kaggle: chỉ dùng `requirements.txt`. Phiên bản chưa được kiểm tra trên Kaggle, nên chạy `pip install --dry-run -r requirements.txt` trước.
3. Tạo file sạch: `python entrypoint/run_preprocess.py`. Chạy test: `python -m pytest`.
   - Tạo lại dự báo naive cho val và test: `python entrypoint/run_baseline.py` (chỉ in metric trên val).
4. Đường dẫn được chọn tự động trên cả local và Kaggle (`config/settings.py`). Nếu cần đổi, đặt biến môi trường `PJME_RAW_CSV` (file gốc) hoặc `PJME_OUTPUT_ROOT` (thư mục kết quả) trước khi chạy.

## Quy trình làm việc

1. `notebooks/00_data_audit.ipynb`: kiểm tra dữ liệu gốc để có bằng chứng cho từng bước tiền xử lý, và chốt mốc bão Sandy.
2. Code chung đợt 1: `config`, `preprocess`, `calendar_features`, `requirements.txt`.
3. Code chung đợt 2: `make_samples`, `evaluate` kèm seasonal naive. Xong thì push và bàn giao.
4. `notebooks/01_eda.ipynb`: khám phá dữ liệu train để tìm **feature ứng viên** kèm bằng chứng, và chuẩn bị hình cho báo cáo. Notebook không chốt feature; val chỉ dùng để kiểm tra ngoại suy; không dùng test. Bước này có thể làm song song với model.
5. Code chung đợt 3: thêm 6 cột ngày đặc biệt vào `calendar_features` và nhóm metric ngày đặc biệt vào `evaluate`.
6. Làm model, A và C có thể làm song song. Mỗi model khai báo trước không gian tìm kiếm và số cấu hình (mục 4.5 của docs):
   - **A (XGBoost, Thanh Tùng):** chốt feature bằng ablation cộng dồn và tối đa 2 thay đổi do quan sát trên val, rồi tune theo danh sách đã khai báo (mục 4.5 và 5A của docs). Chạy bằng `python entrypoint/run_xgboost.py <lệnh>`, lần lượt với các lệnh `baseline`, `ablation`, `report`, `observe`, `tune`, `final`. Sau khi chốt model, lệnh `curve` tạo dữ liệu learning curve.
   - **C (LSTM, Hồng Bảo):** được quyền dùng thêm 6 cột ngày đặc biệt.
   - **B (XGBoost-raw, Thanh Tùng):** bắt đầu khi cột lịch của C đã cố định, vì B dùng các cột lịch theo C. Tune 16 cấu hình theo danh sách của A (mục 5B của docs). Chạy bằng `python entrypoint/run_xgboost_raw.py <lệnh>`, lần lượt với các lệnh `baseline`, `tune`, `final`. Đã tune 16 cấu hình trên val và dừng, không chạy `final`, không đưa vào so sánh cuối (05/12/2026).
7. Chốt A và C, rồi mới đánh giá trên test (mục 4.5 của docs). Test chính thức chỉ chạy một lần, qua đúng ba lệnh:
   - A: `python entrypoint/run_xgboost.py test` (môi trường có `requirements-xgb.txt`).
   - C: `python entrypoint/run_lstm_final.py test` (môi trường có `requirements-lstm.txt`; chạy `check` trước để xem trọng số có khớp không).
   - Naive: `python entrypoint/run_baseline.py --log`.
8. Tổng hợp kết quả từ các file `results/<model>.csv` và viết báo cáo.

## Làm việc với coding agent

- **Claude Code** tự đọc `CLAUDE.md` ở thư mục gốc.
- **Agent khác** (Codex, Copilot, Gemini…): mở đầu phiên bằng câu *"Đọc `CLAUDE.md` và `docs/ke-hoach-thuc-nghiem.md` trước khi làm."* Codex đọc file `AGENTS.md`, nên nếu dùng Codex thường xuyên thì có thể tạo `AGENTS.md` với một dòng trỏ về `CLAUDE.md`.
- Một số prompt mẫu:
  - *"Đọc `CLAUDE.md` và mục 4.1 trong docs. Đề xuất cấu trúc module `preprocess`, chưa viết code."*
  - *"Review `notebooks/<tên>.ipynb` theo các quy tắc chống rò rỉ trong `CLAUDE.md`. Chỉ nhận xét, chưa sửa."*
  - *"Kiểm tra `src/evaluate` có tính đủ các nhóm metric ở mục 4.4 chưa."*
- Khi nhóm đổi một quyết định: cập nhật `docs/ke-hoach-thuc-nghiem.md` trước, rồi mới yêu cầu agent sửa code.

## Trạng thái

- Đã xong bước 1: `notebooks/00_data_audit.ipynb` (bằng chứng cho từng bước tiền xử lý, đã chốt mốc Sandy).
- Đã xong bước 2: `config`, `preprocess`, `calendar_features`, test và requirements (phiên bản tạm thời, sẽ chốt theo Kaggle).
- Đã xong code bước 3: `make_samples`, `evaluate`, seasonal naive và test. Chưa tính metric trên test qua cổng test chính thức (ngoại lệ ngày 03/12/2026: xem metric test của A; script trong `.scratch/` cũng tính metric test của seasonal naive; mục 4.5 của docs).
- Đã xong bước 4: `notebooks/01_eda.ipynb` và 13 hình `results/figures/01_*.png`, trong đó 6 hình được chọn cho phần Dataset của báo cáo.
- Đã xong code bước 5: 6 cột ngày đặc biệt trong `calendar_features`, nhóm metric `special_days` trong `evaluate` và test.
- Code của bước 1–5 đã có trên `main`. Đã bàn giao cho Hồng Bảo (01/12/2026).
- Đang làm model A trên nhánh `xgboost` (đặc tả ở mục 5A của docs). Đã chạy #1–20 và đã chốt model A (cấu hình #19). Đã chạy `curve`, notebook kết quả A đã xong (`notebooks/xgboost_results.ipynb`, chỉ dùng val). Test vẫn bị chặn vì chưa chốt C.
- Đã dừng model B trên nhánh `xgboost-raw` (đặc tả ở mục 5B của docs): đã tune 16 cấu hình trên val, không chạy `final`, không đưa vào so sánh cuối (05/12/2026).
- Chi tiết xem mục 9 và 10 của `docs/ke-hoach-thuc-nghiem.md`.
