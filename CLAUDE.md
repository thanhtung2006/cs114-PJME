# CLAUDE.md

Hướng dẫn cho coding agent khi làm việc trong repo này. Đọc file này ở đầu mỗi phiên.

## Dự án

- Đồ án môn CS114 – Machine Learning, nhóm 2 người. Đề tài: **dự báo phụ tải điện day-ahead** cho vùng PJM East (PJME).
- Bài toán: tại cuối ngày D−1, dự báo 24 giá trị tải (MW) của ngày D. Input gồm 168 giờ quá khứ và thông tin lịch.
- Các mô hình:
  - **Baseline:** seasonal naive (cùng giờ tuần trước).
  - **A:** XGBoost + feature engineering (mô hình chính 1).
  - **C:** LSTM (mô hình chính 2).
  - **B:** XGBoost-raw, dùng 168 giá trị tải thô, lịch dạng thô của giờ đích và 7 cờ `is_holiday` của các ngày D−1 đến D−7, không có feature tự thiết kế (ablation, làm sau).

## Phân công

| Thành viên | Phụ trách |
|---|---|
| Thanh Tùng | Notebook 00/01, code chung trong `src/`, baseline, model A (XGBoost) và B (XGBoost-raw) |
| Hồng Bảo | Model C (LSTM) |

- Repo dùng chung cho cả hai người. **Nếu chưa rõ người dùng là ai hoặc đang làm phần nào, hỏi trước.**
- Không tự sửa code thuộc phần của thành viên khác (ví dụ pipeline LSTM khi đang làm XGBoost), trừ khi được yêu cầu rõ ràng.
- Khi đề xuất thay đổi code chung trong `src/`: nêu rõ ảnh hưởng đến cả hai model, và nhắc người dùng báo cho thành viên còn lại.

## Nguồn sự thật

- Mọi thống nhất chi tiết nằm ở **`docs/ke-hoach-thuc-nghiem.md`**. Đọc mục liên quan trong file đó trước khi viết hoặc review bất kỳ code nào về dữ liệu, feature, split, model hay đánh giá.
- [`docs/huong-dan-lam-viec.md`](docs/huong-dan-lam-viec.md) là bản tóm tắt cho thành viên mới: cài đặt, chạy trên Kaggle, cách dùng code chung, quy tắc cho LSTM và git. Nếu lệch với `docs/ke-hoach-thuc-nghiem.md` thì file kế hoạch là chuẩn, và báo cho người dùng biết.
- Các mục ghi **[ĐÃ CHỐT]** trong tài liệu không được tự ý thay đổi.
- Nếu yêu cầu của người dùng mâu thuẫn với tài liệu: chỉ ra chỗ mâu thuẫn và hỏi, không tự chọn.
- Nếu phần tóm tắt dưới đây lệch với tài liệu: tài liệu là chuẩn, và báo cho người dùng biết.

## Tóm tắt các quy tắc quan trọng (chi tiết ở docs)

- **Tiền xử lý (mục 4.1):** sort → trừ 1 giờ cho index (dữ liệu gốc kiểu hour-ending) → gộp mốc trùng bằng trung bình → reindex và nội suy mốc thiếu. **Không sửa giá trị giai đoạn Sandy**, chỉ đánh dấu bằng hai mốc **đã chốt** (nhãn đã trừ 1 giờ), đặt trong `config/settings.py`: `SANDY_START = 2012-10-29 00:00`, `SANDY_END = 2012-11-02 23:00`. Hai gai đơn lẻ năm 2002 (mục 2) cũng giữ nguyên giá trị. File sạch là `PJME_clean.csv`, có cột `imputed` (0 = gốc, 1 = nội suy, 2 = gộp trung bình). Cột này **không dùng làm feature**.
- **Split theo ngày D (mục 4.2):** Train đến 31/12/2015 · Val 2016 · Test 01/01/2017 → 02/08/2018. Loại các mẫu chạm giai đoạn Sandy khỏi tập train: 12 ngày D, từ 29/10 đến 09/11/2012. Loại thêm ngày D bị rò rỉ qua nội suy ở mọi tập, được phát hiện tự động từ cột `imputed`; trong dữ liệu chỉ có D = 10/12/2010. Số ngày còn lại: train 5.093, val 366, test 579. Lấy danh sách ngày từ `get_target_days`, không tự tính.
- **Input chung (mục 4.3):** cửa sổ 168 giờ kết thúc lúc 23:00 ngày D−1, cộng feature lịch từ module `calendar_features`.
- **XGBoost:** không dùng lag < 24 giờ, không dùng `lag_364`, rolling chỉ tính đến hết ngày D−1.
- **Feature lịch:** chỉ chọn cột theo tên trong config, không tự biến đổi. `is_holiday = 1` nếu là ngày lễ thật **hoặc** ngày nghỉ bù, cả hai chỉ lấy từ các quy tắc của `USFederalHolidayCalendar`.
- **Thứ tự thực hiện (mục 6):** (1) 00_data_audit → (2) config/preprocess/calendar_features → (3) make_samples/evaluate/baseline, rồi bàn giao → (4) 01_eda, làm song song với model. Notebook 01 chỉ dùng train để chọn feature và model, kiểm tra ngoại suy bằng val. Phần có test chỉ làm sau khi mở test. Biểu đồ theo giờ, thứ hay ngày lễ chỉ được vẽ trên chuỗi sạch, không vẽ trên dữ liệu gốc.
- **Đánh giá (mục 4.4):** metric tính trên MW (MAPE là chính, kèm MAE, RMSE), qua hàm `evaluate` chung. Không tính các giờ có `imputed` khác 0.
- **Thực nghiệm (mục 4.5):**
  - Chỉ tune trên val. Không chạm vào test trước khi chốt model.
  - **Chặn test:** chỉ tính metric trên test qua `evaluate`, không tự tính. Phải chốt cả `xgb`, `xgb-raw` và `lstm` trong `FINAL_MODELS` trước. Không tự thêm cấu hình vào `FINAL_MODELS` và không truyền `allow_test=True`, trừ khi người dùng yêu cầu rõ ràng.
  - Chọn cấu hình theo `overall` MAPE trên val. Early stopping dùng loss của model trên val. Giờ có `imputed` khác 0 vẫn dùng khi train và early stopping.
  - Ghi kết quả bằng `log_result` vào `results/<model>.csv`, chỉ thêm dòng.
  - Không retrain trên train+val. Early stopping trên val.
  - Seed: khi tune chạy 1 seed (42). Cấu hình cuối của LSTM chạy 3 seed (42, 43, 44).

## Quy ước repo

```
config/                 # Mốc split, mốc Sandy, đường dẫn, seed, danh sách cột feature
data/01-raw/            # PJME_hourly.csv gốc — không sửa
data/02-preprocessed/   # Chuỗi sạch do preprocess tạo
docs/                   # Tài liệu của nhóm (nguồn sự thật)
entrypoint/             # Script chạy từ dòng lệnh
notebooks/              # Gọi lại code trong src/, không viết lại
  00_data_audit.ipynb   # Kiểm tra dữ liệu gốc → bằng chứng cho tiền xử lý
  01_eda.ipynb          # EDA trên chuỗi sạch → bằng chứng cho feature/model
src/                    # Code chung: preprocess, calendar_features, make_samples, evaluate
src/pipelines/          # Pipeline train/predict của từng model
tests/                  # Kiểm tra cho code chung
predictions/            # <model>_<split>[_seed<k>].csv, cột: datetime, y_true, y_pred
results/<model>.csv     # Mỗi lần chạy thêm 1 dòng (các cột xem mục 4.5)
results/figures/        # Biểu đồ cho báo cáo
```

- Đường dẫn, mốc ngày, seed và danh sách cột đặt trong `config/`, không hard-code trong notebook.
- Notebook chỉ gọi lại code chung trong `src/`, không viết lại tiền xử lý, feature lịch hay evaluate.
- Code phải chạy được trên cả máy local (Windows, chỉ có CPU) và Kaggle Notebook. Không giả định có GPU khi chạy local.

## Quy tắc làm việc

- Trả lời bằng tiếng Việt, ngắn gọn, có cấu trúc.
- **Hỏi trước khi viết hoặc sửa code.** Khi được đưa notebook hoặc kết quả, nhận xét trước, chưa code.
- Luôn kiểm tra rò rỉ dữ liệu:
  - Lag < 24 giờ.
  - Rolling vượt quá ngày D−1.
  - Scaler hoặc bất kỳ bước fit nào dùng dữ liệu ngoài tập train.
  - Dùng test để tune.
  - Tự biến đổi feature lịch thay vì lấy từ module chung.
- Mọi con số về dữ liệu đưa vào báo cáo phải lấy từ code của nhóm, không lấy từ trí nhớ hay nguồn ngoài.
- Khi bị chỉ ra sai: thừa nhận và sửa đúng chỗ.
- Không thêm dòng Co-Authored-By vào commit message.
- Khi nhóm đã đồng ý thay đổi một quyết định: cập nhật `docs/ke-hoach-thuc-nghiem.md` trước (ghi ngày ở đầu file), cập nhật phần tóm tắt ở file này nếu liên quan, rồi mới sửa code.

## Trạng thái

- Đã có dữ liệu gốc `data/01-raw/PJME_hourly.csv` (145.366 dòng). Các con số ở mục 2 của docs đã được xác nhận trong notebook 00. **Không sửa, không ghi đè file này.**
- **Đã xong bước 1** (30/11/2026): `notebooks/00_data_audit.ipynb`, biểu đồ `results/figures/00_*.png`, mốc Sandy đã chốt.
- **Đã xong bước 2** (30/11/2026): `config/settings.py`, `src/preprocess.py`, `src/calendar_features.py`, `entrypoint/run_preprocess.py`, test trong `tests/`, `requirements.txt` và `requirements-dev.txt` (phiên bản tạm thời, sẽ chốt theo Kaggle).
  - Tạo file sạch: `python entrypoint/run_preprocess.py` (file này không nằm trong git). Chạy test: `python -m pytest`.
  - Report của `preprocess` khớp với notebook 00. Notebook 00 đã chạy lại bằng code chung và ra cùng mốc Sandy. Đoạn xử lý tạm cũ chỉ còn trong một ô đối chiếu, **không dùng lại ở nơi khác**.
- **Đã xong code bước 3** (30/11/2026): `src/make_samples.py`, `src/evaluate.py`, `entrypoint/run_baseline.py` và test. Tạo lại dự báo naive: `python entrypoint/run_baseline.py` (chỉ in metric trên val). **Chưa tính metric trên test**, `FINAL_MODELS` đang trống.
- Chưa có code model.
- Việc tiếp theo: **push và bàn giao cho Hồng Bảo**, rồi làm song song model và **bước 4, `notebooks/01_eda.ipynb`** (xem mục 6 và 9 trong `docs/ke-hoach-thuc-nghiem.md`).
