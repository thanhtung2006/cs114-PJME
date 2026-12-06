# CLAUDE.md

Hướng dẫn cho coding agent khi làm việc trong repo này. Đọc file này ở đầu mỗi phiên.

## Dự án

- Đồ án môn CS114 – Machine Learning, nhóm 2 người. Đề tài: **dự báo phụ tải điện day-ahead** cho vùng PJM East (PJME).
- Bài toán: tại cuối ngày D−1, dự báo 24 giá trị tải (MW) của ngày D. Input gồm 168 giờ quá khứ và thông tin lịch.
- Các mô hình:
  - **Baseline:** seasonal naive (cùng giờ tuần trước).
  - **A:** XGBoost + feature engineering (mô hình chính 1). Bộ 5A trong docs là bộ khởi điểm, feature cuối được chốt bằng ablation trên val.
  - **C:** LSTM (mô hình chính 2).
  - **B:** XGBoost-raw, dùng 168 giá trị tải thô, các cột lịch dạng thô tương ứng với cột mà cấu hình cuối của C dùng (theo thiết kế hiện tại: `hour`, `dayofweek`, `dayofyear`, `is_weekend`, `is_holiday`, không có `month`; thêm cột ngày đặc biệt nếu C dùng; luôn giữ `hour` của giờ đích) và 7 cờ `is_holiday` của các ngày D−1 đến D−7, không có feature tự thiết kế (ablation). Bắt đầu khi cột lịch của C đã cố định, không chờ chốt cấu hình cuối của C. Theo cột lịch Hồng Bảo báo (05/12/2026), B có 180 cột: 168 tải thô, `hour`, `dayofweek`, `dayofyear`, `is_weekend`, `is_holiday` và 7 cờ lễ, không có cột ngày đặc biệt (đặc tả ở mục 5B). **Không đưa vào so sánh cuối (05/12/2026):** đã tune 16 cấu hình trên val, không chạy `final`.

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
- **XGBoost:** mọi feature chỉ được dùng tải đến hết 23:00 ngày D−1 (thời điểm dự báo), không dùng `lag_364`, rolling chỉ tính đến hết ngày D−1. Nếu biến đổi target thì phải đổi dự báo về MW trước khi tạo file dự báo và đánh giá.
- **Feature lịch:** chỉ chọn cột theo tên trong config, không tự biến đổi. `is_holiday = 1` nếu là ngày lễ thật **hoặc** ngày nghỉ bù, cả hai chỉ lấy từ các quy tắc của `USFederalHolidayCalendar`.
- **6 cột ngày đặc biệt (mục 4.3, đã cài đặt ở bước 5).** Đó là `CAL_FLAG_COLS`: `is_prev_holiday`, `is_after_thanksgiving`, `is_dec24`, `is_dec26_31`, `is_major_holiday`, `n_holidays_prev7`. Các cột này không nằm trong `XGB_CAL_COLS` và `LSTM_CAL_COLS`; luôn chọn cột theo tên. Đây là cột chung: A thử trong ablation, C được quyền dùng qua `X_day` (không dùng trong `X_seq`), B theo C. `is_prev_holiday` là `is_holiday` của D−1, bật bất kể D có là lễ hay không. `is_major_holiday` chỉ tính ngày lễ thật của Năm mới, Tạ ơn và Giáng sinh. `n_holidays_prev7` giữ số nguyên, không scale. **Không model nào tự tạo cờ riêng, và không thêm cờ cần lịch D+1.**
- **Thứ tự thực hiện (mục 6):** (1) 00_data_audit → (2) config/preprocess/calendar_features → (3) make_samples/evaluate/baseline, rồi bàn giao → (4) 01_eda, làm song song với model → (5) thêm 6 cột ngày đặc biệt vào `calendar_features` và nhóm metric ngày đặc biệt vào `evaluate`. Notebook 01 chỉ dùng train để tìm feature **ứng viên**, không chốt feature; kiểm tra ngoại suy bằng val. Phần có test chỉ làm sau khi mở test. Biểu đồ theo giờ, thứ hay ngày lễ chỉ được vẽ trên chuỗi sạch, không vẽ trên dữ liệu gốc.
- **Đánh giá (mục 4.4):** metric tính trên MW (MAPE là chính, kèm MAE, RMSE), qua hàm `evaluate` chung. Không tính các giờ có `imputed` khác 0.
- **Thực nghiệm (mục 4.5):**
  - Chỉ tune trên val. Không chạm vào test trước khi chốt model.
  - **Chặn test:** chỉ tính metric trên test qua `evaluate`, không tự tính. Phải chốt cả `xgb` và `lstm` trong `FINAL_MODELS` trước (từ 05/12/2026 không còn `xgb-raw`). Chỉ Thanh Tùng sửa `FINAL_MODELS`; Hồng Bảo gửi cấu hình cuối của C cho Thanh Tùng. Agent không tự thêm cấu hình vào `FINAL_MODELS` và không truyền `allow_test=True`, trừ khi người dùng yêu cầu rõ ràng.
  - **Chạy test chính thức (bản 27):** chỉ qua `run_xgboost.py test` (A), `run_lstm_final.py test` (C, không train lại, cần `check` đạt) và `run_baseline.py --log` (naive). `require_first_test_run` chặn chạy lần hai; muốn chạy lại phải sửa docs và thêm lý do vào `TEST_RERUN_REASONS` rồi commit. Agent không chạy các lệnh này khi người dùng chưa bảo.
  - Chọn cấu hình theo `overall` MAPE trên val. Early stopping dùng loss của model trên val. Giờ có `imputed` khác 0 vẫn dùng khi train và early stopping.
  - Ghi kết quả bằng `log_result` vào `results/<model>.csv`, chỉ thêm dòng.
  - **Ngân sách cũ (30/11/2026): 20 cấu hình cho mỗi model**, tính cả ablation feature (gồm cấu hình mốc), tune tham số và loss. Chạy lại cùng cấu hình với seed khác thì không tính thêm. **Ngoại lệ (03/12/2026):** C được tối đa **36 cấu hình** (quét đủ `units` {32, 64, 128} × `dense_units` {0, 64} × loss {MAE, MSE} × `learning_rate` {2e-3, 1e-3, 5e-4}). Mức tối đa 20 đã được thay bằng luật số cấu hình mới ở dưới (bản 24): A dùng 20/20 theo luật cũ, 36 cấu hình của C được hợp thức hóa hồi tố, B dừng sau 16 cấu hình khai báo trước và không đưa vào so sánh cuối (bản 25).
  - **Model A (đặc tả ở mục 5A, config ở `config/xgb_settings.py`):** #1 mốc → #2–5 ablation → #6–7 tối đa 2 thay đổi feature do quan sát → #8 đổi loss → #9–20 tune 6 bộ tham số × 2 loss đã khai báo. Với #6–7, **người dùng chọn** tối đa 2 trong đúng 3 ứng viên cố định, agent không tự chọn và không thêm ứng viên: (1) `load_d1_h_minus1` + `load_d1_h_plus1` (đi chung), (2) `peak_hour_d1`, (3) `range_d1`. `load_d1_h_plus1` **phải là NaN ở h = 23** để không lấy giờ của ngày D. Ứng viên không dùng chỉ được thử sau khi đã chốt A, ghi rõ là ngoài kế hoạch. Lý do chọn phải được khai báo và ghi vào `results/xgb_runs.csv` trước khi chạy. Nếu còn dư thì chuyển sang tune. Không đổi tham số cố định và danh sách tune. Chỉ chạy cấu hình bằng `entrypoint/run_xgboost.py`, sau khi code đã được duyệt và commit. Feature importance và learning curve chỉ dùng để giải thích, không dùng để sửa bộ feature hay cấu hình. Notebook kết quả theo các quy tắc vẽ ở mục 5A (hai tuần vẽ, phân phối sai số, sai số và mức thay đổi tải, danh sách 10 hình), không đổi sau khi xem hình.
  - **Luật số cấu hình mới (05/12/2026, bản 24, thay mức tối đa 20 ở trên, áp dụng cho A, B và C; với C áp dụng hồi tố cho 36 cấu hình đã chạy ngày 03/12/2026):** không còn mức tối đa chung. Trước khi chạy, mỗi model khai báo trong docs không gian tìm kiếm, thứ tự chạy và số cấu hình dự kiến, rồi commit. Muốn chạy thêm thì sửa khai báo và commit trước. **Mọi lần chạy trên val, kể cả chạy thử, đều ghi bằng `log_result`.** Báo cáo nêu số cấu hình của A và C (không nhắc B, bản 25). A đã dùng 20/20 theo luật cũ.
  - **Model B (đặc tả ở mục 5B, config ở `config/xgb_raw_settings.py`):** 16 cấu hình khai báo trước: #1 mốc (`BASE_PARAMS` của A, `reg:squarederror`) → #2 đổi loss → #3–14 6 bộ tune của A × 2 loss → #15–16 bộ dự phòng của A × 2 loss. Target `y`, không ablation. Cột `config` dạng gọn (`features = "xgb-raw-v1"` và `cal_cols`), danh sách 180 cột cố định bằng test. Chỉ chạy bằng `entrypoint/run_xgboost_raw.py` (`baseline`, `tune`, `final`), sau khi code đã được duyệt và commit. `fit_model` của A chỉ được sửa nhỏ để nhận hàm tạo feature. Sau khi sửa, phải train lại #19 seed 42 và khớp `predictions/xgb_val_seed42.csv` (lệch tối đa 0,01 MW, cùng `best_iteration`), nếu không thì dừng. Importance (SHAP gộp theo ngày D−k, permutation theo 4 nhóm) chỉ trên val, chỉ để giải thích. So A–B và B–C chỉ báo chênh lệch theo nhóm, gọi là "quan sát trên val", không kiểm định. **Đã dừng (05/12/2026, docs bản 25):** chạy 16/16 cấu hình trên val, không chạy `final`, không có trong `FINAL_MODELS`, không làm importance và so sánh A–B, B–C.
  - **Ablation của A làm cộng dồn** (mỗi bước so với cấu hình đang giữ, đạt thì giữ rồi mới sang bước sau), theo thứ tự: target `y / M(1)` → nhóm 6 cột ngày đặc biệt → nhóm xu hướng → bỏ `lag_168`. Không thử nhóm EWMA. Ngưỡng theo `overall` MAPE trên val: khi thêm feature hoặc đổi target, giữ nếu MAPE giảm ít nhất 0,05 điểm phần trăm; khi bỏ feature, giữ việc bỏ nếu MAPE không tăng quá 0,05 điểm phần trăm. Khi so ngưỡng này trong code, dùng sai số 1e-9. Nhóm cờ có luật riêng. Ablation chạy với bộ tham số cố định ở mục 5A, nên feature bị loại vẫn có thể có ích với bộ tham số khác.
  - **Luật giữ nhóm 6 cột của A** (đặt trước): thử cả nhóm cùng lúc. Chỉ giữ nếu trên val `overall` MAPE không tăng **và** MAPE nhóm **ngày đặc biệt** (`special_days`) giảm. Nhóm này gồm các ngày là lễ hoặc có ít nhất 1 trong 5 cờ bật (không tính `n_holidays_prev7`). Lấy từ `evaluate` (`group = special_days`, `value = holiday_or_flag`), không tự tính bằng cách khác.
  - Không retrain trên train+val. Early stopping trên val.
  - Seed: khi tune chạy 1 seed (42). Cấu hình cuối của LSTM chạy 3 seed (42, 43, 44); XGBoost cũng vậy nếu có lấy mẫu. C dự báo test bằng trọng số đã lưu của 3 seed, không train lại (khác A), báo metric từng seed và mean ± std, không lấy trung bình dự báo (bản 26). **"Sát nhau" (A, B và C):** cách cấu hình tốt nhất không quá 0,05 điểm phần trăm (sai số 1e-9), tối đa 3 cấu hình. Chạy lại các cấu hình này với 3 seed rồi chọn theo MAPE trung bình; với A và B, cấu hình không lấy mẫu dùng kết quả của seed 42 (cấu hình cuối khi đó không có ± std, ghi rõ trong báo cáo).

## Quy ước repo

```
config/                 # settings.py: cấu hình chung · xgb_settings.py: model A · xgb_raw_settings.py: model B
data/01-raw/            # PJME_hourly.csv gốc — không sửa
data/02-preprocessed/   # Chuỗi sạch do preprocess tạo
docs/                   # Tài liệu của nhóm (nguồn sự thật)
entrypoint/             # Script chạy từ dòng lệnh
notebooks/              # Gọi lại code trong src/, không viết lại
  00_data_audit.ipynb   # Kiểm tra dữ liệu gốc → bằng chứng cho tiền xử lý
  01_eda.ipynb          # EDA trên chuỗi sạch → feature ứng viên kèm bằng chứng
  xgboost_results.ipynb # Kết quả của A trên val: chỉ đọc file và vẽ hình
src/                    # Code chung: preprocess, calendar_features, make_samples, evaluate
src/pipelines/          # Pipeline train/predict của từng model
tests/                  # Kiểm tra cho code chung và pipeline
predictions/            # <model>_<split>[_seed<k>].csv, cột: datetime, y_true, y_pred
results/<model>.csv     # Mỗi lần chạy thêm 1 dòng (các cột xem mục 4.5)
results/<model>_test_metrics.csv  # Metric đầy đủ trên test của A, C, naive (ghi khi chạy test chính thức)
results/xgb_*.csv       # File phụ của A: xgb_runs, xgb_val_errors, xgb_importance, xgb_learning_curve (mục 5A)
results/xgb-raw_*.csv   # File phụ của B: xgb-raw_runs, xgb-raw_importance (mục 5B)
results/figures/        # Biểu đồ cho báo cáo
```

- Đường dẫn, mốc ngày, seed và danh sách cột đặt trong `config/`, không hard-code trong notebook.
- Notebook chỉ gọi lại code chung trong `src/`, không viết lại tiền xử lý, feature lịch hay evaluate.
- Code phải chạy được trên cả máy local (Windows, chỉ có CPU) và Kaggle Notebook. Không giả định có GPU khi chạy local.

## Quy tắc làm việc

- Trả lời bằng tiếng Việt, ngắn gọn, có cấu trúc.
- **Hỏi trước khi viết hoặc sửa code.** Khi được đưa notebook hoặc kết quả, nhận xét trước, chưa code.
- Luôn kiểm tra rò rỉ dữ liệu:
  - Feature dùng tải sau 23:00 ngày D−1.
  - Rolling vượt quá ngày D−1.
  - Scaler hoặc bất kỳ bước fit nào dùng dữ liệu ngoài tập train.
  - Dùng test để tune.
  - Tự biến đổi feature lịch thay vì lấy từ module chung.
- Mọi con số về dữ liệu đưa vào báo cáo phải lấy từ code của nhóm, không lấy từ trí nhớ hay nguồn ngoài.
- Khi bị chỉ ra sai: thừa nhận và sửa đúng chỗ.
- Không thêm dòng Co-Authored-By vào commit message.
- Nhánh git: `xgboost` (Thanh Tùng), `lstm` (Hồng Bảo). Việc chung có thể làm trên nhánh riêng theo chủ đề (ví dụ `eda`). Gộp vào `main` qua pull request.
- Khi nhóm đã đồng ý thay đổi một quyết định: cập nhật `docs/ke-hoach-thuc-nghiem.md` trước (ghi ngày ở đầu file), cập nhật phần tóm tắt ở file này nếu liên quan, rồi mới sửa code.

## Trạng thái

- Đã có dữ liệu gốc `data/01-raw/PJME_hourly.csv` (145.366 dòng). Các con số ở mục 2 của docs đã được xác nhận trong notebook 00. **Không sửa, không ghi đè file này.**
- **Đã xong bước 1** (30/11/2026): `notebooks/00_data_audit.ipynb`, biểu đồ `results/figures/00_*.png`, mốc Sandy đã chốt.
- **Đã xong bước 2** (30/11/2026): `config/settings.py`, `src/preprocess.py`, `src/calendar_features.py`, `entrypoint/run_preprocess.py`, test trong `tests/`, `requirements.txt` và `requirements-dev.txt` (phiên bản tạm thời, sẽ chốt theo Kaggle). xgboost nằm riêng trong `requirements-xgb.txt`, chỉ cần khi làm A hoặc B. TensorFlow 2.21.0, Keras 3.13.2 và scikit-learn nằm riêng trong `requirements-lstm.txt`, chỉ cần khi làm C hoặc chạy `entrypoint/run_lstm_final.py`.
  - Tạo file sạch: `python entrypoint/run_preprocess.py` (file này không nằm trong git). Chạy test: `python -m pytest`.
  - Report của `preprocess` khớp với notebook 00. Notebook 00 đã chạy lại bằng code chung và ra cùng mốc Sandy. Đoạn xử lý tạm cũ chỉ còn trong một ô đối chiếu, **không dùng lại ở nơi khác**.
- **Đã xong code bước 3** (30/11/2026): `src/make_samples.py`, `src/evaluate.py`, `entrypoint/run_baseline.py` và test. Tạo lại dự báo naive: `python entrypoint/run_baseline.py` (chỉ in metric trên val). Đã chạy test chính thức ngày 06/12/2026 trên commit `333f749` (kết quả ở mục 10 của docs). **Ngoại lệ ngày 03/12/2026:** Thanh Tùng cho phép xem metric test của A. A đã chốt từ 01/12/2026 (`FINAL_MODELS["xgb"]`, #19) và không đổi sau đó. C tune ngày 03/12/2026, chọn cấu hình theo val. Đánh giá test chính thức vẫn đi qua cổng test như bình thường. Script trong `.scratch/` cũng tính metric test của seasonal naive. `FINAL_MODELS` có `xgb` (#19) và `lstm` (#14). Test đã mở: không chọn lại cấu hình; `TEST_RERUN_REASONS` rỗng, chạy lại phải có lý do trong docs.
  - Code bước 1–3 đã push lên `main`. Đã bàn giao cho Hồng Bảo: đã gửi hướng dẫn và báo các thay đổi của bản 13 (01/12/2026).
- **Đã xong bước 4** (30/11/2026): `notebooks/01_eda.ipynb` (đã gộp vào `main`) và 13 hình `results/figures/01_*.png`. Kết quả, danh sách ứng viên và 6 hình cho báo cáo đã được duyệt. Mục 5.2 của notebook là đề xuất trước khi chốt; kế hoạch ablation chính thức ở mục 4.5 của docs.
- **Đã xong code bước 5** (30/11/2026, đã gộp vào `main` qua pull request #2): 6 cột `CAL_FLAG_COLS` trong `src/calendar_features.py`, nhóm metric `special_days` trong `src/evaluate.py`, config và test.
- **Đang làm model A trên nhánh `xgboost`** (từ 01/12/2026, xem mục 4.5, 5A và 9 trong `docs/ke-hoach-thuc-nghiem.md`). Docs, code và test đã được duyệt. **Đã chạy #1–20 và đã chốt model A: cấu hình #19 trong `FINAL_MODELS["xgb"]`, không đổi nữa** (01/12/2026, đã hết ngân sách; `overall` MAPE trên val 3,536 ± 0,007% qua 3 seed). Bộ feature và target đã chốt theo **#3** (5A + 6 cột ngày đặc biệt, target `y`, `overall` MAPE trên val 3,62%). Kết quả nằm trong `results/xgb.csv`, `results/xgb_runs.csv`, `results/xgb_val_errors.csv`, `results/xgb_importance.csv` và `results/xgb_learning_curve.csv`. **Đã chạy `curve`, và notebook kết quả A đã xong** (`notebooks/xgboost_results.ipynb`, 10 hình `results/figures/xgb_*.png`, chỉ dùng val). Dự báo val ở `predictions/xgb_val_seed{42,43,44}.csv`. Mỗi giai đoạn phải được duyệt trước khi commit kết quả.
- **Đã dừng model B** (nhánh `xgboost-raw`, đặc tả ở mục 5B). Đã xong docs, config và feature thô, sửa nhỏ `fit_model` kèm bước chặn (#19 khớp), experiment, script và test; đã chạy `baseline` và `tune` (16/16 cấu hình trên val, commit `c60341f`). **Không chạy `final`**, không đưa vào so sánh cuối (quyết định 05/12/2026, docs bản 25). Không sửa `FINAL_MODELS`. Cột lịch của C lấy theo Hồng Bảo báo, **chờ đối chiếu khi gộp `lstm`** (`test_calendar_cols_match_final_lstm` giữ nguyên, xử lý khi có `lstm`).
