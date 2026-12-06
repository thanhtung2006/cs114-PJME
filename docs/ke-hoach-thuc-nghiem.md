# Kế hoạch thực nghiệm và các thống nhất — Đồ án CS114: Dự báo phụ tải điện PJME

> Cập nhật: 06/12/2026 (bản 28 — ghi lại lần chạy test chính thức ngày 06/12/2026 và bảng kết quả (mục 9 và 10)).
> Trước đó: 06/12/2026 (bản 27 — cách chạy test chính thức của A, C và naive: lệnh `test` của `run_xgboost.py` và `run_lstm_final.py`, `run_baseline.py --log`, chặn chạy lần hai bằng `require_first_test_run`, file `results/<model>_test_metrics.csv` (mục 4.5, 5A và 7)).; 06/12/2026 (bản 26 — sửa các câu về số cấu hình cho khớp bản 24 và 25: không còn mức tối đa 20, A dùng 20/20 theo luật cũ, 36 cấu hình của C được hợp thức hóa hồi tố và giữ như một sự kiện có ngày, B đã dừng; báo cáo nêu số cấu hình của A và C; đối chiếu số cấu hình và thời điểm chạy của C sau khi gộp `lstm` (mục 4.5, 8 và 9); khai báo trước cách C dự báo test (mục 4.5); thêm `requirements-lstm.txt` (mục 4.5 và 7)).; 05/12/2026 (bản 25 — B không đưa vào so sánh cuối, điều kiện mở test chỉ còn `xgb` và `lstm` (mục 4.5 và 5B); ghi lại ngoại lệ xem metric test của A ngày 03/12/2026 (mục 4.5 và 10); phần so sánh trong báo cáo chỉ còn A và C (mục 8); cập nhật mục 9 và 10); 05/12/2026 (bản 24 — thay mức tối đa 20 cấu hình bằng luật khai báo trước, áp dụng cho A, B và C; với C, luật áp dụng hồi tố cho 36 cấu hình đã chạy ngày 03/12/2026 (mục 4.5); thêm dòng thời gian của luật số cấu hình cho báo cáo (mục 8); đặc tả model B (mục 5B): 180 cột thô, 16 cấu hình, cách chọn cấu hình cuối, sửa nhỏ `fit_model` của A kèm bước chặn, importance và cách so với A và C; B bắt đầu khi cột lịch của C đã cố định, không chờ chốt cấu hình cuối của C (mục 5B); luật "sát nhau" và quy tắc seed của XGBoost áp dụng cho B (mục 4.5); hạn chế cần nêu khi so A, B, C (mục 8). Bản 23 nằm trên nhánh `lstm`, chưa gộp vào `main`); 01/12/2026 (bản 22 — cập nhật trạng thái: đã chạy `curve`, notebook kết quả A đã xong; thêm quan sát về learning curve (mục 8); viết lại cách đọc phân tích sai số và mức thay đổi tải (mục 5A và 8; cách tính và ngưỡng không đổi); ghi rõ lý do của hạn chế thời tiết; bản 21 — thêm lệnh `curve` và các quy tắc vẽ của notebook kết quả A (mục 5A); thêm phân tích sai số và mức thay đổi tải so với hôm trước (mục 5A, kết quả ở mục 8); ghi rõ chỉ Thanh Tùng sửa `FINAL_MODELS` (mục 4.5); sửa lỗi làm tròn ở mục 8 (0,573 thành 0,574); bản 20 — cập nhật trạng thái: đã chọn cấu hình cuối #19 của A và ghi vào `FINAL_MODELS`; thêm quan sát về cấu hình cuối và importance cho báo cáo (mục 8); bản 19 — cập nhật trạng thái: đã chạy #1–20 của A, chưa chọn cấu hình cuối; thêm quan sát về loss và tune cho báo cáo (mục 8); bản 18 — cập nhật trạng thái: đã chạy #1–6 của A, đang giữ #3; thêm lưu ý cho báo cáo về lý do của #6 và về `special_days` (mục 8); bản 17 — cập nhật trạng thái: đã chạy #1–5 của A; thêm lưu ý cho báo cáo về #2 và #4 (mục 8); chọn ứng viên 1 cho #6; bản 16 — viết lại quy tắc chống rò rỉ ở mục 4.3 thành nguyên tắc chung (làm rõ cách diễn đạt, không đổi nội dung đã chốt); cập nhật trạng thái: đã chạy #1 của A; bản 15 — đặc tả model A (mục 5A): định nghĩa feature, tham số cố định, danh sách tune, file phụ, cách chạy lại, feature importance; phân bổ lại 20 cấu hình của A, có tối đa 2 cấu hình cho thay đổi feature do quan sát, chọn trong danh sách 3 ứng viên cố định (mục 4.5); ngưỡng "sát nhau" cho A và C; làm rõ quy tắc lag < 24 giờ và tên file dự báo; thêm `requirements-xgb.txt`; thêm hạn chế về thời tiết và các hướng mở rộng; bản 14 — cập nhật trạng thái ở mục 9 và 10: đã gộp `calendar-flags` vào `main`, đã bàn giao cho Hồng Bảo, đang làm model A; bản 13 — đã cài đặt 6 cột ngày đặc biệt (`CAL_FLAG_COLS`, kèm lý do của `is_major_holiday`) và nhóm metric `special_days`, ngưỡng 0,05 điểm phần trăm cho các bước ablation không phải nhóm cờ; bản 12 — đổi điều kiện 2 của luật giữ nhóm cờ và thêm kế hoạch cho nhóm metric ngày đặc biệt (chưa cài đặt), ablation của A làm cộng dồn, chốt cách tính cột "hôm qua là lễ" và cột số ngày lễ, ghi rõ cột lịch của B (có `dayofyear`); bản 11 — mô tả lại notebook 01 theo hướng khám phá và thêm kết quả chính, feature của A chốt bằng ablation trên val, kế hoạch thêm 6 cột ngày đặc biệt (chưa cài đặt), ngân sách 20 cấu hình, thứ tự ablation của A và luật giữ nhóm cờ, 5A là bộ feature khởi điểm, B dùng cột lịch theo C, nhánh theo chủ đề; bản 10 — đổi thứ tự bước 3 và 4, quy tắc loại ngày tổng quát và số ngày từng tập, tên file dự báo, quy tắc ngày cao điểm, cơ chế chặn test, mỗi model một file kết quả, quy ước git; chốt quy tắc scale `y`, giờ imputed khi train, cách chọn cấu hình và 7 cờ ngày lễ của B; bản 9 — đổi quy tắc `is_holiday`, thêm cột `imputed` và định dạng file sạch, loại mẫu D = 10/12/2010, metric bỏ các giờ có `imputed` khác 0, model B dùng lịch dạng thô; bản 8 — làm rõ cách fit scaler của LSTM, sửa lý do không dùng MinMaxScaler, thêm quy tắc scale `y`; bản 7 — chốt mốc Sandy, thêm kết quả notebook 00; bản 6 — thêm phân công). Đây là **nguồn sự thật** cho mọi quyết định của nhóm. Các mục ghi **[ĐÃ CHỐT]** không được tự ý thay đổi. Muốn đổi thì nhóm thống nhất trước, cập nhật file này, rồi mới sửa code.

## 1. Bối cảnh

- Đồ án môn CS114 – Machine Learning, nhóm 2 thành viên. Mỗi người phụ trách 1 mô hình: **XGBoost + feature engineering** và **LSTM**.
- Đề tài: dự báo phụ tải điện theo giờ cho vùng PJM East (PJME).
- Môi trường: một người chạy local (Windows, CPU, không có GPU NVIDIA), một người chạy Kaggle Notebook. LSTM chạy trên Kaggle GPU.

### Phân công [ĐÃ CHỐT]

| Thành viên | Phụ trách |
|---|---|
| **Thanh Tùng** | Bước 1–4 ở mục 6: notebook 00, code chung (gồm baseline), notebook 01. Model **A (XGBoost + feature)** và **B (XGBoost-raw)** |
| **Hồng Bảo** | Model **C (LSTM)**, bao gồm sửa notebook LSTM cũ cho khớp các mục đã chốt (mục 10) |

- Code chung trong `src/` do Thanh Tùng phụ trách. Khi thay đổi code chung, phải báo cho cả nhóm, vì cả hai model đều dùng.
- Pipeline của mỗi model đặt riêng trong `src/pipelines/` (ví dụ `xgboost_*.py`, `lstm_*.py`). Mỗi người chỉ sửa pipeline của mình.

## 2. Dữ liệu

- Nguồn: Kaggle "Hourly Energy Consumption" (robikscube), số liệu gốc từ PJM Interconnection.
- File: `data/01-raw/PJME_hourly.csv` (4,07 MB, đưa vào repo ngày 30/11/2026).
  - 2 cột `Datetime`, `PJME_MW` (MW), **145.366 dòng**, không có NaN.
  - Chuỗi gốc chạy từ 01/01/2002 01:00 đến 03/08/2018 00:00.
  - File **không sắp theo thời gian**.
- Thống kê mô tả (dữ liệu gốc, trước tiền xử lý):
  - Mean 32.080,2 MW · std 6.464,0 MW.
  - Min 14.544 MW, nhãn gốc 30/10/2012 04:00 (bão Sandy).
  - Max 62.009 MW, nhãn gốc 02/08/2006 17:00 (nắng nóng).
- *Các con số trong mục này đã được kiểm tra nhanh bằng pandas ngày 30/11/2026 trên file gốc, và đã được xác nhận lại trong `notebooks/00_data_audit.ipynb`. Code chung vẫn phải in lại để đối chiếu, và số liệu trong báo cáo phải lấy từ code chung.*
- **Mốc thời gian kiểu hour-ending** (có bằng chứng từ dữ liệu): mốc 01:00 là tải từ 00:00 đến 01:00, mốc 00:00 ngày D+1 là giờ cuối của ngày D. Bằng chứng:
  - Mùa xuân bị thiếu nhãn 03:00, đúng với khoảng 02:00–03:00 không tồn tại.
  - Mùa thu bị trùng nhãn 02:00, đúng với khoảng 01:00–02:00 xảy ra hai lần.
  - So hai giả thuyết trên 21 mốc (17 mốc thiếu mùa xuân và 4 mốc trùng mùa thu): hour-ending khớp **21/21**, hour-beginning khớp **0/21**.
  - Đối chiếu ngược với lịch DST tự tính: **33/33** lần đổi giờ trong phạm vi dữ liệu có đúng 1 mốc bất thường. Theo chiều xuôi, 33/34 mốc bất thường rơi đúng ngày đổi giờ. Ngoại lệ duy nhất là mốc 10/12/2010 00:00.
  - File gồm **6.058 khối ngày**. Sau khi trừ 1 giờ, cả 6.058 khối đều nằm gọn trong đúng 1 ngày lịch. 6.056/6.057 ranh giới khối có dạng 00:00 → 01:00, ngoại lệ duy nhất nằm đúng chỗ thiếu mốc 10/12/2010 00:00.
- **Mốc trùng và thiếu** (đã kiểm tra nhanh, khớp):
  - 4 mốc trùng, đều lúc 02:00 ngày lùi giờ: 02/11/2014, 01/11/2015, 06/11/2016, 05/11/2017.
  - 30 mốc thiếu:
    - 17 mốc 03:00 ngày tiến giờ mùa xuân: tháng 4 các năm 2002–2006, tháng 3 các năm 2007–2018.
    - 12 mốc 02:00 ngày lùi giờ mùa thu: tháng 10 các năm 2002–2006, tháng 11 các năm 2007–2013.
    - 1 mốc lẻ 10/12/2010 00:00.
  - Tháng của các mốc DST đổi đúng vào năm 2007, khớp với lần Mỹ đổi lịch DST. Đây thêm một bằng chứng cho nguyên nhân DST.
  - Ngày lùi giờ giai đoạn 2002–2013 bị *thiếu* thay vì *trùng*, tức dữ liệu không nhất quán giữa các năm. Nguyên nhân có thể nằm ở bước chuyển đổi của người đăng dataset.
- **Bão Sandy:** 15 giờ dưới 19.000 MW, tất cả nằm trong 29–31/10/2012 (thuộc tập train; đã kiểm tra nhanh). Đây là sự kiện mất điện có thật, **không phải lỗi đo**. Mất điện sau bão kéo dài nhiều ngày, nên tải có thể còn thấp bất thường sang đầu tháng 11. Ngưỡng 19.000 MW **không** dùng để xác định giai đoạn ảnh hưởng. Giai đoạn đã chốt là 29/10/2012 00:00 → 02/11/2012 23:00, theo nhãn đã trừ 1 giờ (xem mục 4.1).
- **Gai đơn lẻ:** không có giá trị bằng 0 hay âm, nhưng có **2 gai đơn lẻ năm 2002** lệch hơn 10% so với trung bình của giờ trước và giờ sau (ngưỡng 10% đặt trước, dùng để chọn điểm cần xem lại):

  | Nhãn gốc | Giá trị (MW) | Giờ trước / giờ sau (MW) | Lệch so với trung bình hai giờ kề |
  |---|---|---|---|
  | 28/03/2002 18:00 | 34.714 | 29.085 / 31.056 | +15,44% |
  | 19/11/2002 05:00 | 32.332 | 26.006 / 29.003 | +17,55% |

  - Có 4 điểm vượt ngưỡng, thuộc 2 cụm ứng với 2 gai này. Hai điểm còn lại là giờ ngay trước và ngay sau gai 19/11/2002, vượt ngưỡng vì nằm cạnh gai.
  - **Nghi là lỗi ghi nhận** vì cùng giờ của hôm trước và hôm sau không có gai như vậy, nhưng chỉ với dữ liệu này thì chưa khẳng định được. **[ĐÃ CHỐT] Giữ nguyên giá trị**, vì chỉ có 2 giờ và đều nằm trong tập train.
  - Có thể còn gai nhỏ hơn ngưỡng. Ví dụ, điểm 20/07/2003 11:00 (nhãn gốc) lệch 9,63%.
- Không có dữ liệu thời tiết.

## 3. Bài toán [ĐÃ CHỐT]

- **Day-ahead:** tại cuối ngày D−1, dự báo 24 giá trị tải (MW) của ngày D.
- Mỗi mẫu là 1 ngày D:
  - Input: 168 giờ trước ngày D, cộng thông tin lịch.
  - Output: 24 giờ của ngày D.

## 4. Thống nhất chung

### 4.1 Tiền xử lý (code chung)

1. Parse `Datetime`, sort tăng dần.
2. Trừ 1 giờ cho toàn bộ index, để mỗi nhãn là giờ bắt đầu và mỗi ngày gồm 00:00 đến 23:00. Chuỗi sau bước này chạy từ 01/01/2002 00:00 đến 02/08/2018 23:00. Bước này phải làm **trước** mọi thao tác dùng `date`, `hour` hoặc ngày lễ.
3. Mốc trùng: lấy trung bình (`imputed = 2`).
4. Reindex thành chuỗi giờ liên tục. Mốc thiếu: nội suy tuyến tính (`imputed = 1`).
5. **Không sửa giá trị giai đoạn Sandy.** Chỉ đánh dấu giai đoạn này bằng hai hằng số trong config, theo nhãn đã trừ 1 giờ. **[ĐÃ CHỐT, 30/11/2026]**
   - **`SANDY_START = 2012-10-29 00:00`**
   - **`SANDY_END = 2012-11-02 23:00`**

   Tiêu chí dưới đây được ghi vào notebook **trước khi** tính và vẽ (mục 7.1 của `notebooks/00_data_audit.ipynb`):
   - **Dữ liệu:** nhãn đã trừ 1 giờ, chỉ dùng đến hết tập train (31/12/2015). Mốc Sandy quyết định mẫu train, nên dùng val/test để chọn mốc là rò rỉ dữ liệu.
   - **Khoảng xét:** 25/10–10/11/2012.
   - **7 năm tham chiếu:** 2007–2010 và 2013–2015. Bỏ 2012 vì là năm đang xét. Bỏ 2011 vì cuối tháng 10/2011 có bão tuyết gây mất điện, có thể kéo cận dưới xuống. Các năm từ 2007 có cùng luật DST với 2012.
   - **Cách căn ngày:** theo số ngày tính từ Chủ nhật đầu tiên của tháng 11 (năm 2012 là 4/11). Cách này khớp cả thứ trong tuần lẫn ngày lùi giờ, và ngày dương lịch lệch tối đa 3 ngày.
   - **Chỉ số:** `r(d)` = tải trung bình ngày d / tải trung bình **7 ngày ứng với 18–24/10/2012** trong cùng năm. Cửa sổ quy đổi này có đủ 7 thứ và không giao với khoảng xét.
   - **Ngày bất thường:** `r(d)` năm 2012 thấp hơn (trung bình − **1 SD**) của `r(d)` ở 7 năm tham chiếu, tính riêng cho từng ngày đã căn (`ddof=1`). Các ngày khác là ngày bình thường, kể cả khi cao hơn dải.
   - **Ngày neo:** ngày trong khoảng xét có `r(d)` thấp hơn trung bình tham chiếu nhiều nhất. Nếu ngày này không bất thường thì không đề xuất mốc và báo lại.
   - **Quy tắc đối xứng:** từ ngày neo đi về hai phía, mỗi phía kết thúc khi gặp **2 ngày bình thường liên tiếp**. START là 00:00 của ngày bất thường xa nhất về phía trước, END là 23:00 của ngày bất thường xa nhất về phía sau. Lý do: với 1 SD, nếu `r(d)` gần phân phối chuẩn thì mỗi ngày bình thường có khoảng 16% khả năng nằm dưới cận dưới. Nếu lấy ngày bất thường cuối cùng bất kể ngày bình thường xen giữa, nhiễu sẽ quyết định END.
   - **Chạm biên** (hết khoảng xét mà chưa gặp đủ 2 ngày bình thường liên tiếp): phía sau thì mở rộng phần tính đến 17/11, nếu vẫn chưa đủ thì không tự kết luận. Phía trước thì không mở rộng và không tự kết luận. Phương án chính không chạm biên.
   - **Không dùng để chọn mốc:** ngưỡng 19.000 MW và tuần 22–28/10/2012. Tuần này giao với khoảng xét và ngày 28/10 có thể đã bị ảnh hưởng, nên chỉ vẽ để đối chiếu.

   **Kết quả:** ngày neo là 30/10/2012, có `r(d)` thấp hơn trung bình tham chiếu 29,8%. Năm ngày bất thường là 29/10–02/11. Biểu đồ: `results/figures/00_sandy.png`.

   **Độ nhạy** (chỉ để tham khảo, không dùng để đổi tiêu chí sau khi xem kết quả):

   | Phương án | START → END (ngày, 2012) | Số mẫu train bị loại |
   |---|---|---|
   | **Chính: 1 SD, quy tắc đối xứng** | **29/10 → 02/11** | **12** |
   | Quy tắc END cũ (ngày bất thường cuối cùng) | 29/10 → 02/11 | 12 |
   | Thêm 2002–2006 (không khớp ngày lùi giờ) | 29/10 → 02/11 | 12 |
   | Cận dưới = min các năm tham chiếu | 29/10 → 01/11 | 11 |
   | Ngưỡng 2 SD | 29/10 → 31/10 | 10 |
   | Không quy đổi (dùng MW trực tiếp) | 27/10 → 02/11 | 14 |

   Phương án chính cho khoảng dài hơn hai phương án có cận dưới thấp hơn (2 SD và min), đúng nguyên tắc **khi chưa chắc thì chọn mốc dài hơn**. Phương án không quy đổi cho START sớm hơn, nhưng lẫn cả chênh lệch mức tải giữa các năm nên không dùng để đổi mốc.
6. Bỏ các ngày không đủ 24 giờ (bước an toàn; sau bước 2 thì ngày đầu và ngày cuối đều đủ).
7. Kiểm tra cuối: index tăng dần, không trùng, không NaN, mỗi ngày đủ 24 giờ. In số mốc trùng/thiếu đã xử lý để đối chiếu với mục 2.

Kết quả là 1 file sạch: `data/02-preprocessed/PJME_clean.csv`. Không ai tự tiền xử lý riêng.
- **Định dạng:** CSV, UTF-8, xuống dòng bằng LF, gồm 3 cột `datetime` (nhãn đã trừ 1 giờ), `PJME_MW`, `imputed`. Chọn CSV vì không cần thêm `pyarrow` và dễ so SHA-256 giữa các máy.
- **Cột `imputed`:** 0 = giá trị gốc, 1 = nội suy (30 giờ), 2 = gộp trung bình (4 giờ). Đây là thông tin mô tả, **KHÔNG dùng làm feature**. Cột này chỉ dùng để loại mẫu (mục 4.2) và bỏ giờ khi tính metric (mục 4.4).
- **Kiểm tra file gốc:** `preprocess` dừng và báo lỗi nếu SHA-256 của file gốc khác giá trị trong config, và không ghi đè file sạch đã có.

**Bằng chứng cho từng bước** (thể hiện trong `notebooks/00_data_audit.ipynb`, trên dữ liệu gốc; riêng phần chọn mốc Sandy dùng nhãn đã trừ 1 giờ):

| Bước | Bằng chứng cần có |
|---|---|
| 1. Sort | `is_monotonic_increasing = False`; các dòng đầu file bắt đầu từ 31/12/2002 |
| 2. Trừ 1 giờ | Thứ tự dòng trong file được nhóm theo khối ngày 01:00 → 00:00 hôm sau. Mốc thiếu mùa xuân là 03:00, mốc trùng mùa thu là 02:00. Ngày của các mốc khớp chính xác với lịch DST của Mỹ, tức là đổi theo luật năm 2007. Kết quả: 6.058/6.058 khối nằm gọn trong 1 ngày sau khi trừ 1 giờ, 33/33 lần đổi giờ có đúng 1 mốc bất thường, hour-ending khớp 21/21 còn hour-beginning khớp 0/21 |
| 3. Gộp trùng bằng trung bình | Bảng 4 mốc trùng kèm 2 giá trị và độ lệch %. Đây là 2 giờ đo thật của giờ bị lặp. MW là công suất trung bình trong giờ, nên lấy trung bình là hợp lý, còn cộng lại thì sai |
| 4. Reindex và nội suy | Bảng 30 mốc thiếu cho thấy mỗi chỗ chỉ thiếu 1 giờ lẻ, không có đoạn thiếu dài (in độ dài các đoạn thiếu liên tiếp) |
| 5. Sandy | 15 giờ dưới 19.000 MW chỉ nằm trong 29–31/10/2012. Kèm biểu đồ 25/10–10/11/2012 so với mốc tham chiếu, và tiêu chí được ghi **trước** khi vẽ. Kết quả: 5 ngày bất thường, 29/10–02/11/2012 |
| Outlier: không sửa | Histogram, boxplot, top 10 giá trị thấp nhất và cao nhất kèm thời điểm. Không có giá trị 0 hay giá trị âm. **Có 2 gai đơn lẻ** vượt ngưỡng xem lại 10%: 28/03/2002 18:00 (+15,44%) và 19/11/2002 05:00 (+17,55%), theo nhãn gốc. Giữ nguyên giá trị (mục 2). Theo quy tắc 1,5×IQR, 3.450 giờ vượt cận trên, phần lớn vào mùa hè; 5 giờ dưới cận dưới đều thuộc ngày 30/10/2012 (nhãn gốc). Các điểm này không mặc định là lỗi |

### 4.2 Chia dữ liệu [ĐÃ CHỐT]

| Tập | Ngày D được dự báo | Dùng để |
|---|---|---|
| Train | 2002 → 31/12/2015 | Huấn luyện |
| Validation | 01/01/2016 → 31/12/2016 | Tune, early stopping |
| Test | 01/01/2017 → 02/08/2018 | Đánh giá 1 lần cuối |

- Chia theo ngày D, tức ngày của nhãn, không shuffle.
- Phần input 168 giờ của các ngày đầu tập val và test được lấy từ giai đoạn liền trước. Điều này hợp lệ vì phần đó chỉ là input, không phải nhãn.
- Ngày train đầu tiên là ngày đầu có đủ 7 ngày quá khứ, tức **08/01/2002**.
- **Loại mẫu Sandy:** bỏ khỏi tập train mọi mẫu có ngày D *hoặc* cửa sổ input 168 giờ giao với khoảng [`SANDY_START`, `SANDY_END`]. Tức là các ngày D từ ngày của `SANDY_START` đến ngày của `SANDY_END` + 7 ngày. Với mốc đã chốt, **12 ngày D bị loại: từ 29/10/2012 đến 09/11/2012** (tính cả hai đầu). Áp dụng cho cả A, B, C và baseline.
- **Loại mẫu bị rò rỉ qua nội suy** (áp dụng cho **mọi tập**). Trong dữ liệu chỉ có **D = 10/12/2010**. Giờ 09/12/2010 23:00 là giờ cuối của cửa sổ input. Giá trị giờ này được nội suy từ giờ 22:00 cùng ngày và **00:00 ngày 10/12/2010**, tức là dùng giá trị cần dự báo (rò rỉ dữ liệu).
  - **Quy tắc dựa vào cột `imputed`:** với mỗi giờ `t` có `imputed = 1`, gọi `a` là giờ đầu tiên sau `t` có `imputed` khác 1, tức là giờ bên phải được dùng để nội suy. Loại ngày D nếu cửa sổ input chứa `t` và **`t` < 00:00 ngày D ≤ `a`**. Quy tắc này đúng cả khi đoạn thiếu dài hơn 1 giờ. Ngày bị loại được phát hiện tự động, không hard-code.
  - Vẫn giữ giá trị nội suy. Các ngày D từ 11/12/2010 không bị loại, vì khi đó 00:00 ngày 10/12/2010 đã là quá khứ.
  - Đây là mẫu thứ 13 bị loại khỏi train, ngoài 12 ngày D của Sandy. Áp dụng cho cả A, B, C và baseline.
- **Ngày D hợp lệ** khi có đủ cửa sổ input (từ 00:00 ngày D−7 đến 23:00 ngày D−1) và đủ 24 giờ của ngày D. Danh sách ngày lấy từ `get_target_days` trong `src/make_samples.py`.
- **Số ngày D của từng tập:**

  | Tập | Ban đầu | Bị loại | Còn lại |
  |---|---|---|---|
  | Train (từ 08/01/2002) | 5.106 | 13 (12 ngày Sandy, 1 ngày rò rỉ qua nội suy) | **5.093** |
  | Val | 366 | 0 | **366** |
  | Test | 579 | 0 | **579** |

  Các ngày 01–07/01/2002 nằm trước ngày train đầu tiên nên không tính là bị loại.
- Các mốc split và mốc Sandy đặt trong `config/`, không hard-code trong notebook.

### 4.3 Thông tin đầu vào [ĐÃ CHỐT]

- Cửa sổ quá khứ: 168 giờ, kết thúc lúc 23:00 ngày D−1.
- Lịch: lấy từ module `calendar_features` (code chung). Module xuất **18 cột**, gồm dạng thô, dạng sin/cos và các cột ngày đặc biệt:

| Dạng | Cột |
|---|---|
| Thô | `hour`, `dayofweek`, `month`, `dayofyear`, `is_weekend`, `is_holiday` |
| Sin/cos | `hour_sin`, `hour_cos` (chu kỳ 24) · `dow_sin`, `dow_cos` (chu kỳ 7) · `doy_sin`, `doy_cos` (chu kỳ 365,25) |
| Ngày đặc biệt (`CAL_FLAG_COLS`) | `is_prev_holiday`, `is_after_thanksgiving`, `is_dec24`, `is_dec26_31`, `is_major_holiday`, `n_holidays_prev7` (định nghĩa ở cuối phần lịch của mục này) |

- **Quy tắc: model được chọn cột theo tên trong config, không được tự biến đổi feature lịch.** XGBoost dùng dạng thô. LSTM dùng sin/cos cộng các cờ `is_weekend`, `is_holiday`. 6 cột ngày đặc biệt **không nằm trong** `XGB_CAL_COLS` và `LSTM_CAL_COLS`, chỉ được dùng theo quy định ở phần dưới. Luôn chọn cột theo tên, không lấy toàn bộ cột của module. Cột `imputed` (mục 4.1) không phải feature.
- **`is_holiday` = 1 nếu ngày đó là ngày lễ thật HOẶC ngày nghỉ bù** (quy tắc mới, chốt ngày 30/11/2026), tính theo ngày của nhãn đã trừ 1 giờ.
  - **Nguồn:** chỉ dùng `pandas.tseries.holiday.USFederalHolidayCalendar`. Ngày nghỉ bù lấy trực tiếp từ lịch này. Ngày lễ thật lấy từ cùng các quy tắc của lịch, nhưng bỏ phần dời sang ngày nghỉ bù (`observance`). Không dùng thư viện `holidays`.
  - **Lý do:** khi ngày lễ rơi vào cuối tuần, lịch gốc chỉ trả về ngày nghỉ bù, nên ngày lễ thật lại có `is_holiday = 0`. Ví dụ, 25/12/2016 là Chủ nhật nên lịch chỉ trả về 26/12/2016. Tải có thể khác ngày thường ở cả hai ngày, nên cả hai đều được đánh dấu.
  - **Đã kiểm tra trên train** (notebook 01, mục 4.1; so với ngày nền cùng thứ trong ±3 tuần). Kết quả phù hợp, **giữ nguyên quy tắc**:
    - Lễ thật vào cuối tuần thấp hơn 7,2% (CI 95%: −10,9% đến −3,3%, n = 15).
    - Ngày nghỉ bù thấp hơn 7,5% (CI 95%: −10,5% đến −4,0%, n = 15). Nếu bỏ dịp Giáng sinh và Năm mới thì chỉ còn n = 7 và CI chứa 0, nên chỉ mô tả.
    - Khi xét riêng từng loại lễ, chưa đủ bằng chứng cho Martin Luther King, Ngày Washington, Chiến sĩ trận vong và Columbus. Điều này không có nghĩa các ngày đó không có ảnh hưởng.
  - **18 trường hợp ngày lễ thật khác ngày nghỉ bù trong dữ liệu** (train 15, val 1, test 2). Ở mỗi trường hợp, cả hai ngày đều có `is_holiday = 1`:

    | Ngày lễ | Ngày thật → ngày nghỉ bù |
    |---|---|
    | Năm mới (4) | 01/01/2005 → 31/12/2004 · 01/01/2006 → 02/01/2006 · 01/01/2011 → 31/12/2010 · 01/01/2012 → 02/01/2012 |
    | Năm mới, test (1) | 01/01/2017 → 02/01/2017 |
    | Quốc khánh (4) | 04/07/2004 → 05/07/2004 · 04/07/2009 → 03/07/2009 · 04/07/2010 → 05/07/2010 · 04/07/2015 → 03/07/2015 |
    | Cựu chiến binh (3) | 11/11/2006 → 10/11/2006 · 11/11/2007 → 12/11/2007 · 11/11/2012 → 12/11/2012 |
    | Cựu chiến binh, test (1) | 11/11/2017 → 10/11/2017 |
    | Giáng sinh (4) | 25/12/2004 → 24/12/2004 · 25/12/2005 → 26/12/2005 · 25/12/2010 → 24/12/2010 · 25/12/2011 → 26/12/2011 |
    | Giáng sinh, val (1) | 25/12/2016 → 26/12/2016 |

    Năm 2018 còn 11/11/2018 → 12/11/2018, nhưng nằm sau mốc cuối của dữ liệu. Các ngày lễ khác trong giai đoạn này không có nghỉ bù.
- **6 cột ngày đặc biệt** (chốt ngày 30/11/2026, **đã cài đặt** trong `calendar_features` ở bước 5). Bằng chứng trên train: notebook 01, mục 1.5, 2.4 và 5.1.

  | Cột (`CAL_FLAG_COLS`) | Định nghĩa, tính theo ngày D của nhãn |
  |---|---|
  | `is_prev_holiday` | `is_holiday` của D−1, **bật bất kể D có là lễ hay không** |
  | `is_after_thanksgiving` | 1 nếu D−1 là Lễ Tạ ơn |
  | `is_dec24` | 1 nếu D là 24/12, kể cả khi đó là ngày nghỉ bù |
  | `is_dec26_31` | 1 nếu D thuộc 26–31/12, kể cả khi đó là ngày nghỉ bù |
  | `is_major_holiday` | 1 nếu D là **ngày lễ thật** của Năm mới, Lễ Tạ ơn hoặc Giáng sinh, không tính ngày nghỉ bù |
  | `n_holidays_prev7` | Số ngày có `is_holiday = 1` trong D−7…D−1, không tính D. **Giữ số nguyên, không scale.** Trong train và val, giá trị từ 0 đến 2 (đếm theo lịch) |

  - Cả 6 cột chỉ cần lịch của ngày D và các ngày trước đó. **Không thêm hai cờ cần lịch D+1** ("ngày mai là lễ", "ngày kẹp"), vì chưa đủ bằng chứng sau khi tách các ngày đặc biệt khác.
  - **Đây là cột chung.** A thử cả 6 cột trong ablation (mục 4.5). C được quyền dùng qua `X_day`, không bắt buộc. B dùng cột nào là theo C (mục 5, phần B). **Không model nào tự tạo cờ riêng.**
  - **Khác với notebook 01:** khi đếm, notebook chỉ bật "hôm qua là lễ" nếu D không phải lễ (train 139 ngày, val 10 ngày). Theo định nghĩa chính thức ở trên, con số là 154 và 11 ngày. Phần đo sai số của `lag_24` trong notebook vẫn chỉ xét ngày D không phải lễ.
  - **Giá trị của mỗi nhãn không phụ thuộc vào phạm vi của index**, kể cả ngày đầu và ngày cuối. Module tra ngày lễ từ 7 ngày trước ngày đầu của index (`HOLIDAY_LOOKBACK_DAYS`), và có test cho việc này.
  - **Vì sao `is_major_holiday` chỉ tính ngày lễ thật** (chốt ngày 30/11/2026):
    - **Chọn định nghĩa đơn giản.**
    - **Dữ liệu về ngày nghỉ bù của lễ lớn quá ít để kết luận:** Giáng sinh và Năm mới mỗi loại chỉ có 4 ngày trong train, Lễ Tạ ơn không có nghỉ bù.
    - **Nghỉ bù của Giáng sinh** (24/12 hoặc 26/12) đã có `is_dec24` hoặc `is_dec26_31`. Mọi ngày nghỉ bù vẫn có `is_holiday = 1`.
    - *Lưu ý:* theo notebook 01 (train), e(d) trung bình của ngày nghỉ bù là −9,3% với Giáng sinh và −11,5% với Năm mới. Mỗi loại chỉ có 4 ngày nên **chỉ mô tả**. Không dùng các số này để kết luận ngày nghỉ bù của lễ lớn khác hay giống ngày lễ thật.
    - Việc chọn ba lễ này để gộp dựa trên kết quả train.
  - **Lễ Tạ ơn** được tra theo đúng quy tắc của lễ này trong `USFederalHolidayCalendar`, không suy từ "thứ Sáu sau một ngày lễ". Cách suy đó nhầm 12/11/2004 và 12/11/2010 (sau lễ Cựu chiến binh). Nếu pandas không có tên lễ ghi trong config thì code báo lỗi.
- Chưa dùng biến ngoài như nhiệt độ. Nếu thêm sau thì thêm cho cả 2 model.
- **Quy tắc công bằng:** mọi feature của XGBoost phải tính được từ cửa sổ 168 giờ và thông tin lịch. Cụ thể:
  - Không dùng `lag_364`.
  - **Mọi feature chỉ được dùng tải đến hết 23:00 ngày D−1 (thời điểm dự báo).**
    - *Ghi chú (01/12/2026):* đây là làm rõ cách diễn đạt, không đổi nội dung đã chốt. Test chống rò rỉ của A kiểm tra đúng nguyên tắc này: đổi mọi giá trị tải từ 00:00 ngày D trở đi thì không feature nào được thay đổi (`tests/test_xgboost_features.py`).
  - Rolling và các thống kê chỉ tính đến hết ngày D−1.

### 4.4 Đánh giá (code chung)

- Metric tính trên MW (LSTM phải inverse-transform trước): **MAPE** (chính), MAE, RMSE.
- **Metric không tính các giờ có `imputed` khác 0**, vì đó không phải số đo gốc của một giờ. File dự báo vẫn phải có đủ các giờ này; hàm evaluate sẽ bỏ chúng khi tính. Theo nhãn đã trừ 1 giờ, các giờ này là:
  - **Val (2 giờ):** 13/03/2016 02:00 (nội suy), 06/11/2016 01:00 (gộp trung bình).
  - **Test (3 giờ):** 12/03/2017 02:00 và 11/03/2018 02:00 (nội suy), 05/11/2017 01:00 (gộp trung bình).
- **File dự báo:** `predictions/<model>_<split>[_seed<k>].csv`, ví dụ `naive_val.csv`, `lstm_test_seed42.csv`.
  - `<model>` là một trong `naive`, `xgb` (A), `xgb-raw` (B), `lstm` (C). `<split>` là `val` hoặc `test`.
  - **A, B và C luôn có `_seed<k>`**, kể cả khi chỉ chạy 1 seed (ví dụ `xgb_val_seed42.csv`, `xgb-raw_val_seed42.csv`). Naive không có.
  - Gồm các cột `datetime, y_true, y_pred` (MW), có đủ 24 giờ của mọi ngày trong tập. Mọi model tạo bảng này bằng `to_predictions`, rồi ghi bằng `save_predictions`.
- **`check_predictions` báo lỗi khi:** sai cột; nhãn thời gian bị trùng, thiếu hoặc thừa; có NaN hoặc vô cực; `y_true` khác file sạch; có `y_pred` ngoài khoảng **5.000–100.000 MW**. Khoảng này dùng để bắt lỗi quên inverse-transform. Khoảng được chọn dựa trên train (14.544–62.009 MW), không dựa vào test. Nó không bắt được lỗi dùng sai scaler nếu kết quả vẫn nằm trong khoảng.
- Công thức: MAPE = mean(|y − ŷ| / y) × 100. Metric của mỗi nhóm tính trên tất cả các giờ của nhóm, không lấy trung bình metric của từng ngày.
- Hàm `evaluate` chung kiểm tra bảng dự báo bằng `check_predictions`, rồi trả về:
  - Metric tổng trên cả tập được đánh giá (`overall`).
  - **Metric riêng năm 2017** (chỉ với test). Trong báo cáo dùng MAPE. Năm này đủ 12 tháng nên không bị lệch mùa. Tập test 19 tháng có tháng 1–7 xuất hiện 2 lần, nên MAPE tổng bị lệch về nửa đầu năm.
  - Metric theo giờ trong ngày (0–23, theo nhãn đã trừ 1 giờ).
  - Metric theo mùa, gom theo **tháng, không theo năm**: DJF = {12, 1, 2}, MAM = {3, 4, 5}, JJA = {6, 7, 8}, SON = {9, 10, 11}.
  - Metric trên ngày lễ và ngày thường.
  - **Metric trên ngày đặc biệt** (`group = special_days`, `value = holiday_or_flag`): các ngày là lễ (`is_holiday = 1`) **hoặc** có ít nhất 1 trong 5 cờ ngày đặc biệt bật. 5 cờ này là 6 cột ở mục 4.3 trừ `n_holidays_prev7`. Danh sách cột dùng để chọn ngày là `SPECIAL_DAY_COLS` trong config. Trong val có **26 ngày** (624 giờ). Nhóm này dùng cho luật giữ nhóm cờ ở mục 4.5, không thay nhóm ngày lễ và ngày thường.
  - Metric trên **ngày cao điểm**, tức 5% *số ngày* có tải đỉnh ngày cao nhất trong tập đánh giá.
    - Tải đỉnh ngày là max của `y_true` trên các giờ có `imputed = 0`.
    - **Quy tắc làm tròn:** chọn `ceil(5% × số ngày)`, tức 19 ngày với val và 29 ngày với test. Nếu tải đỉnh bằng nhau thì chọn ngày sớm hơn.
    - Metric tính trên cả 24 giờ của các ngày đó, trừ các giờ có `imputed` khác 0.
- Baseline seasonal naive (ŷ = tải cùng giờ 7 ngày trước) do code chung tạo.

### 4.5 Quy ước thực nghiệm [ĐÃ CHỐT]

- Chỉ tune trên validation. Không xem kết quả test cho đến khi chốt model.
- Không retrain trên train+val. Model cuối là model train trên train, **early stopping trên val**. Áp dụng cho cả XGBoost và LSTM.
- **Chọn cấu hình** theo `overall` MAPE trên val (không tính các giờ có `imputed` khác 0). **Early stopping** dùng loss của model trên val.
- **Giờ có `imputed` khác 0** được dùng đầy đủ khi train và early stopping, chỉ bị loại khi báo cáo metric. Áp dụng cho cả hai model.
- **Chặn test:** chỉ tính metric trên test qua `evaluate`, không tự tính bằng cách khác. `evaluate` báo lỗi trước khi tính metric trên test, trừ khi đủ hai điều kiện:
  1. Khi gọi hàm, truyền `allow_test=True` và `model`.
  2. `FINAL_MODELS` trong config đã có cấu hình của **cả `xgb` và `lstm`** (`TEST_GATE_MODELS`), tức là đã chốt A và C. `naive` không có gì để tune nên không cần chốt. Model không thuộc `TEST_GATE_MODELS` (ví dụ `xgb-raw`) chỉ được tính metric trên test khi chính nó cũng có trong `FINAL_MODELS`.

  Chốt model nào thì ghi cấu hình vào `FINAL_MODELS` và commit, để git lưu thời điểm chốt. **Chỉ Thanh Tùng sửa `FINAL_MODELS`**; Hồng Bảo gửi cấu hình cuối của C cho Thanh Tùng để thêm vào. Không đổi cấu hình sau khi đã xem test. Cơ chế này chỉ ngăn nhầm lẫn, không ngăn được việc cố tình tự tính.
  - **Đổi ngày 05/12/2026 (bản 25):** bỏ `xgb-raw` khỏi điều kiện 2 (trước đó cần cả `xgb`, `xgb-raw` và `lstm`). Lý do: “Thanh Tùng quyết định giới hạn so sánh cuối ở hai mô hình A và C. B đã chạy tune 16 cấu hình trên val và dừng, không chạy final.” Chi tiết ở đầu mục 5B.
  - **Ngoại lệ ngày 03/12/2026:** Thanh Tùng cho phép xem metric test của A. A đã chốt từ 01/12/2026 (`FINAL_MODELS["xgb"]`, #19) và không đổi sau đó. C tune ngày 03/12/2026, chọn cấu hình theo val. Đánh giá test chính thức vẫn đi qua cổng test như bình thường. Script trong `.scratch/` cũng tính metric test của seasonal naive.
- **Loss là một cấu hình được tune trên val**, cho cả hai model. XGBoost chọn giữa `reg:squarederror` và `reg:absoluteerror`, LSTM chọn giữa MSE và MAE. Ghi rõ lựa chọn cuối.
- **Ngân sách cũ: 20 cấu hình cho mỗi model (A, B, C)** (chốt ngày 30/11/2026; **đã được thay bằng luật số cấu hình mới ở dưới**, bản 24).
  - **Ngoại lệ cho C** (ngày 03/12/2026, Thanh Tùng đồng ý): C được tối đa **36 cấu hình** (quét đủ `units` {32, 64, 128} × `dense_units` {0, 64} × loss {MAE, MSE} × `learning_rate` {2e-3, 1e-3, 5e-4}). Khi đó mức tối đa của A và B vẫn là 20; mức này đã được thay bằng luật số cấu hình mới ở dưới (bản 24). Vì C được thử nhiều cấu hình hơn A trên cùng tập val, **báo cáo phải nêu rõ** điều này khi so A và C.
  - **Tính cả** ablation feature (gồm cấu hình mốc), tune tham số và loss. Mỗi bộ feature, bộ cột lịch hoặc cách biến đổi target khác nhau là một cấu hình, và phải có trong cột `config`.
  - Đếm theo cấu hình, không đếm theo số lần train. Chạy lại cùng một cấu hình với seed khác thì không tính thêm.
  - Ghi dải tham số đã thử và **số cấu hình đã thử** cho A, B và C.
- **Luật số cấu hình mới** (chốt ngày 05/12/2026, bản 24). Luật này **thay mức tối đa 20 cấu hình ở trên** và áp dụng cho cả A, B và C:
  - **Không còn mức tối đa chung.** Trước khi chạy cấu hình đầu tiên, mỗi model khai báo trong mục 5 **không gian tìm kiếm, thứ tự chạy và số cấu hình dự kiến**, rồi commit. Muốn chạy thêm cấu hình ngoài khai báo thì phải sửa khai báo và commit **trước khi chạy**, kèm lý do.
  - **Ghi lại mọi lần chạy trên val, kể cả chạy thử**, bằng `log_result` (mỗi seed một dòng). Lần chạy nào có tính metric trên val cũng là tune, dù có dùng kết quả hay không. Test tự động (pytest) chỉ train trên dữ liệu giả nên không tính. Lần train lại một cấu hình đã ghi để kiểm tra (ví dụ `refit` ở mục 5A) không phải cấu hình mới và không thêm dòng.
  - Cách đếm giữ như trên: mỗi bộ feature, bộ cột lịch, cách biến đổi target hoặc bộ tham số khác nhau là một cấu hình. Chạy lại cùng cấu hình với seed khác thì không tính thêm.
  - **Báo cáo nêu số cấu hình đã thử của A và C** (báo cáo không nhắc B, bản 25), kèm số seed của cấu hình cuối. Model được thử nhiều cấu hình hơn trên cùng tập val thì MAPE trên val dễ lạc quan hơn (mục 8).
  - **A đã dùng 20/20 cấu hình theo luật cũ** và không chạy thêm. B đã chạy đủ 16/16 cấu hình khai báo ở mục 5B rồi dừng, không đưa vào so sánh cuối (bản 25). C đã chạy 36 cấu hình: `results/lstm.csv` có 36 cấu hình với seed 42 và 3 cấu hình chạy thêm seed 43, 44 (đối chiếu sau khi gộp `lstm`, pull request #4).
  - **Với C, luật áp dụng hồi tố.** C đã chạy 36 cấu hình ngày 03/12/2026 (theo cột `run_time` của `results/lstm.csv`: 22:49–23:22 giờ Việt Nam), khi mức tối đa còn là 20. Bản 23 ghi việc này là ngoại lệ của C (bullet "Ngoại lệ cho C" ở trên). Luật ngày 05/12/2026 hợp thức hóa việc này. Không gian tune của C đã được khai báo trong docs ở commit `80f9450` (03/12/2026 21:55 giờ Việt Nam), trước lần chạy đầu (22:49), nhưng lúc đó commit chưa được push. Đã đối chiếu sau khi gộp `lstm`.
- **Phân bổ 20 cấu hình của A** (theo luật ngân sách cũ; chốt ngày 01/12/2026, trước khi chạy cấu hình đầu tiên):

  | Cấu hình | Nội dung |
  |---|---|
  | #1 | Mốc 5A, target `y` |
  | #2–5 | Bốn bước ablation cộng dồn ở dưới |
  | #6–7 | Tối đa 2 **thay đổi feature do quan sát**, chọn trong danh sách 3 ứng viên cố định (xem dưới) |
  | #8 | Cấu hình đang giữ, chỉ đổi loss thành `reg:absoluteerror` |
  | #9–20 | Tune 6 bộ tham số × 2 loss, danh sách khai báo trước (mục 5A) |

  Số thứ tự trên ứng với trường hợp dùng cả #6 và #7. Nếu không dùng hết thì các cấu hình sau được dồn lên, và **số cấu hình còn dư chuyển sang tune** (cách dùng ở mục 5A). Tổng luôn là 20.
- **Ablation của A làm cộng dồn** (chốt ngày 30/11/2026), bắt đầu từ bộ khởi điểm 5A và theo thứ tự dưới đây. Mỗi bước chỉ thử một thay đổi, so với **cấu hình đang giữ** sau bước trước. Nếu đạt thì giữ thay đổi đó rồi mới sang bước tiếp theo, nếu không thì bỏ. Bước 2 dùng luật riêng ở dưới. Các bước khác theo **ngưỡng 0,05 điểm phần trăm** của `overall` MAPE trên val (chốt ngày 30/11/2026, trước khi chạy ablation):
  - **Thêm feature hoặc đổi target** (bước 1 và 3): giữ nếu MAPE **giảm ít nhất 0,05** điểm phần trăm.
  - **Bỏ feature** (bước 4): giữ việc bỏ nếu MAPE **không tăng quá 0,05** điểm phần trăm.
  - So bằng số chưa làm tròn. Ví dụ, từ 5,00% xuống 4,95% là giảm đúng 0,05 điểm phần trăm nên đạt.
  - **Khi so ngưỡng 0,05 trong code, dùng sai số 1e-9** (điểm phần trăm) để sai số số thực không làm đổi kết quả tại đúng ngưỡng. Thêm feature hoặc đổi target: giữ nếu `MAPE_cũ − MAPE_mới ≥ 0,05 − 1e-9`. Bỏ feature: giữ việc bỏ nếu `MAPE_mới − MAPE_cũ ≤ 0,05 + 1e-9`.
  - Ablation và các thay đổi do quan sát (#6–7) quyết định **bộ feature và target của A**. Khi chọn cấu hình cuối theo `overall` MAPE, chỉ xét các cấu hình dùng đúng bộ đã giữ.
  - **Giới hạn:** ablation chạy với **bộ tham số cố định ở mục 5A** (không phải toàn bộ giá trị mặc định của thư viện), nên một feature bị loại vẫn có thể có ích với bộ tham số khác. Phải nêu giới hạn này khi phân tích kết quả.

  Thứ tự các bước:
  1. Đổi target thành `y / M(1)`, với `M(1)` là mean của ngày D−1.
  2. Thêm nhóm 6 cột ngày đặc biệt (`CAL_FLAG_COLS`, mục 4.3).
  3. Thêm nhóm xu hướng: `trend_d1_vs_prev6` (mean ngày D−1 / trung bình mean các ngày D−2…D−7) và `diff_24_168` (`lag_24` − `lag_168`).
  4. Bỏ `lag_168`. **Chỉ bỏ cột `lag_168`**, vẫn giữ `diff_24_168` nếu nhóm xu hướng được giữ. Khi đó thông tin của `lag_168` vẫn còn, vì `lag_168 = lag_24 − diff_24_168`; `same_hour_mean_7d` cũng chứa một phần. Vì vậy không kết luận rằng "tải tuần trước không có ích" từ bước này.

  **Bỏ nhóm EWMA** khỏi ablation, vì half-life tốt nhất của cả hai loại đều nằm ở biên dưới của danh sách đã thử, và các feature này trùng nhiều thông tin với feature đã có. Theo |r| sau lịch, `ewma_same_hour` – `lag_24` là 0,933, `ewma_168h` – `last_23h` là 0,928 và `ewma_168h` – `mean_d1` là 0,992 (notebook 01, mục 2.1 và 2.2). Các ứng viên khác của notebook 01 không nằm trong thứ tự này.
- **Thay đổi feature do quan sát trên val (#6–7 của A)** (chốt ngày 01/12/2026, danh sách ứng viên được chốt **trước khi chạy #1**):
  - **Danh sách cố định gồm đúng 3 ứng viên.** Mỗi ứng viên là một thay đổi (chỉ thêm feature) và chỉ dùng `X_raw`. Định nghĩa đầy đủ ở mục 5A. Có test cho hai trường hợp biên h = 0 và h = 23 của ứng viên 1.

    | Ứng viên | Feature | Nội dung |
    |---|---|---|
    | 1 | `load_d1_h_minus1` và `load_d1_h_plus1`, **luôn đi chung** | Tải giờ h−1 và giờ h+1 của ngày D−1. Với h = 0, giờ h−1 là 23:00 ngày D−2. Với h = 23, giờ h+1 là **NaN** vì thuộc ngày D |
    | 2 | `peak_hour_d1` | Giờ có tải cao nhất trong ngày D−1 (0–23) |
    | 3 | `range_d1` | `max_d1` − `min_d1` |

  - **Các bước:**
    1. Sau #5, tạo bảng sai số trên val của cấu hình đang giữ từ `evaluate`, gồm các nhóm: theo giờ, theo mùa, `special_days`, ngày cao điểm (kèm dòng `overall` để so). Bảng được lưu vào `results/xgb_val_errors.csv`.
    2. Dựa vào bảng này, Thanh Tùng chọn **tối đa 2 thay đổi trong danh sách trên**. **Không thêm ứng viên ngoài danh sách**, không bỏ feature, không tách ứng viên 1 và không gộp các ứng viên vào một thay đổi. Script kiểm tra các điều này.
    3. Khai báo cả danh sách (gồm cả trường hợp không dùng) và **lý do** trong `OBSERVED_CHANGES` rồi commit. Script ghi danh sách và lý do vào `results/xgb_runs.csv` **trước khi chạy**. Khi đã ghi thì không đổi danh sách nữa.
    4. Chạy cộng dồn theo thứ tự đã khai báo. Giữ thay đổi nếu `overall` MAPE trên val **giảm ít nhất 0,05** điểm phần trăm, như bước 1 và 3 của ablation.
  - **Ứng viên không dùng ở #6–7** chỉ được thử **sau khi đã chốt A**, và phải ghi rõ là **ngoài kế hoạch** (mục 9).
  - **Giới hạn:** danh sách được chốt trước, nhưng việc chọn ứng viên dựa trên sai số trên val, nên MAPE trên val dễ lạc quan hơn so với các bước đã định trước. Phải nêu rõ điều này trong báo cáo.
- **Luật giữ nhóm 6 cột ngày đặc biệt trong ablation của A** (đặt trước khi chạy, không đổi sau khi xem kết quả):
  - Thử **cả 6 cột cùng lúc**. So cấu hình đang giữ sau bước 1 với chính cấu hình đó khi thêm 6 cột.
  - **Giữ cả nhóm** nếu đạt **cả hai** điều kiện trên val, nếu không thì bỏ cả nhóm:
    1. `overall` MAPE không tăng.
    2. **MAPE của nhóm ngày đặc biệt (`special_days`) giảm.** Nhóm này gồm các ngày là lễ **hoặc** có ít nhất 1 trong 5 cờ bật (mục 4.4).
  - **Lý do đổi điều kiện 2** (bản 11 dùng nhóm ngày lễ): trong val, 5 cờ bật trong 19 ngày nhưng chỉ 4 ngày là lễ, nên nhóm ngày lễ (11 ngày) bỏ sót phần lớn các ngày mà cờ tác động. Luật được đổi **trước khi chạy ablation**, chỉ dựa vào số ngày đếm theo lịch. Khi đó chưa có kết quả nào của A, B, C.
  - Ngưỡng 0,05 điểm phần trăm ở trên **không áp dụng** cho nhóm này.
  - Luật này bổ sung cho quy tắc chọn cấu hình theo `overall` MAPE ở trên. Nếu nhóm bị bỏ thì không chọn cấu hình có nhóm này làm cấu hình cuối của A.
- **Seed:**
  - Khi tune: mỗi cấu hình chạy **1 seed (42)**.
  - Nếu 2–3 cấu hình tốt nhất có MAPE trên val sát nhau, chạy lại riêng các cấu hình đó với 3 seed (42, 43, 44), rồi chọn theo MAPE trung bình.
  - **"Sát nhau", áp dụng cho A, B và C** (chốt ngày 01/12/2026; thêm B ngày 05/12/2026): `overall` MAPE trên val (seed 42) cách cấu hình tốt nhất **không quá 0,05 điểm phần trăm**. Trong code, so với sai số 1e-9: `MAPE − MAPE_tốt_nhất ≤ 0,05 + 1e-9`. Lấy **tối đa 3 cấu hình**, tính cả cấu hình tốt nhất. Nếu chỉ có cấu hình tốt nhất thì chọn luôn cấu hình đó.
  - Với A và B, cấu hình có `subsample = colsample_bytree = 1` không chạy thêm seed mà dùng kết quả của seed 42, vì seed không làm đổi kết quả. Nếu MAPE dùng để so bằng hệt nhau thì chọn cấu hình được thử trước.
  - Cấu hình cuối: LSTM chạy **3 seed (42, 43, 44)**, báo cáo mean ± std.
  - **Dự báo test của C** (khai báo trước khi mở test, 06/12/2026, bản 26): C dự báo test bằng **trọng số đã lưu của 3 seed** (`model_seed<k>.keras` của cấu hình cuối), **không train lại**. Điểm này khác A: A không lưu file model nên train lại cấu hình cuối. Báo metric của từng seed và mean ± std qua 3 seed. **Không lấy trung bình dự báo của các seed.** Trước khi dự báo test, trọng số nạp lại phải cho dự báo val khớp file dự báo val đã lưu (lệch tối đa 0,01 MW).
  - **Chạy test chính thức** (bản 27, 06/12/2026). Chỉ chạy sau khi `FINAL_MODELS` có cả `xgb` và `lstm`, code đã commit, và chạy qua đúng các lệnh sau:
    - A: `python entrypoint/run_xgboost.py test` (môi trường có `requirements-xgb.txt`). Cấu hình lấy từ `FINAL_MODELS["xgb"]` và phải khớp dòng `final` trong `results/xgb_runs.csv`. Với từng seed: train lại trên train, early stopping trên val, phải cùng `best_iteration` và dự báo val lệch tối đa 0,01 MW so với `predictions/xgb_val_seed<k>.csv`. Chỉ khi mọi seed đạt mới tạo cửa sổ test.
    - C: `python entrypoint/run_lstm_final.py test` (môi trường có `requirements-lstm.txt`). `FINAL_MODELS["lstm"]` phải giống `best/config.json`. Lệnh `check` phải đạt trước, rồi mới tạo cửa sổ test. **Không train lại, dự báo test chạy trên CPU với trọng số đã lưu.** Vì vậy dòng kết quả có test của C chép `train_seconds` và `hardware` từ dòng tune của cùng seed. Các cột val của dòng này tính trên dự báo val của model nạp lại (khớp file đã lưu trong 0,01 MW).
    - Naive: `python entrypoint/run_baseline.py --log`. Ghi 1 dòng có cả val và test vào `results/naive.csv`, tính trên file dự báo đã lưu. Naive không tune nên `config = {}`, `loss` và `seed` để trống, `n_configs = 0`.
    - `n_configs` của A và C là số cấu hình khác nhau trong `results/<model>.csv` (A 20, C 36).
    - Mỗi lệnh ghi: `predictions/<model>_test[_seed<k>].csv` (naive đã có file này từ trước), 1 dòng `log_result` có cột test cho mỗi seed, và `results/<model>_test_metrics.csv` (bảng metric đầy đủ của `evaluate` trên test: overall, năm 2017, giờ, mùa, `special_days`, `peak_days`, mỗi seed một khối). Chỉ ghi khi mọi seed đã tính xong.
    - **Chặn chạy lần hai:** `require_first_test_run(model, n_seeds)` trong `src/evaluate.py` báo lỗi nếu `results/<model>.csv` đã có dòng có `test_mape`. Với A và C còn báo lỗi nếu đã có `predictions/<model>_test*.csv` hoặc `results/<model>_test_metrics.csv`; naive chỉ kiểm tra theo `results`. Muốn chạy lại thì sửa docs, thêm lý do vào `TEST_RERUN_REASONS` trong `config/settings.py` (giống `RERUN_REASONS`) và commit trước. Mỗi lý do cho phép thêm đúng một lần chạy.
    - Test chỉ dùng để báo kết quả. Không chọn lại cấu hình, seed hay feature theo test.
  - XGBoost (A và B) chạy 1 seed (42) nếu `subsample = colsample_bytree = 1`. Nếu dùng subsampling thì áp dụng quy tắc giống LSTM. Nếu cấu hình cuối chỉ có 1 seed thì không có ± std, và báo cáo phải ghi rõ điều này.
- `requirements.txt` chung, cố định phiên bản. **xgboost không nằm trong file này.** Chỉ ai làm A hoặc B mới cần cài `requirements-xgb.txt` (gồm `requirements.txt` và `xgboost==3.2.0`). TensorFlow, Keras và scikit-learn cũng không nằm trong `requirements.txt`: chỉ ai làm C hoặc chạy `entrypoint/run_lstm_final.py` mới cần cài `requirements-lstm.txt` (gồm `requirements.txt`, `tensorflow==2.21.0`, `keras==3.13.2` và `scikit-learn==1.7.2`; TensorFlow và Keras đúng phiên bản lúc train C). Đường dẫn dữ liệu đặt trong `config/` để chạy được cả local lẫn Kaggle.
- **Ghi kết quả:** mỗi model một file `results/<model>.csv`, dùng `log_result`. Không dùng một file chung, để tránh conflict khi gộp nhánh.
  - Mọi file có cùng các cột (`RESULT_COLS` trong config): thời điểm chạy (UTC), git commit, model, config, loss, seed, số cấu hình đã thử, MAPE/MAE/RMSE trên val và test, MAPE năm 2017, thời gian train (giây), phần cứng.
  - **Cột `config`** gồm mọi tham số đã tune, **kể cả `loss`**, và không gồm seed. Cấu hình trong `FINAL_MODELS` cũng ghi như vậy, nên khi so cấu hình đã chốt thì so được cả loss. `log_result` báo lỗi nếu `loss` trong `config` khác tham số `loss`.
  - **Chỉ thêm dòng, không sửa dòng cũ.** Mỗi seed một dòng. Khi tune thì để trống các cột test. Sau khi mở test, thêm dòng mới có cả val và test; cấu hình phải giống hệt `FINAL_MODELS`.
  - Git commit có thêm `-dirty` nếu còn thay đổi chưa commit (không tính `results/` và `predictions/`). Nếu không đọc được git (ví dụ trên Kaggle), đặt biến môi trường `PJME_GIT_COMMIT`. Nếu không đặt, hàm ghi `unknown` và cảnh báo.
  - Khi làm báo cáo, gộp các file bằng `load_all_results`. Mean ± std của các seed tính ở bước này.
  - Naive chỉ được ghi sau khi mở test, khi đã có metric cả val và test.

## 5. Mô hình

| Mã | Mô hình | Input | Vai trò |
|---|---|---|---|
| Baseline | Seasonal naive | Tải tuần trước | Mốc tham chiếu (bắt buộc) |
| A | XGBoost + feature | Feature tự thiết kế: bắt đầu từ bộ 5A, chốt bằng ablation trên val | Mô hình chính 1 |
| C | LSTM | Chuỗi 168 giờ + lịch | Mô hình chính 2 |
| B | XGBoost-raw | 168 giá trị tải thô + các cột lịch mà cấu hình cuối của C dùng, ở **dạng thô** + 7 cờ `is_holiday` của các ngày D−1 đến D−7, không có feature tự thiết kế | Ablation, làm sau khi chốt C |

### A. XGBoost (bộ feature khởi điểm)

- 1 model chung. Mỗi dòng dữ liệu là 1 giờ (D, h) cần dự báo.
- **Các feature dưới đây là bộ khởi điểm (cấu hình mốc), chưa phải bộ cuối.** Bộ feature cuối được chốt bằng **ablation trên val**, theo thứ tự và ngân sách ở mục 4.5.
- Feature khởi điểm:
  - `lag_24`, `lag_48`, `lag_168`, tính theo giờ đích.
  - Trung bình cùng giờ trong 7 ngày qua.
  - Mean, max, min của ngày D−1.
  - Tải lúc 23:00 ngày D−1.
  - Lịch dạng thô của giờ đích (6 cột thô hiện có của `calendar_features`).
- **Nếu dùng biến đổi target** (ví dụ `y / M(1)`), phải **đổi dự báo về MW trước khi tạo file dự báo và tính metric**. Loss giữa các cách biến đổi không so trực tiếp được, nên chỉ so bằng MAPE trên MW.
- Early stopping trên val. Loss và seed theo mục 4.5.
- Bộ feature là tham số cấu hình. B dùng lại phần train, ghi kết quả và chọn cấu hình cuối của A, nhưng có module feature và config riêng (mục 5B).

#### Đặc tả model A (chốt ngày 01/12/2026, trước khi chạy cấu hình đầu tiên)

Các giá trị trong phần này nằm trong `config/xgb_settings.py`. File này tách khỏi `settings.py` nên không ảnh hưởng đến C.

**Dạng dữ liệu.** Mẫu lấy từ `get_target_days` và `make_windows`, **chỉ cho train và val**. Dòng `24·i + h` là giờ `h` của ngày thứ `i`. Hàm tạo feature chỉ nhận `X_raw` và `target_index`, không nhận `y` hay bảng sạch.

**Định nghĩa feature.** Giờ `g` của ngày D−k nằm ở cột `24·(7−k) + g` của `X_raw`. Cột 0 là 00:00 ngày D−7, cột 167 là 23:00 ngày D−1. Trong bảng, `a:b` không gồm `b`.

| Nhóm | Feature | Cách tính với giờ đích `h` | Dùng khi |
|---|---|---|---|
| `lag` | `lag_24`, `lag_48`, `lag_168` | `X[144+h]`, `X[120+h]`, `X[h]` | Mốc 5A |
| `lag` | `same_hour_mean_7d` | Trung bình của `X[h], X[24+h], …, X[144+h]` | Mốc 5A |
| `lag` | `load_d1_h_minus1` | `X[143+h]`. Với `h = 0` là `X[143]`, tức 23:00 ngày D−2 | Ứng viên 1 của #6–7 |
| `lag` | `load_d1_h_plus1` | `X[145+h]` với `h` từ 0 đến 22. **`h = 23` là NaN**, không lấy giờ thuộc ngày D | Ứng viên 1 của #6–7 |
| `d1_stats` | `mean_d1`, `max_d1`, `min_d1` | Mean, max, min của `X[144:168]` | Mốc 5A |
| `d1_stats` | `last_23h` | `X[167]` | Mốc 5A |
| `d1_stats` | `peak_hour_d1` | `argmax(X[144:168])`, từ 0 đến 23. Nếu bằng nhau thì lấy giờ sớm hơn | Ứng viên 2 của #6–7 |
| `d1_stats` | `range_d1` | `max_d1 − min_d1` (MW) | Ứng viên 3 của #6–7 |
| `calendar` | 6 cột `XGB_CAL_COLS` | Lịch của giờ đích, dạng thô | Mốc 5A |
| `flags` | 6 cột `CAL_FLAG_COLS` | Lịch của ngày D, giống nhau ở cả 24 dòng | Ablation bước 2 |
| `trend` | `trend_d1_vs_prev6` | `mean(X[144:168]) / mean(X[0:144])` | Ablation bước 3 |
| `trend` | `diff_24_168` | `X[144+h] − X[h]` (MW) | Ablation bước 3 |

Mốc 5A có **14 cột**, không gồm các feature ứng viên của #6–7. XGBoost coi NaN của `load_d1_h_plus1` là giá trị thiếu và tự học hướng rẽ nhánh cho các giá trị này, không điền giá trị thay thế. Thứ tự cột theo bảng và không đổi, vì thứ tự có thể ảnh hưởng đến kết quả khi `colsample_bytree` < 1. Cột "Nhóm" cũng là nhóm dùng cho permutation importance. Nhóm của các feature ứng viên được chốt luôn trong bảng trên.

**Target.** Với `y / M(1)`, `M(1) = mean(X[144:168])`. Target của train và val được chia cho `M(1)` của từng ngày D, còn feature vẫn ở MW. Dự báo được nhân lại với `M(1)` trước khi gọi `to_predictions`.

**Tham số cố định** (dùng cho mọi cấu hình, trừ các tham số được đổi khi tune):

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| `learning_rate` | 0,05 | Mặc định của thư viện là 0,3, mỗi cây thay đổi dự báo khá mạnh, nên khó so chênh lệch nhỏ cỡ 0,05 điểm phần trăm |
| `max_depth`, `min_child_weight`, `reg_lambda` | 6, 1, 1 | Mặc định của thư viện. Không chọn `min_child_weight` lớn vì cờ hiếm nhất chỉ bật trong 14 ngày train |
| `subsample`, `colsample_bytree` | 1, 1 | Không có nhiễu do lấy mẫu, chỉ cần 1 seed |
| `gamma`, `reg_alpha` | 0, 0 | Không tune, vì tác động phụ thuộc vào thang đo của target |
| `loss` (objective) | `reg:squarederror` | Early stopping theo `rmse`; với `reg:absoluteerror` thì theo `mae` |
| `tree_method`, `max_bin`, `device`, `nthread` | `hist`, 256, `cpu`, 8 | Chạy trên CPU |
| Số cây tối đa (`max_trees`) | 10.000 | Nếu chạm trần mà chưa dừng sớm thì ghi `hit_cap = 1`, vẫn dùng kết quả và không tăng trần |
| `early_stopping_rounds` | 200 | Dùng chung cho mọi cấu hình. Khi dự báo chỉ dùng các cây đến `best_iteration` |
| Seed | 42 | Các seed khác theo mục 4.5 |

**Tune.** Mỗi bộ tham số dưới đây chạy với cả hai loss, `reg:squarederror` trước, để so hai loss trên cùng bộ tham số.
- **Không gian tìm kiếm** (theo thứ tự này): `learning_rate` {0,02; 0,05} · `max_depth` {4, 6, 8, 10} · `min_child_weight` {1, 5, 20, 50} · `subsample` {0,7; 0,85; 1} · `colsample_bytree` {0,6; 0,8; 1} · `reg_lambda` {1, 5, 20}. Có 864 tổ hợp, bỏ bộ tham số cố định thì còn 863.
- **Cách chọn:** tạo `rng = np.random.default_rng(42)`, rồi lấy 6 bộ chính bằng `rng.choice(863, size=6, replace=False)`. Bộ dự phòng lấy tiếp bằng `rng.choice(857)` từ cùng `rng`, trong 857 tổ hợp còn lại. Danh sách được ghi cố định trong config, và có test so với cách chọn này.

| Bộ | Cấu hình | `learning_rate` | `max_depth` | `min_child_weight` | `subsample` | `colsample_bytree` | `reg_lambda` |
|---|---|---|---|---|---|---|---|
| 1 | #9–10 | 0,05 | 6 | 1 | 1 | 0,8 | 5 |
| 2 | #11–12 | 0,05 | 8 | 1 | 0,85 | 1 | 20 |
| 3 | #13–14 | 0,02 | 10 | 5 | 1 | 0,8 | 5 |
| 4 | #15–16 | 0,05 | 8 | 50 | 0,85 | 0,8 | 1 |
| 5 | #17–18 | 0,02 | 10 | 5 | 1 | 1 | 20 |
| 6 | #19–20 | 0,02 | 4 | 20 | 1 | 0,8 | 5 |
| Dự phòng | Khi #6–7 còn dư | 0,05 | 10 | 50 | 0,7 | 1 | 1 |

- **Nếu #6–7 còn dư:** dư 2 cấu hình thì chạy bộ dự phòng với cả hai loss. Dư 1 thì chạy bộ dự phòng **sau cùng**, với loss của cấu hình có `overall` MAPE thấp nhất trong các ứng viên tính đến lúc đó.
- **Ứng viên cho cấu hình cuối:** cấu hình đang giữ sau #7, cấu hình #8 và các cấu hình tune. Chọn theo `overall` MAPE trên val, luật "sát nhau" và quy tắc seed ở mục 4.5.
- **Loss** trong cấu hình cuối được chọn cùng các tham số khác, không chọn riêng.

**Ghi kết quả.** Chạy bằng `entrypoint/run_xgboost.py`, không chạy cấu hình trong notebook.
- Mỗi lần chạy: `to_predictions` → `check_predictions` → `evaluate` (chỉ val) → `log_result` vào `results/xgb.csv`. Cột `config` gồm danh sách feature, target, loss và mọi tham số cố định ở trên (trừ seed).
- **Script chỉ chạy khi code đã commit** (commit không có `-dirty` và không phải `unknown`), và chặn cấu hình thứ 21.
- **`results/xgb_runs.csv`** (file phụ, chỉ thêm dòng) ghi số thứ tự cấu hình, bước, thay đổi, cấu hình được so, seed, commit, `overall` và `special_days` MAPE chưa làm tròn, `best_iteration`, `hit_cap`, quyết định và lý do. Cần file này vì `RESULT_COLS` không có `special_days`, nên `results/xgb.csv` không đủ để kiểm tra lại luật của nhóm cờ. `load_all_results` không đọc file này.
- Nếu cặp (config, seed) đã có kết quả trong phiên bản chạy hiện tại thì dùng lại, không train lại. Riêng `report`, `final` và `curve` phải train lại cấu hình đang xét vì không lưu file model. Kết quả phải khớp MAPE đã ghi, và lần train này không thêm dòng kết quả.
- **Chạy lại do lỗi code:** tăng `RUN_VERSION` và ghi lý do vào `RERUN_REASONS` rồi commit. Các dòng cũ được giữ nguyên, và **chỉ kết quả của phiên bản mới được dùng**. Vì vậy mọi bước phải chạy và xét lại từ đầu. Cấu hình không đổi thì không tính thêm, cấu hình mới phát sinh vẫn tính vào 20.
- Chỉ lưu file dự báo val của cấu hình cuối. Chưa tạo dự báo test.

**Dự báo test (sau khi mở test).** Không lưu file model. Train lại **trên train** với cùng cấu hình và seed, early stopping trên val. Phải cùng `best_iteration`, và dự báo val phải khớp file đã lưu (lệch tối đa 0,01 MW) ở mọi seed thì mới dự báo test. Nếu không khớp thì dừng và báo lại. Chạy bằng lệnh `test` của `entrypoint/run_xgboost.py` (mục 4.5, bản 27).

**Feature importance** (lệnh `final`, sau khi đã chọn cấu hình cuối, **chỉ trên val**). Kết quả lưu ở `results/xgb_importance.csv`, notebook chỉ đọc file này và vẽ hình. Nếu cấu hình cuối có nhiều seed thì tính cho từng seed.
- **Gain:** lấy từ các cây đến `best_iteration`. Lưu cả `gain` (trung bình mỗi lần tách) và `total_gain` (tổng).
- **SHAP:** dùng `Booster.predict(..., pred_contribs=True)`, chỉ với các cây đến `best_iteration`. Tính mean |SHAP| theo feature: chung, theo giờ và theo mùa, trên mọi giờ của val (kể cả 2 giờ imputed, vì SHAP không phải metric).
- **Permutation theo nhóm:** nhóm `lag`, `d1_stats`, `calendar`, `flags` và `trend` (bỏ qua nhóm không có trong cấu hình cuối).
  - Xáo trộn các dòng của val. Mọi cột trong nhóm dùng **cùng một hoán vị**. Lặp 5 lần với seed cố định, các nhóm và các seed của model dùng chung 5 hoán vị.
  - Giá trị là mức tăng `overall` MAPE (điểm phần trăm) so với khi không xáo trộn, tính qua `evaluate`.
- **Importance CHỈ dùng để giải thích, không dùng để sửa bộ feature.** Các giới hạn phải nêu khi phân tích:
  - Gain và SHAP **bị chia sẻ giữa các feature tương quan** (ví dụ `mean_d1`, `max_d1` và `last_23h`), nên giá trị thấp của một feature không có nghĩa là thông tin đó không quan trọng.
  - Với target `y / M(1)`, gain và SHAP **đo trên thang tỷ lệ**, không phải MW. `M(1)` dùng để đổi dự báo về MW không bị xáo trộn, nên permutation của nhóm `d1_stats` **không đo phần đóng góp này của `M(1)`**.
  - Permutation theo dòng tạo ra các tổ hợp không có thật (ví dụ lag của buổi chiều đi với giờ đích ban đêm), nên có thể làm nhóm trông quan trọng hơn thực tế. Permutation không phải là ablation, vì model không được train lại.

**Learning curve** (lệnh `curve`, chạy sau khi đã chốt model A, chốt ngày 01/12/2026). Chỉ dùng để giải thích, không dùng để đổi cấu hình.
- Train lại đúng `FINAL_MODELS["xgb"]` với mọi seed của cấu hình cuối (#19: 42, 43, 44). Ghi `mae` trên train và val ở **mỗi vòng boosting** vào `results/xgb_learning_curve.csv`, gồm các cột `seed`, `iteration`, `train_mae`, `val_mae`. `iteration` tính từ 0 như `best_iteration`, và gồm cả các vòng sau `best_iteration` cho đến khi dừng sớm.
- **Kiểm tra trước khi ghi:** `FINAL_MODELS["xgb"]` phải giống dòng `final` trong `xgb_runs.csv`. Với mỗi seed, `best_iteration` phải khớp hoàn toàn và `overall` MAPE trên val phải khớp số đã ghi (lệch tối đa 1e-6 điểm phần trăm). Nếu không khớp thì dừng và không ghi file. Chỉ ghi file khi mọi seed đều đạt.
- Lệnh này không thêm dòng vào `xgb.csv` hay `xgb_runs.csv`, không đổi `FINAL_MODELS`, không lưu dự báo và không dùng test.
- **Cách đọc:** loss đo trên **MW** (target `y`). Val cũng dùng cho early stopping, nên `best_iteration` được chọn theo chính đường val này. Loss của xgboost tính trên **mọi giờ, kể cả giờ imputed**, nên `val_mae` có thể hơi khác MAE của `evaluate`.

**Notebook kết quả** (`notebooks/xgboost_results.ipynb`, chốt ngày 01/12/2026). Các quy tắc dưới đây được ghi **trước khi vẽ** và không đổi sau khi xem hình.
- **Không train, không import xgboost, chỉ dùng val.** Notebook đọc các file kết quả của A, dự báo val của A và `naive_val.csv`. Metric của #19 và naive được tính qua `evaluate`. Bảng sạch phải được **cắt đến 31/12/2016 23:00 ngay sau khi đọc**, và notebook kiểm tra không còn giờ test. Các hằng số vẽ nằm trong `config/xgb_settings.py`.
- **Hai tuần để vẽ dự báo và thực tế** được chọn theo lịch, không theo tải hay sai số: tuần thứ Hai–Chủ nhật chứa ngày 15/1 (**11–17/01/2016**) và ngày 15/7 (**11–17/07/2016**). Đây chỉ là ví dụ minh họa. Hình vẽ seed 42 và dải min–max của 3 seed. Dải này **không phải khoảng tin cậy**. Không vẽ trung bình dự báo của 3 seed, vì đó là một ensemble, không phải model đã chốt.
- **Phân phối sai số** (#19, seed 42, val): sai số = **dự báo − thực tế**, nên giá trị dương là dự báo cao hơn thực tế. Sai số theo % là sai số chia cho tải thực tế. Vẽ chung cả val và tách theo 4 mùa, mỗi cột histogram rộng 500 MW hoặc 1 điểm phần trăm. Bảng gồm mean, median và các phân vị 1, 5, 25, 75, 95, 99%. **Chỉ loại các giờ imputed** (giống `evaluate`), không loại giờ nào khác, và trục phải chứa mọi giá trị.
- **Sai số và mức thay đổi tải so với hôm trước** (#19, seed 42, mọi ngày của val). Phần này được thêm **sau khi xem hình hai tuần**, nhưng cách tính dưới đây được ghi **trước khi tính**. Chỉ dùng để giải thích, không dùng để chọn hay sửa model.
  - **Sai số theo ngày** là trung bình của (dự báo − thực tế), đơn vị MW, trên các giờ không imputed. **Mức thay đổi** là tải trung bình ngày D trừ tải trung bình ngày D−1, tính trên đủ 24 giờ của bảng sạch (kể cả giờ imputed, để không làm lệch trung bình ngày). Không loại ngày nào.
  - Báo hệ số tương quan Pearson và Spearman, kèm biểu đồ phân tán. Gọi là **âm rõ** nếu **cả hai hệ số ≤ −0,5**.
  - **Cách đọc** (viết lại ngày 01/12/2026 **sau khi có kết quả**; cách tính và ngưỡng ở trên không đổi): nếu dự báo luôn có mức tải trung bình bằng hôm trước thì sai số = −(mức thay đổi) và r = −1. Tuy nhiên, **tương quan âm xuất hiện theo cách tính**: biến động bất ngờ của ngày D làm mức thay đổi tăng và sai số giảm cùng lúc (hoặc ngược lại), **kể cả với dự báo tốt**. Vì vậy, hệ số này **không đo được** việc dự báo lặp lại mức tải của hôm trước, và **không phải cơ sở** cho hạn chế thiếu dữ liệu thời tiết.
- **10 hình** trong `results/figures/`:

  | Hình | Nội dung |
  |---|---|
  | `xgb_ablation.png` | Bảng #1–6 kèm quyết định |
  | `xgb_configs.png` | `overall` MAPE của 20 cấu hình (seed 42), nối 7 cặp loss |
  | `xgb_loss_pairs.png` | 7 cặp cùng bộ tham số: `reg:squarederror` và `reg:absoluteerror` (seed 42) |
  | `xgb_learning_curve.png` | MAE trên train và val theo vòng, đánh dấu `best_iteration` của từng seed |
  | `xgb_hour_season.png` | MAPE theo giờ và theo mùa: #19 (mean ± std qua 3 seed) và naive |
  | `xgb_weeks.png` | Dự báo và thực tế trong hai tuần ở trên |
  | `xgb_residuals.png` | Phân phối sai số, chung và theo mùa |
  | `xgb_persistence.png` | Sai số theo ngày và mức thay đổi tải so với hôm trước |
  | `xgb_shap.png` | Top 10 feature theo mean \|SHAP\| |
  | `xgb_permutation.png` | Permutation theo nhóm |

### C. LSTM (thiết kế ban đầu)

- `X_seq`: (N, 168, n_feat). Mỗi bước gồm tải đã scale, `hour_sin/cos`, `dow_sin/cos`, `is_holiday`, `is_weekend`.
- `X_day`: (N, k). Lịch của ngày D, lấy từ `calendar_features`: `dow_sin/cos`, `doy_sin/cos`, `is_holiday`, `is_weekend`. C **được quyền** thêm các cột ngày đặc biệt (`CAL_FLAG_COLS`, mục 4.3) vào `X_day`, **không thêm vào `X_seq`**. Mỗi bộ cột khác nhau tính là một cấu hình (mục 4.5).
- **Khi chốt cấu hình cuối, ghi rõ danh sách cột lịch C dùng**, vì B dùng theo danh sách này (phần B).
- `y`: (N, 24).
- Kiến trúc: LSTM (1–2 lớp, khoảng 64 unit) đọc `X_seq`, nối với `X_day`, qua Dense, rồi Dense(24). Optimizer Adam, early stopping trên val. Loss và seed theo mục 4.5.
- **Scaler:** dùng `StandardScaler`.
  - **Chỉ áp dụng cho cột tải.** Feature lịch giữ nguyên, vì đã nằm trong [-1, 1] hoặc là cờ 0/1, và mục 4.3 không cho tự biến đổi feature lịch. Riêng cột `n_holidays_prev7` là số nguyên, giá trị 0–2 trong train và val. Nếu C dùng cột này thì **giữ số nguyên, không scale** (chốt ngày 30/11/2026).
  - **Dữ liệu để fit:** mọi giờ có nhãn ≤ 31/12/2015 23:00 (nhãn đã trừ 1 giờ), **trừ** các giờ trong [`SANDY_START`, `SANDY_END`], tức 120 giờ từ 29/10/2012 00:00 đến 02/11/2012 23:00.
  - Các giờ của những ngày D bị loại nhưng nằm ngoài khoảng Sandy (03/11–09/11/2012) **vẫn được dùng để fit scaler** vì nằm ngoài khoảng [`SANDY_START`, `SANDY_END`] đã chốt.
  - `y` dùng cùng scaler với cột tải trong `X_seq`; dự báo phải inverse-transform về MW trước khi tạo file dự báo và tính metric (mục 4.4).
  - Không dùng MinMaxScaler, vì MinMaxScaler phụ thuộc vào đúng 2 giá trị cực trị nên nhạy với đỉnh hiếm (62.009 MW tháng 08/2006). StandardScaler ổn định hơn. Lựa chọn scaler không phải yếu tố quyết định kết quả (nhận định khi thiết kế, chưa kiểm chứng bằng thực nghiệm).
- Lưu lại `X_seq`, `X_day`, `y`. B không dùng trực tiếp các mảng này, vì B dùng tải chưa scale và lịch dạng thô.

### B. XGBoost-raw (làm trước khi viết phần phân tích) — không dùng trong so sánh cuối (05/12/2026)

- Input gồm 3 phần, không có feature tự thiết kế:
  1. 168 giá trị tải thô trong cửa sổ.
  2. **Đúng các cột lịch mà cấu hình cuối của C dùng, ở dạng thô** (chốt ngày 30/11/2026). Các cột này lấy từ `calendar_features`, tính cho giờ đích.

       | Cột C dùng | Cột tương ứng của B |
       |---|---|
       | `hour_sin`, `hour_cos` | `hour` |
       | `dow_sin`, `dow_cos` | `dayofweek` |
       | `doy_sin`, `doy_cos` | **`dayofyear`** |
       | `is_weekend`, `is_holiday` | Giữ nguyên |
       | Cột ngày đặc biệt (mục 4.3), nếu C dùng | Giữ nguyên |

     - **Theo cột lịch Hồng Bảo đã báo (05/12/2026), B có `hour`, `dayofweek`, `dayofyear`, `is_weekend` và `is_holiday`, không có cột ngày đặc biệt.** B dùng cột ngày đặc biệt nào **khi và chỉ khi** cấu hình cuối của C dùng cột đó.
     - **B có `dayofyear` nhưng không có `month`**, vì C không có cột `month`. Đây là thay đổi so với bản 10, khi B dùng đủ 6 cột thô. B vẫn biết thời điểm trong năm nhờ `dayofyear`.
     - **B luôn giữ `hour` của giờ đích.** Mỗi dòng của B là một giờ, nên thiếu cột này thì B không biết đang dự báo giờ nào. C không cần vì xuất cả 24 giờ cùng lúc.
  3. **7 cờ `is_holiday` của các ngày D−1 đến D−7** (chốt ngày 30/11/2026), lấy từ `calendar_features`. Các cờ này cần có vì `X_seq` của LSTM cũng chứa cờ ngày lễ của 168 giờ quá khứ.
     - **Đã kiểm tra trên train** (notebook 01, mục 2.4 và 4.2): khi D−k là lễ, bias của `lag_{24k}` thấp hơn 5,5–7,0 điểm phần trăm ở cả 7 giá trị k, và mọi CI đều nằm dưới 0. Kết quả phù hợp, **giữ nguyên 7 cờ**.
     - MAPE chỉ tăng rõ ở k = 1, 2, 3, 4, 7. Kết quả cho thấy tải đầu vào bị lệch, chưa chứng minh cờ giúp B dự báo tốt hơn.
- **Bắt đầu B khi cột lịch của C đã cố định** (đổi ngày 05/12/2026; bản 23 trở về trước ghi "chỉ bắt đầu tune B sau khi đã chốt cấu hình cuối của C"). B chỉ phụ thuộc vào cột lịch của C, không phụ thuộc phần còn lại của cấu hình C.
  - **Cột lịch của C, theo Hồng Bảo báo (05/12/2026):** `seq_cols` = `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_weekend`, `is_holiday`; `day_cols` = `dow_sin`, `dow_cos`, `doy_sin`, `doy_cos`, `is_weekend`, `is_holiday`. Không có `CAL_FLAG_COLS`. Mọi cấu hình C đã thử đều dùng cùng bộ cột này.
  - **Không áp dụng (B đã dừng, bản 25).** Quy tắc cũ: khi có `FINAL_MODELS["lstm"]`, test của B phải so cột lịch của B với `seq_cols` và `day_cols` trong đó. Nếu khác thì dừng B và bàn lại. Test `test_calendar_cols_match_final_lstm` vẫn giữ và sẽ chạy khi có `FINAL_MODELS["lstm"]`.
  - Danh sách cột lịch của B đặt riêng trong `config/xgb_raw_settings.py`. `XGB_CAL_COLS` chỉ còn dùng cho A.
- Cách đọc kết quả (không thực hiện, vì B không đưa vào so sánh cuối từ 05/12/2026, xem đầu mục 5B):
  - A so với B cho thấy tác động của feature engineering.
  - B so với C cho thấy tác động của loại model.
  - Nếu A dùng cột lịch khác B và C (ví dụ `month` hoặc các cột ngày đặc biệt) thì chênh lệch A–B và A–C còn gồm khác biệt về đầu vào lịch. Phải nêu rõ khi phân tích. Với cột lịch hiện tại của C, A khác B ở cả feature tự thiết kế, 6 cột ngày đặc biệt và `month`, nên **A–B không đo riêng được giá trị của feature tự thiết kế** (mục 8).

#### Đặc tả model B (chốt ngày 05/12/2026, trước khi chạy cấu hình đầu tiên) — không dùng trong so sánh cuối

**Quyết định ngày 05/12/2026 (bản 25):** “Thanh Tùng quyết định giới hạn so sánh cuối ở hai mô hình A và C. B đã chạy tune 16 cấu hình trên val và dừng, không chạy final.”
- B đã chạy đủ 16/16 cấu hình đã khai báo (#1–16, seed 42, chỉ trên val), bằng code ở commit `e043c0f`. Kết quả nằm trong `results/xgb-raw.csv` và `results/xgb-raw_runs.csv` (commit `c60341f`) và trong lịch sử git.
- Lệnh `final` của B **không chạy**: B không có cấu hình cuối, dự báo val hay importance, và không có trong `FINAL_MODELS`. Phần importance và so sánh A–B, B–C ở cuối mục này không thực hiện.
- B không thuộc điều kiện mở test (mục 4.5) và không được nhắc trong báo cáo cuối (mục 8). Code, test và kết quả của B giữ nguyên trong repo. Phần đặc tả dưới đây giữ nguyên làm lịch sử.

Các giá trị trong phần này nằm trong `config/xgb_raw_settings.py`. File này tách khỏi `settings.py` và `xgb_settings.py`, nên không ảnh hưởng đến A và C.

**Dạng dữ liệu.** Giống A (mục 5A). Mẫu lấy từ `get_target_days` và `make_windows`, **chỉ cho train và val**. Dòng `24·i + h` là giờ `h` của ngày thứ `i`. Hàm tạo feature chỉ nhận `X_raw` và `target_index`, không nhận `y` hay bảng sạch.

**Feature: 180 cột, thứ tự cố định theo bảng.** Không có feature tự thiết kế.

| Nhóm | Cột | Số cột | Cách lấy |
|---|---|---|---|
| `load` | `load_d7_h00`, …, `load_d7_h23`, `load_d6_h00`, …, `load_d1_h23` | 168 | `load_d{k}_h{gg}` là tải lúc `g` giờ ngày D−k, tức `X_raw[24·(7−k) + g]`. Thứ tự giống thứ tự cột của `X_raw`: cột đầu là 00:00 ngày D−7, cột cuối là 23:00 ngày D−1. Cả 24 dòng của một ngày có cùng giá trị |
| `calendar` | `hour`, `dayofweek`, `dayofyear`, `is_weekend`, `is_holiday` | 5 | Lịch dạng thô của giờ đích, lấy từ `make_calendar_features` và chọn theo tên. Thứ tự giống `XGB_CAL_COLS`, bỏ `month` |
| `past_holidays` | `is_holiday_d1`, …, `is_holiday_d7` | 7 | Cột `is_holiday` của `make_calendar_features` tại ngày D−k. Không tự tính ngày lễ |

- **Đối chiếu thông tin với C:** `hour_sin/cos` của từng giờ input có giá trị cố định theo vị trí trong cửa sổ, nên không mang thông tin riêng của mẫu. `dow_sin/cos` và `is_weekend` của từng giờ input suy ra được từ `dayofweek` của D. `is_holiday` của từng giờ input chính là 7 cột `past_holidays`. `doy_sin/cos` được tính từ `dayofyear`. Vì vậy B có cùng thông tin với C. Khác biệt còn lại là cấu trúc: mỗi dòng của B là một giờ, nên B phải tự học tương tác giữa `hour` và vị trí của các cột `load`.
- **Chống rò rỉ:** tải chỉ lấy từ `X_raw`, kết thúc lúc 23:00 ngày D−1 (mục 4.3). Lịch của D và cờ lễ của các ngày D−k là thông tin lịch. Không có cột nào cần lịch của D+1.
- **Target:** `y` (MW), không biến đổi. `y / M(1)` là một dạng feature tự thiết kế nên B không dùng.

**Tham số cố định:** dùng đúng `BASE_PARAMS` của A (mục 5A). Config của B tham chiếu `BASE_PARAMS` thay vì chép lại.

**Thứ tự chạy: 16 cấu hình,** khai báo theo luật số cấu hình mới (mục 4.5). Không có ablation và không có thay đổi do quan sát.

| Cấu hình | Nội dung |
|---|---|
| #1 | Mốc: `BASE_PARAMS`, `reg:squarederror` |
| #2 | Mốc, chỉ đổi loss thành `reg:absoluteerror` |
| #3–14 | 6 bộ tune của A (bảng ở mục 5A, theo đúng thứ tự). Mỗi bộ chạy `reg:squarederror` trước, rồi `reg:absoluteerror` |
| #15–16 | Bộ dự phòng của A, chạy `reg:squarederror` rồi `reg:absoluteerror` |

- Dùng lại đúng không gian tìm kiếm và các bộ đã rút của A, để A và B được tune theo cùng một quy trình. Hạn chế: các bộ này không được chọn riêng cho 180 cột thô (mục 8).
- Script chặn cấu hình thứ 17. Muốn thêm cấu hình thì làm theo luật ở mục 4.5.

**Chọn cấu hình cuối:** ứng viên là cả 16 cấu hình. Chọn theo `overall` MAPE trên val (seed 42), luật "sát nhau" và quy tắc seed của XGBoost (mục 4.5), giống A. Loss được chọn cùng các tham số khác. Nếu cấu hình cuối không lấy mẫu thì chỉ có seed 42 và không có ± std.

**Cột `config`** (dạng gọn): `features` là tên bộ cột (`"xgb-raw-v1"`), `cal_cols` là 5 cột lịch, kèm `target`, `loss` và mọi tham số ở mục 5A (trừ seed). Danh sách 180 cột của `"xgb-raw-v1"` được cố định trong config và có test. Nếu đổi danh sách thì phải đặt tên bộ cột mới.

**Code dùng chung với A:**
- B dùng lại `Runner`, cách chọn cấu hình "sát nhau", quy tắc seed, `log_result`, `save_predictions` và cơ chế `RUN_VERSION` của A.
- `fit_model` của A được sửa nhỏ để nhận hàm tạo feature từ ngoài, mặc định vẫn là hàm của A.
- **Bước chặn sau khi sửa:** toàn bộ test của A phải đạt. Ngoài ra, train lại đúng cấu hình `FINAL_MODELS["xgb"]` (#19) với seed 42 và so với `predictions/xgb_val_seed42.csv`. Phải cùng `best_iteration`, và `y_pred` lệch tối đa 0,01 MW ở mọi giờ. Nếu không khớp thì dừng và không commit. Đây là lần train lại một cấu hình đã ghi (giống `refit`), không thêm dòng kết quả.

**Ghi kết quả.** Chỉ chạy bằng `entrypoint/run_xgboost_raw.py`, sau khi code đã được duyệt và commit. Không chạy cấu hình trong notebook. Script có 4 lệnh: `list`, `baseline` (#1), `tune` (#2–16) và `final`. Lệnh `list` chỉ in 16 cấu hình đã khai báo (số thứ tự, loss, bộ tham số, có lấy mẫu hay không, số seed nếu được chọn), không đọc dữ liệu, không train và không ghi file.
- Mỗi lần chạy ghi vào `results/xgb-raw.csv` (`log_result`) và `results/xgb-raw_runs.csv` (cùng các cột với `xgb_runs.csv`). Chỉ thêm dòng.
- Chạy lại do lỗi code thì theo cơ chế `RUN_VERSION` ở mục 5A.
- Chỉ lưu dự báo val của cấu hình cuối: `predictions/xgb-raw_val_seed<k>.csv`. Chưa tạo dự báo test. Khi đã mở test thì dự báo test theo cách của A (mục 5A).

**Feature importance** (không thực hiện vì không chạy `final`, xem đầu mục 5B; lệnh `final`, **chỉ trên val, chỉ để giải thích**, không dùng để sửa feature hay cấu hình). Kết quả lưu ở `results/xgb-raw_importance.csv`. Nếu cấu hình cuối có nhiều seed thì tính cho từng seed.
- **SHAP:** cách tính giống A (mục 5A). Báo mean |SHAP| của từng cột. Ngoài ra **gộp theo ngày D−k**: lấy tổng mean |SHAP| của 24 cột `load_d{k}_h*`. Nhóm `calendar` và `past_holidays` cũng gộp theo cách này.
- **Permutation theo 4 nhóm:** `load_d1` (24 cột của D−1), `load_d2_d7` (144 cột của D−2 đến D−7), `calendar` (5 cột) và `past_holidays` (7 cột). Cách xáo trộn, số lần lặp và cách tính giống A.
- **Giới hạn:** ngoài các giới hạn ở mục 5A, 168 cột tải tương quan rất mạnh nên SHAP bị chia sẻ giữa chúng. Chỉ đọc SHAP theo ngày hoặc theo nhóm, không đọc thứ hạng của từng cột.

**So sánh A–B và B–C** (khai báo ngày 05/12/2026, trước khi chạy B; không thực hiện, xem đầu mục 5B):
- Chỉ dùng val. Tính bằng `evaluate` trên các file dự báo val đã lưu, cho các nhóm `overall`, theo giờ, theo mùa, ngày lễ và ngày thường, `special_days` và ngày cao điểm.
- Với mỗi model, tính metric cho từng seed của cấu hình cuối rồi lấy trung bình. Không lấy trung bình dự báo của các seed, vì đó là một ensemble.
- Chỉ báo **chênh lệch theo từng nhóm**: MAPE tính bằng điểm phần trăm, MAE và RMSE tính bằng MW. Gọi là **"quan sát trên val"**. Không kiểm định thống kê và không đặt ngưỡng kết luận.
- Báo kèm số cấu hình đã thử và số seed của cấu hình cuối của từng model. Với C, nêu rằng 36 cấu hình được chạy trước khi có luật mới và được hợp thức hóa hồi tố (mục 4.5).
- **B–C chỉ so metric trên MW** qua `evaluate`, vì loss của C tính trên giá trị đã scale. Dự báo val của C lấy từ `predictions/lstm_val_seed<k>.csv` (không áp dụng: B đã dừng, bản 25).

## 6. Code chung (viết trước khi bàn giao)

| Module | Input | Output |
|---|---|---|
| `preprocess` | `data/01-raw/PJME_hourly.csv` | `data/02-preprocessed/PJME_clean.csv`, gồm cả cột `imputed` (mục 4.1), và report |
| `calendar_features` | DatetimeIndex | DataFrame feature lịch gồm 18 cột: thô, sin/cos và ngày đặc biệt (mục 4.3) |
| Config | — | Mốc split, mốc Sandy, đường dẫn, seed, danh sách cột feature của từng model |
| `make_samples` | Bảng sạch + config | Ngày D hợp lệ của từng tập và bảng ngày bị loại (mục 4.2); cửa sổ `X_raw`, `y` kèm nhãn thời gian; bảng dự báo |
| `evaluate` (gồm seasonal naive) | Bảng sạch + bảng dự báo | File dự báo, bảng metric (mục 4.4), file kết quả (mục 4.5) |

### Thứ tự thực hiện

1. **`notebooks/00_data_audit.ipynb`** trên dữ liệu gốc. Đưa ra bằng chứng cho từng bước tiền xử lý (bảng ở mục 4.1) và chốt mốc Sandy. Làm được ngay vì chỉ đọc file, không cần code chung.
2. **`config`, `preprocess`, `calendar_features`, `requirements.txt`.** Report của `preprocess` phải in lại đúng các con số trong notebook 00.
3. **`make_samples`, `evaluate`, baseline.** Xong bước này thì push và bàn giao cho Hồng Bảo, rồi tách việc làm model A và C.
4. **`notebooks/01_eda.ipynb`** trên chuỗi sạch (đã trừ 1 giờ), dùng `calendar_features`. Khám phá dữ liệu train để tìm **feature ứng viên** kèm bằng chứng, **không chốt feature**. Bước này làm **song song với việc làm model**.
5. **Thêm 6 cột ngày đặc biệt vào `calendar_features` (mục 4.3) và nhóm metric ngày đặc biệt vào `evaluate` (mục 4.4)**, trên cùng một nhánh. Đây là code chung, kèm config và test. Làm thành bước riêng **sau khi gộp nhánh `eda` vào `main`**, rồi báo Hồng Bảo.

### Notebook EDA (`01_eda.ipynb`): khám phá để tìm feature ứng viên

**Vai trò:** khám phá dữ liệu theo hướng mở để lập **danh sách feature ứng viên** cho A, mỗi feature kèm bằng chứng, đồng thời chuẩn bị nội dung EDA cho báo cáo. **Notebook không chốt feature.** Feature cuối của A được chốt bằng **ablation trên val** trong pipeline XGBoost, tính vào ngân sách của A (mục 4.5).

| Phần | Nội dung |
|---|---|
| 1. Khám phá (train) | Toàn chuỗi, mức tải theo năm và so val với train; mùa vụ theo giờ, thứ, tháng; hình dạng ngày; ACF và PACF; ngày lễ và các ngày quanh lễ; độ biến động và phân phối |
| 2. Feature ứng viên | Feature từ tải (chỉ trong cửa sổ 168 giờ), các cặp trùng thông tin, biến đổi target, sai số của lag khi ngày quá khứ là lễ |
| 3. Ngoài phạm vi | Lag dài hơn 168 giờ, thời tiết, biến năm. Chỉ ghi lại, không đưa vào A |
| 4. Kiểm tra quy tắc đã chốt | Quy tắc `is_holiday` (mục 4.3) và 7 cờ của B (mục 5) |
| 5. Tổng kết | Nguyên tắc cho cờ ngày đặc biệt, bảng "quan sát → feature ứng viên → ablation", danh sách hình |

- Các định nghĩa và ngưỡng được ghi trong notebook **trước khi tính** và không đổi sau khi xem kết quả. Phần kiểm tra thêm được ghi rõ là thêm sau.
- **Mục 5.2 của notebook là đề xuất trước khi chốt.** Kế hoạch ablation chính thức nằm ở mục 4.5 của file này.

**Kết quả chính (train, trừ ý so val với train):**
- **Ngoại suy:** không có giờ val nào nằm ngoài khoảng của `y` khi train (19.247–62.009 MW). Mean của val là 31.338 MW, thấp hơn mọi năm train (thấp hơn năm thấp nhất 0,5%). Kết quả này **không suy ra được cho test**.
- **`lag_168` chủ yếu phản ánh lịch:** ACF ở lag 168 là 0,79, nhưng sau khi trừ lịch chỉ còn 0,13. Feature có r sau lịch cao nhất là `last_23h` (tải 23:00 ngày D−1, r = 0,84); `lag_24` đạt 0,76.
- **Ngày đặc biệt** (so với ngày nền cùng thứ trong ±3 tuần): Năm mới −14,1%, Tạ ơn −14,4%, Giáng sinh −12,2%, sau Lễ Tạ ơn −9,9%, 24/12 −8,5%; 26–31/12 là −4,2% với ngày làm việc và −5,7% với cuối tuần. Các số của 24/12 và 26–31/12 không tính ngày nghỉ bù; nhóm 26–31/12 cũng không tính ngày kẹp.
- **Khi D−1 là lễ và D không phải lễ:** MAPE của `lag_24` là 8,24%, so với 4,64% khi D−1 không phải lễ (chuẩn hóa theo tháng × thứ). Bias thấp hơn 5,5 điểm phần trăm.
- **Biến đổi target:** `y / M(1)` ổn định nhất giữa các năm. **Chưa chứng minh được cách này giúp A tốt hơn**, vì A đã có mean của ngày D−1.

**Hình đề xuất cho phần Dataset của báo cáo (6 hình, trong `results/figures/`):** `01_series`, `01_yearly_level`, `01_boxplots`, `01_daily_shape`, `01_acf_pacf`, `01_holiday_effect`. Bảy hình `01_*` còn lại để tham khảo.

Không vẽ biểu đồ theo giờ, thứ hay ngày lễ trên dữ liệu gốc, vì nhãn gốc lệch 1 giờ.

**Tránh rò rỉ dữ liệu:** notebook 01 cắt chuỗi đến hết val ngay khi đọc. Mọi kết luận về pattern và feature ứng viên **chỉ dựa trên train**. Dữ liệu tải của **val** chỉ dùng để kiểm tra ngoại suy. Mọi phần có test chỉ làm **sau khi mở test** (mục 4.5).

## 7. Cấu trúc repo

```
PJME/
├── CLAUDE.md                # Context và quy tắc cho coding agent
├── README.md                # Giới thiệu dự án, cách bắt đầu
├── requirements.txt         # Thư viện cho code chung, biểu đồ, test (phiên bản tạm thời)
├── requirements-dev.txt     # Thêm thư viện để chạy notebook trên máy local
├── requirements-xgb.txt     # Thêm xgboost, chỉ cần khi làm A hoặc B
├── requirements-lstm.txt    # Thêm tensorflow, keras, scikit-learn, chỉ cần khi làm C
├── pytest.ini               # Cấu hình pytest
├── config/                  # settings.py: cấu hình chung · xgb_settings.py: model A · xgb_raw_settings.py: model B
├── data/
│   ├── 01-raw/              # PJME_hourly.csv gốc (không sửa)
│   └── 02-preprocessed/     # Chuỗi sạch do preprocess tạo
├── docs/                    # Tài liệu của nhóm: file này (nguồn sự thật) và huong-dan-lam-viec.md
├── entrypoint/              # Script chạy từ dòng lệnh
├── notebooks/               # Gọi lại code trong src/, không viết lại
│   ├── 00_data_audit.ipynb  # Kiểm tra dữ liệu gốc → bằng chứng cho tiền xử lý
│   ├── 01_eda.ipynb         # EDA trên chuỗi sạch → feature ứng viên kèm bằng chứng
│   └── xgboost_results.ipynb   # Kết quả của A trên val: chỉ đọc file và vẽ hình (mục 5A)
├── src/                     # Code chung: preprocess, calendar_features, make_samples, evaluate
│   └── pipelines/           # Pipeline train/predict của từng model
├── tests/                   # Kiểm tra cho code chung và pipeline
├── predictions/             # <model>_<split>[_seed<k>].csv
└── results/
    ├── <model>.csv          # Kết quả của từng model (cùng bộ cột)
    ├── <model>_test_metrics.csv   # Metric đầy đủ trên test của A, C và naive (mục 4.5, bản 27)
    ├── xgb_runs.csv         # File phụ của A: từng lần chạy, quyết định và lý do (mục 5A)
    ├── xgb_val_errors.csv   # Sai số trên val của cấu hình A đang giữ sau #5
    ├── xgb_importance.csv   # Feature importance của cấu hình A cuối
    ├── xgb_learning_curve.csv   # MAE trên train và val theo từng vòng của cấu hình A cuối
    ├── xgb-raw_runs.csv     # File phụ của B: từng lần chạy (mục 5B)
    ├── xgb-raw_importance.csv   # Feature importance của cấu hình B cuối
    └── figures/             # Biểu đồ cho báo cáo
```

### Quy ước git

- Mỗi người làm trên nhánh riêng: `lstm` (Hồng Bảo), `xgboost` (Thanh Tùng). Gộp vào `main` qua pull request.
- Việc chung có thể làm trên nhánh riêng theo chủ đề (ví dụ `eda`), và cũng gộp vào `main` qua pull request.
- Không tự sửa code chung trong `src/` (trừ `src/pipelines/`) và `config/`. Nếu cần sửa thì đề xuất. Thanh Tùng chốt và cập nhật file này **trước khi** sửa code, rồi báo cho cả nhóm.
- Code của LSTM đặt ở `src/pipelines/lstm_*.py`, notebook ở `notebooks/lstm_*.ipynb`. Hai người không cùng sửa một notebook.
- Không commit file dữ liệu trong `data/02-preprocessed/`. Không thêm dòng Co-Authored-By vào commit message.

## 8. Báo cáo

- Thang điểm gồm Introduction 10%, Dataset 20%, Methodology 25%, Evaluation 25%, Conclusion 10%, **Time managing 10%**. Tổng 100%.
- Lưu ý khi viết:
  - Mọi con số về dữ liệu (số dòng, mốc trùng/thiếu, min/max) phải lấy từ code của nhóm.
  - Phần Dataset nên trình bày rõ:
    - Bằng chứng hour-ending.
    - Chi tiết mốc trùng/thiếu theo DST và việc dữ liệu không nhất quán giữa 2002–2013 và 2014–2017.
    - Cách xử lý Sandy: loại mẫu chứ không sửa giá trị. Kèm biểu đồ so với mốc tham chiếu và **một câu giải thích vì sao chọn `SANDY_START`/`SANDY_END`**, theo tiêu chí ở mục 4.1. Câu dùng cho báo cáo (nguyên văn từ mục 7.6 của notebook 00):

      > "Giai đoạn chịu ảnh hưởng của bão Sandy được xác định từ 00:00 ngày 29/10/2012 đến 23:00 ngày 02/11/2012 (nhãn giờ bắt đầu) theo tiêu chí đặt trước khi vẽ: từ ngày tải giảm mạnh nhất (30/10/2012), giai đoạn được mở rộng về hai phía đến khi gặp 2 ngày bình thường liên tiếp, trong đó ngày bất thường là ngày có tải trung bình, sau khi chia cho tải trung bình của tuần 18–24/10 (hoặc tuần tương ứng ở mỗi năm tham chiếu), thấp hơn trung bình trừ 1 độ lệch chuẩn của cùng kỳ 7 năm tham chiếu (2007, 2008, 2009, 2010, 2013, 2014, 2015)."

    - Ghi chú về các ngày **06–09/11/2012**: tải trung bình ngày **cao hơn** dải tham chiếu. So với trung bình tham chiếu, mức cao hơn lần lượt là 9,3%, 14,0%, 9,0% và 4,9%. Tiêu chí chỉ xét phía thấp nên vẫn coi đây là các ngày bình thường. Không có dữ liệu thời tiết nên không tách được ảnh hưởng của thời tiết và mất điện. Vì vậy, **không viết rằng điện đã được khôi phục hoàn toàn sau 02/11**. Cả 4 ngày đều nằm trong 12 ngày D bị loại, nhưng vẫn có trong cửa sổ input của một số ngày D từ 10/11/2012.
    - Hai gai đơn lẻ năm 2002 (mục 2): nghi là lỗi ghi nhận, giữ nguyên giá trị. Không viết "không có đỉnh đột biến".
  - Nhận xét giờ đỉnh/giờ đáy lấy từ biểu đồ vẽ sau khi đã trừ 1 giờ.
  - Khi nêu thời điểm min/max, dùng nhãn sau khi trừ 1 giờ hoặc ghi dạng khoảng giờ. Ví dụ: min lúc 03:00–04:00 ngày 30/10/2012, max lúc 16:00–17:00 ngày 02/08/2006.
  - Test là 01/2017 – 08/2018, không phải "test năm 2018". Khi diễn giải MAPE tổng, nêu việc tập test lệch mùa và báo kèm MAPE năm 2017.
  - Phần feature không có lag 1 năm. Rolling tính đến hết ngày D−1.
  - Phần thiết lập thí nghiệm ghi rõ quy tắc seed: tune 1 seed; cấu hình cuối của LSTM chạy 3 seed. Với XGBoost, cấu hình cuối chạy 3 seed nếu có lấy mẫu, nếu không thì 1 seed.
  - **Phần hạn chế** nêu các ý sau:
    - **Dữ liệu không có cột thời tiết** (mục 2). **Không dùng dữ liệu thời tiết là lựa chọn có chủ đích**, để A và C được so sánh trên cùng thông tin. Hạn chế này không dựa vào phân tích sai số và mức thay đổi tải ở dưới. Trong các nghiên cứu, thời tiết là nhóm feature quan trọng nhất (**cần trích dẫn nguồn khi viết báo cáo**).
    - Val được dùng cho cả early stopping, ablation, thay đổi do quan sát và chọn cấu hình, nên MAPE trên val thường lạc quan hơn thực tế. Val chỉ có 26 ngày đặc biệt.
    - Các giới hạn của ablation (mục 4.5) và của feature importance (mục 5A).
  - **Khi so A và C** (thêm ngày 05/12/2026; từ bản 25 báo cáo chỉ so A và C, không nhắc B, xem mục 5B), nêu các ý sau:
    - **A–C khác nhau ở cả đầu vào lẫn loại model.** A có feature tự thiết kế, 6 cột ngày đặc biệt và `month`; C dùng tải thô và cột lịch dạng sin/cos. Không có B nên chênh lệch A–C không tách được phần do feature và phần do loại model.
    - **Số cấu hình không đều giữa các model** (A 20 theo luật cũ, C 36, đã đối chiếu với `results/lstm.csv` sau khi gộp `lstm`), và cả hai cùng chọn trên một tập val. Model được thử nhiều cấu hình hơn thì MAPE trên val dễ lạc quan hơn (mục 4.5).
    - **Dòng thời gian của luật số cấu hình** (nêu đúng thứ tự):
      - 30/11/2026: chốt mức tối đa 20 cấu hình cho mỗi model.
      - 01/12/2026: A chạy 20/20 cấu hình theo luật này.
      - 03/12/2026: C khai báo không gian tune trong docs (commit `80f9450`, lúc đó chưa push), rồi chạy 36 cấu hình trong cùng ngày (theo cột `run_time` của `results/lstm.csv`: 22:49–23:22 giờ Việt Nam), khi mức tối đa còn là 20. Bản 23 ghi đây là ngoại lệ.
      - 05/12/2026: luật mới thay mức tối đa 20 bằng việc khai báo trước, áp dụng cho A, B và C, hồi tố cho 36 cấu hình của C. B khai báo 16 cấu hình trước khi chạy cấu hình đầu tiên.
      - Các mốc của C đã đối chiếu sau khi gộp `lstm` (pull request #4, bản 26).
      - Báo cáo không nhắc B (bản 25), nên khi viết dòng thời gian thì bỏ các phần về B.
    - **Số seed có thể khác nhau.** Cấu hình cuối của XGBoost không lấy mẫu chỉ có 1 seed và không có ± std, còn C luôn có 3 seed. Ghi rõ khi báo mean ± std.
    - Mọi chênh lệch giữa các model trên val chỉ là **quan sát**, không kiểm định (mục 5B).
  - **Phần phân tích ablation và thay đổi do quan sát của A** nêu các ý sau (số liệu trên val, seed 42, lấy từ `results/xgb_runs.csv`):
    - **#2 (target `y / M(1)`) thất bại, trái với kỳ vọng từ EDA.** Notebook 01 cho thấy `y / M(1)` ổn định nhất giữa các năm, nhưng `overall` MAPE tăng từ 3,68% (#1) lên 3,83%, và `special_days` MAPE tăng từ 4,24% lên 4,67%.
    - **#4 (nhóm xu hướng) bị bỏ vì cải thiện dưới ngưỡng, không phải vì không có ích.** So với #3, `overall` MAPE giảm 0,029 điểm phần trăm (3,62% → 3,60%), chưa đủ ngưỡng 0,05 đặt trước.
    - **#6 (tải giờ h−1 và h+1 của ngày D−1) bị bỏ:** so với #3, `overall` MAPE tăng 0,007 điểm phần trăm (3,62% → 3,63%). Lý do chọn đã khai báo trong `OBSERVED_CHANGES` được giữ nguyên, nhưng báo cáo cần diễn đạt chặt hơn:
      - Sai số ban ngày **nhìn chung** cao hơn ban đêm nhưng **không tăng đều**. Ví dụ (#3), MAPE giảm từ 3,19% (7 giờ) xuống 2,76% (9 giờ), và từ 5,03% (16 giờ) xuống 4,52% (20 giờ). Khoảng cách tới thời điểm dự báo luôn tăng theo giờ trong ngày, nên bảng sai số **không tách được** ảnh hưởng của hai yếu tố này.
      - "Giờ đỉnh phần lớn suy ra được từ mùa" là **giả định, chưa kiểm tra**.
    - **Quan sát, không phải kết luận** (`special_days` chỉ có 26 ngày; chênh lệch tính bằng điểm phần trăm so với cấu hình được so):

      | Cấu hình | `overall` | `special_days` |
      |---|---|---|
      | #3 (nhóm cờ, so với #1) | −0,056 | −0,083 |
      | #4 (nhóm xu hướng, so với #3) | −0,029 | −0,104 |
      | #6 (tải giờ h−1 và h+1, so với #3) | +0,007 | −0,103 |

      #4 và #6 đều giảm `special_days` khoảng 0,10 nhưng `overall` gần như không đổi (thay đổi dưới 0,05). Trong ba cấu hình này, chỉ nhóm cờ (#3) có **cả hai** mức giảm từ 0,05 trở lên.
  - **Phần phân tích tune của A** nêu các **quan sát trên val** sau (seed 42, lấy từ `results/xgb_runs.csv`):
    - **Loss:** `reg:absoluteerror` có `overall` MAPE thấp hơn `reg:squarederror` ở **7/7 cặp** cùng bộ tham số (gồm cặp #3 và #7), thấp hơn 0,05–0,19 điểm phần trăm.
    - **Phần lớn mức giảm từ #3 đến cấu hình tốt nhất (#19) đến từ việc đổi loss.** `overall` MAPE giảm 0,077 điểm phần trăm từ #3 sang #7 (chỉ đổi loss), các tham số khác chỉ góp thêm khoảng 0,016 từ #7 sang #19. Cách tách này tính theo thứ tự đổi loss trước, không phải đóng góp độc lập. Với `reg:squarederror`, bộ tham số của #19 (là #18) có MAPE 3,72%, cao hơn #3 (3,62%).
    - **#19 có `overall` thấp nhất (3,53%) nhưng `special_days` cao nhất (4,30%)** trong các cấu hình cách cấu hình tốt nhất không quá 0,05 điểm phần trăm (#19, #11, #20, #15, #7, #9). Luật chọn cấu hình chỉ xét `overall`, và chỉ lấy 3 cấu hình đầu để chạy thêm seed (mục 4.5).
  - **Phần phân tích cấu hình cuối (#19) và importance của A** nêu các **quan sát trên val** sau:
    - **#19 tốt nhất ở cả 3 seed nhưng chênh lệch nhỏ.** `overall` MAPE là 3,536 ± 0,007% (mean ± std qua 3 seed, `ddof=1`). Tính theo trung bình, #19 thấp hơn #11 chỉ 0,013 điểm phần trăm.
    - **So với #3:** MAPE ngày cao điểm giảm 0,574 điểm phần trăm, còn `special_days` tăng 0,164 (trung bình 3 seed của #19 so với seed 42 của #3; #3 không lấy mẫu nên chỉ cần 1 seed). Hai nhóm chỉ có 19 và 26 ngày nên đây **chỉ là quan sát, không phải kết luận**.
    - **Dùng SHAP làm bảng xếp hạng chính.** Permutation thấp của nhóm `flags` (+0,036 điểm phần trăm) **không có nghĩa là nhóm này vô ích**: 5 cờ chỉ bật trong 19/366 ngày của val, và trong ablation nhóm này giúp `overall` MAPE giảm 0,056 (#1 → #3).
    - **EDA và model nhất quán ở hai feature đứng đầu, nhưng không khớp ở mọi feature.** `lag_24` và `last_23h` đứng hạng 1 và 2 theo SHAP, và cũng thuộc nhóm có r sau lịch cao nhất trong notebook 01 (train, mục 2.1): `last_23h` hạng 1 (0,84), `lag_24` hạng 3 (0,76). Hạng 2 trong EDA là `max_d1` (0,77), nhưng feature này chỉ đứng hạng 10 theo SHAP. SHAP bị chia sẻ giữa các feature tương quan, và hai thước đo khác nhau (tương quan trên train, SHAP trên val), nên không kết luận `max_d1` không quan trọng.
    - **Sai số theo ngày và mức thay đổi tải so với hôm trước** (#19, seed 42, 366 ngày, cách tính ở mục 5A): Pearson **−0,429**, Spearman **−0,366**. Sai số trái dấu với mức thay đổi ở 62,6% số ngày.
      - Tương quan âm nhưng **chưa đạt ngưỡng "âm rõ"** đặt trước (cả hai ≤ −0,5).
      - **Tương quan âm xuất hiện theo cách tính:** biến động bất ngờ của ngày D làm mức thay đổi tăng và sai số giảm cùng lúc (hoặc ngược lại), **kể cả với dự báo tốt**. Vì vậy, hệ số này **không đo được** việc dự báo lặp lại mức tải của hôm trước.
      - **Nhìn chung, các điểm nằm gần trục ngang hơn đường r = −1.** Theo chiều dọc, median khoảng cách là 644 và 1.212 MW (trung bình 935 và 1.589 MW), và 238/366 ngày (65%) gần trục ngang hơn. Khoảng cách tới trục ngang là độ lệch của dự báo so với thực tế, còn khoảng cách tới đường r = −1 là độ lệch so với hôm trước. Vì vậy, **model không chỉ lặp lại mức tải của hôm trước**.
      - **Quan sát trên 3/5 ngày ví dụ** của hai tuần mẫu (13/01, 14/01, 14/07): dự báo trung bình gần mức tải của hôm trước hơn mức thực tế của ngày đó. Hai ngày 13/07 và 15/07 không như vậy: dự báo trung bình cao hơn cả tải trung bình của hôm trước và của ngày đó. Đây **không phải kết luận chung cho val**.
      - **Giới hạn:** phân tích được thêm sau khi xem hai tuần mẫu, chỉ dùng một năm và một seed. Kết quả này không phải cơ sở cho hạn chế thiếu dữ liệu thời tiết.
    - **Learning curve** (#19, 3 seed, MAE theo MW, lấy từ `results/xgb_learning_curve.csv`):
      - Ba seed có dạng đường giống nhau: MAE giảm nhanh lúc đầu rồi chậm dần. Từ vòng 3.000 (mốc chọn sau khi xem hình, chỉ để mô tả) đến `best_iteration`, val chỉ giảm thêm 14–22 MW (1,1–1,8%), còn train giảm 59–94 MW.
      - Tại `best_iteration`, val MAE cao hơn train MAE 306–339 MW. Sau 200 vòng nữa, val MAE chỉ cao hơn 0,3–1,0 MW, chưa thấy tăng mạnh. Các đường dừng ở đó, nên hình không cho biết val sẽ ra sao nếu train tiếp.
      - **Giới hạn 1:** khoảng cách train–val **không chỉ do overfitting**, vì train (2002–2015) và val (2016) là hai giai đoạn khác nhau.
      - **Giới hạn 2:** val **có thể lạc quan** vì cũng được dùng cho early stopping, và `best_iteration` là vòng có val MAE thấp nhất.
  - Phần Dataset chia làm 2 phần:
    - Chất lượng dữ liệu và tiền xử lý: lấy từ notebook 00, mỗi bước xử lý đi kèm bằng chứng.
    - EDA: lấy từ notebook 01.
  - Có bảng trước/sau xử lý. Ví dụ: 145.366 dòng, trừ 4 dòng trùng, cộng 30 giờ nội suy, ra 145.392 giờ liên tục (con số cuối cùng lấy từ report của `preprocess`).

## 9. Việc chưa chốt / còn phải làm

- [x] 10% còn lại của rubric: Time managing.
- [x] Giả định hour-ending: có bằng chứng (code chung xác nhận lại).
- [x] Liệt kê mốc trùng/thiếu và nguyên nhân (code chung xác nhận lại).
- [x] Xử lý Sandy: loại mẫu khỏi tập train.
- [x] Định nghĩa ngày cao điểm, cách gom mùa, loss, ngân sách tune, seed của XGBoost.
- [x] Quy tắc seed khi tune và đầu ra của `calendar_features`.
- [x] Đặt `PJME_hourly.csv` vào `data/01-raw/` và kiểm tra nhanh các con số ở mục 2.
- [x] **Bước 1:** `notebooks/00_data_audit.ipynb`, có biểu đồ Sandy. Đã chốt `SANDY_START`/`SANDY_END` và cách xử lý 2 gai năm 2002 (mục 2, 4.1; xong ngày 30/11/2026).
- [x] **Bước 2:** `config`, `preprocess`, `calendar_features`, `requirements.txt` và test (xong ngày 30/11/2026).
- [x] Chạy lại notebook 00 bằng chuỗi từ `preprocess` và hằng số từ `config/`: ra cùng mốc Sandy. Chuỗi tạm trước đây và chuỗi từ `preprocess` giống hệt nhau (122.712 giờ train).
- [x] Quy tắc ngày nghỉ bù: `is_holiday = 1` cho cả ngày lễ thật và ngày nghỉ bù (mục 4.3).
- [ ] **Việc cần kiểm tra** (không phải chờ quyết định): phiên bản thư viện trên Kaggle. `requirements.txt` hiện là bản tạm thời, theo máy local (Python 3.13). Hồng Bảo chạy lệnh kiểm tra trên Kaggle rồi báo lại để cập nhật file.
- [x] **Bước 3:** `make_samples`, `evaluate`, baseline và test (code xong ngày 30/11/2026). Trong đó:
  - [x] `make_samples` tự phát hiện và loại mẫu D = 10/12/2010 dựa vào cột `imputed` (mục 4.2).
  - [x] `evaluate` không tính các giờ có `imputed` khác 0 (mục 4.4).
- [x] Push code bước 1–3 lên `main` (30/11/2026).
- [x] Bàn giao cho Hồng Bảo: đã gửi hướng dẫn (`docs/huong-dan-lam-viec.md`) và báo các thay đổi của bản 13 (01/12/2026).
- [x] **Bước 4:** `notebooks/01_eda.ipynb` (xong ngày 30/11/2026). Kết quả, danh sách ứng viên và 6 hình cho báo cáo đã được duyệt (mục 6).
- [x] Gộp nhánh `eda` vào `main` qua pull request (30/11/2026).
- [x] Kiểm tra quy tắc `is_holiday` và 7 cờ của B trên train: phù hợp, giữ nguyên cả hai (mục 4.3 và 5; chốt ngày 30/11/2026).
- [x] Chốt ngày 30/11/2026: kế hoạch 6 cột ngày đặc biệt, không thêm cờ cần D+1 (mục 4.3); ngân sách 20 cấu hình, thứ tự ablation của A, bỏ nhóm EWMA và luật giữ nhóm cờ (mục 4.5); B dùng cột lịch theo cấu hình cuối của C (mục 5).
- [x] Chốt ngày 30/11/2026 (bản 12): điều kiện 2 của luật giữ nhóm cờ dùng nhóm ngày đặc biệt, ablation của A làm cộng dồn (mục 4.5); "hôm qua là lễ" bật bất kể D có là lễ hay không, cột số ngày lễ giữ số nguyên và không scale (mục 4.3); cột lịch của B theo bảng ở mục 5, có `dayofyear`.
- [x] Chốt ngày 30/11/2026 (bản 13): tên 6 cột, `is_major_holiday` chỉ tính ngày lễ thật (mục 4.3); tên nhóm metric `special_days` / `holiday_or_flag` (mục 4.4); ngưỡng 0,05 điểm phần trăm cho các bước ablation không phải nhóm cờ (mục 4.5).
- [x] **Bước 5:** 6 cột ngày đặc biệt trong `calendar_features`, nhóm metric `special_days` trong `evaluate`, config và test (code xong ngày 30/11/2026, trên nhánh `calendar-flags`).
- [x] Gộp nhánh `calendar-flags` vào `main` (pull request #2, 30/11/2026). Đã báo Hồng Bảo (01/12/2026).
- [x] Chốt cấu hình cuối của C, rồi gửi cấu hình và danh sách cột lịch cho Thanh Tùng (Hồng Bảo, xem mục 5, phần C). Đã thêm `FINAL_MODELS["lstm"]` (cấu hình #14, commit `ad79f6c`, 06/12/2026).
- [x] **Chạy test chính thức** (06/12/2026, trên commit `333f749` của `main`), theo mục 4.5 bản 27: `run_lstm_final.py check`, `run_xgboost.py test`, `run_lstm_final.py test`, `run_baseline.py --log`, mỗi lệnh một lần, đều đạt. Kết quả ở mục 10. Test đã mở nên không chọn lại cấu hình. `TEST_RERUN_REASONS` đang rỗng; muốn chạy lại phải ghi lý do trong docs, thêm vào `TEST_RERUN_REASONS` và commit trước.
- [x] Chốt ngày 05/12/2026 (bản 24): luật số cấu hình mới thay mức tối đa 20, áp dụng cho A, B và C, hồi tố cho 36 cấu hình C đã chạy ngày 03/12/2026 (mục 4.5); B bắt đầu khi cột lịch của C đã cố định (mục 5B). Thanh Tùng chốt.
- [ ] Báo Hồng Bảo luật số cấu hình mới (bản 24) và việc B đã bắt đầu theo cột lịch Bảo báo (Thanh Tùng).
- [ ] Báo Hồng Bảo quyết định bản 25: B không đưa vào so sánh cuối, điều kiện mở test chỉ còn `xgb` và `lstm` (code chung `config/settings.py`); ghi lại ngoại lệ xem metric test của A ngày 03/12/2026 (Thanh Tùng).
- [x] Làm model B theo mục 5B (Thanh Tùng, nhánh `xgboost-raw`). **Dừng sau `tune`** theo quyết định 05/12/2026 (bản 25). Trong đó:
  - [x] Chốt đặc tả B (05/12/2026, bản 24): 180 cột thô, 16 cấu hình, cách chọn cấu hình cuối, importance, cách so A–B và B–C.
  - [x] `config/xgb_raw_settings.py` (cột lịch riêng của B, tách khỏi `XGB_CAL_COLS`; 7 cờ lễ), module feature thô và test.
  - [x] Sửa nhỏ `fit_model` của A, test, và bước chặn so với `predictions/xgb_val_seed42.csv` (#19 seed 42 khớp: cùng `best_iteration`, lệch 0 MW).
  - [x] `xgboost_raw_experiment.py`, `entrypoint/run_xgboost_raw.py` và test. Code được duyệt trước khi chạy (commit `e043c0f`).
  - [x] Chạy `baseline` và `tune`: 16/16 cấu hình trên val (05/12/2026, kết quả ở commit `c60341f`). **Không chạy `final`** (quyết định 05/12/2026, bản 25).
  - [x] Đối chiếu số cấu hình và dòng thời gian của C (mục 4.5 và 8) và sửa các câu "ngân sách 20" cho khớp luật mới, sau khi gộp `lstm` (bản 26).
  - [ ] So cột lịch của B với `FINAL_MODELS["lstm"]` khi có cấu hình này (test `test_calendar_cols_match_final_lstm` giữ nguyên, xử lý khi có `lstm` trong `FINAL_MODELS`).
- [x] Chốt quy tắc giờ có `imputed` khác 0: dùng đầy đủ khi train và early stopping, chỉ loại khi báo cáo metric, áp dụng cho cả hai model (mục 4.5; chốt ngày 30/11/2026).
- [x] Chốt cách chọn cấu hình: theo `overall` MAPE trên val. Early stopping dùng loss của model trên val (mục 4.5; chốt ngày 30/11/2026).
- [x] Chốt: thêm 7 cờ `is_holiday` của các ngày D−1 đến D−7 cho B, để B có cùng thông tin với LSTM (mục 5, phần B; chốt ngày 30/11/2026).
- [ ] **So file sạch giữa các máy:** nếu SHA-256 khác nhau thì so giá trị (index, giá trị tải, `imputed`) trước, rồi mới kết luận là lỗi.
- [x] Phân công (mục 1).
- [x] Chốt quy tắc scale `y`: dùng cùng scaler với cột tải trong `X_seq`, inverse-transform về MW trước khi tạo file dự báo và tính metric (mục 5, phần C; Thanh Tùng chốt ngày 30/11/2026).
- [ ] Sửa notebook `LSTM_PJME_dayahead.ipynb` sau khi có code chung (Hồng Bảo, xem mục 10).
- [ ] Có thêm Ridge (dùng chung feature với A) hay không.
- [x] Chốt ngày 01/12/2026 (bản 15): đặc tả model A (mục 5A), phân bổ 20 cấu hình của A (mục 4.5), ngưỡng "sát nhau" cho A và C. Docs, code và test của A đã được Thanh Tùng duyệt.
- [ ] Làm model A theo mục 5A (Thanh Tùng). Trong đó:
  - [x] Chạy #1 (mốc 5A) ngày 01/12/2026: `overall` MAPE trên val 3,68%, `special_days` 4,24%. Kết quả đã được duyệt.
  - [x] Chạy ablation (#2–5) ngày 01/12/2026. Cấu hình đang giữ là **#3** (5A + 6 cột ngày đặc biệt, target `y`): `overall` MAPE trên val 3,62%, `special_days` 4,16%. Kết quả đã được duyệt.
  - [x] Thanh Tùng chọn **1 thay đổi do quan sát (#6): ứng viên 1**, `load_d1_h_minus1` và `load_d1_h_plus1` (01/12/2026, khai báo trước khi chạy). Lý do được ghi nguyên văn trong `OBSERVED_CHANGES`. Suất còn lại chuyển sang bộ dự phòng (mục 5A), nên #7 là đổi loss, #8–19 là 6 bộ chính và #20 là bộ dự phòng.
  - [x] Chạy #6 ngày 01/12/2026: `overall` MAPE trên val 3,63%, `special_days` 4,06%. **Bị bỏ** vì `overall` không giảm, nên vẫn giữ #3. Kết quả đã được duyệt.
  - [x] Chạy đổi loss và tune (#7–20) ngày 01/12/2026, đã dùng hết 20/20 cấu hình. Tốt nhất ở seed 42 là #19 (`overall` MAPE trên val 3,53%). Các cấu hình "sát nhau" cần chạy thêm seed 43, 44 là #19, #11 và #20. Kết quả đã được duyệt.
  - [x] Chạy `final` ngày 01/12/2026: thêm seed, chọn cấu hình cuối, tính importance và lưu dự báo val. Cấu hình cuối là **#19**: `overall` MAPE trên val 3,536 ± 0,007% qua 3 seed. Kết quả đã được duyệt.
  - [x] **Đã chốt model A:** ghi #19 vào `FINAL_MODELS["xgb"]` (01/12/2026, commit riêng). Lúc đó test vẫn bị chặn vì chưa chốt `xgb-raw` và `lstm` (từ bản 25 chỉ còn chờ `lstm`).
  - [x] Chạy lệnh `curve` ngày 01/12/2026 (commit `899b3e3`): `best_iteration` và `overall` MAPE của cả 3 seed khớp số đã ghi. Kết quả đã được duyệt.
  - [x] Làm `notebooks/xgboost_results.ipynb` với đủ 10 hình (quy tắc ở mục 5A). Notebook đã được duyệt ngày 01/12/2026.
  - [x] Báo Hồng Bảo: chỉ Thanh Tùng sửa `FINAL_MODELS` (mục 4.5; đã báo ngày 01/12/2026).
- [x] Chốt ngày 01/12/2026, trước khi chạy #1: #6–7 chỉ được chọn trong danh sách cố định gồm 3 ứng viên (mục 4.5).
- [x] Báo Hồng Bảo: ngưỡng "sát nhau" áp dụng cho cả C (mục 4.5), và làm C thì không cần `requirements-xgb.txt` (01/12/2026).
- [ ] Mở rộng nếu còn thời gian:
  - (a) Thí nghiệm có nhiệt độ (ví dụ từ Meteostat) cho **cả A và C**, tách khỏi phép so sánh chính.
  - (b) Các ứng viên trong danh sách ở mục 4.5 (tải giờ h±1 của ngày D−1, giờ đỉnh của ngày D−1, chênh lệch đỉnh–đáy) **không dùng ở #6–7**: chỉ thử **sau khi đã chốt A**, và ghi rõ là **ngoài kế hoạch**.

## 10. Trạng thái hiện tại

- Đã có dữ liệu gốc `data/01-raw/PJME_hourly.csv` (từ 30/11/2026). Đã xong bước 1 (`notebooks/00_data_audit.ipynb`), bước 2, code của bước 3, bước 4 (`notebooks/01_eda.ipynb`) và code của bước 5. Tất cả đã có trên `main`. Đã bàn giao cho Hồng Bảo (01/12/2026). **Đang làm model A trên nhánh `xgboost`** (đặc tả ở mục 5A, **đã chốt cấu hình #19, đã chạy `curve`, notebook kết quả A đã xong**). Nhánh `xgboost` đã gộp vào `main` (pull request #3). **Model B đã dừng** (nhánh `xgboost-raw`, đặc tả ở mục 5B): đã chạy `baseline` và `tune` (16/16 cấu hình trên val), không chạy `final`, không đưa vào so sánh cuối (quyết định 05/12/2026, bản 25). Các việc còn lại, gồm các việc chờ Hồng Bảo, xem mục 9.
- Code chung đã có: `config/settings.py`, `src/preprocess.py`, `src/calendar_features.py`, `src/make_samples.py`, `src/evaluate.py`, `entrypoint/run_preprocess.py`, `entrypoint/run_baseline.py` và test trong `tests/`.
- Đã viết code và test của model A trên nhánh `xgboost` (đã duyệt ngày 01/12/2026): `config/xgb_settings.py`, `src/pipelines/xgboost_*.py` và `entrypoint/run_xgboost.py`. Kết quả trên val nằm trong `notebooks/xgboost_results.ipynb`. Code model C đã gộp vào `main` (pull request #4). Code và test của model B: `config/xgb_raw_settings.py`, `src/pipelines/xgboost_raw_*.py` và `entrypoint/run_xgboost_raw.py` (nhánh `xgboost-raw`).
- Đã có dự báo naive cho val và test trong `predictions/`. Đã tính metric trên test qua cổng test chính thức ngày 06/12/2026 (xem cuối mục này). **Ngoại lệ ngày 03/12/2026:** Thanh Tùng cho phép xem metric test của A. A đã chốt từ 01/12/2026 (`FINAL_MODELS["xgb"]`, #19) và không đổi sau đó. C tune ngày 03/12/2026, chọn cấu hình theo val. Đánh giá test chính thức vẫn đi qua cổng test như bình thường. Script trong `.scratch/` cũng tính metric test của seasonal naive. (mục 4.5). `FINAL_MODELS` có `xgb` (#19) và `lstm` (#14, commit `ad79f6c`).
- **Test chính thức (06/12/2026).** Chạy trên commit `333f749` của `main`, mỗi lệnh một lần (mục 4.5, bản 27). Kết quả nằm trong `results/xgb.csv`, `results/lstm.csv`, `results/naive.csv`, `results/<model>_test_metrics.csv` và `predictions/<model>_test_seed<k>.csv`. Mean ± std (`ddof=1`) qua 3 seed:

  | Model | Số dòng | val MAPE (%) | test MAPE (%) | test MAE (MW) | test RMSE (MW) | MAPE năm 2017 (%) |
  |---|---|---|---|---|---|---|
  | A (XGBoost, #19) | 3 seed | 3,5356 ± 0,0071 | 4,0351 ± 0,0140 | 1317,62 ± 4,55 | 1961,11 ± 2,83 | 3,7551 ± 0,0167 |
  | C (LSTM, #14) | 3 seed | 3,2681 ± 0,0173 | 3,8468 ± 0,0176 | 1264,49 ± 4,98 | 1950,37 ± 14,54 | 3,5935 ± 0,0292 |
  | Naive | 1 | 10,2402 | 10,9945 | 3511,97 | 4794,64 | 10,9280 |

  - Test có 579 ngày D (13.893 giờ được tính metric); năm 2017 có 365 ngày (8.758 giờ).
  - **Test đã mở: không chọn lại cấu hình, seed hay feature theo test.** `TEST_RERUN_REASONS` đang rỗng. Muốn chạy lại thì phải ghi lý do trong docs, thêm vào `TEST_RERUN_REASONS` và commit trước (mục 4.5).
- File sạch không nằm trong git. Sau khi clone, chạy `python entrypoint/run_preprocess.py` để tạo. Report in SHA-256 của file sạch để hai máy đối chiếu.
- Notebook `LSTM_PJME_dayahead.ipynb` (chưa đưa vào repo) được viết trước khi có file này, nên **chưa khớp các mục đã chốt**:
  - Tự tiền xử lý riêng, không trừ 1 giờ.
  - Split khác (train đến 07/2016).
  - Dùng thư viện `holidays`.
  - Không có nhánh `X_day`.
  - Chỉ chạy 1 seed.
  - Tên file đầu ra không theo chuẩn.
- Dùng lại được: cách cắt cửa sổ, kiến trúc, callback, learning curve.
- Kết quả MAPE 4,97% trên tập dev cũ **không dùng để so sánh**, vì tính theo cách chia khác.
