# PJME — Dự báo phụ tải điện ngày hôm sau

Đồ án môn **CS114 – Machine Learning** dự báo phụ tải điện theo giờ cho vùng **PJM East (PJME)**. Vào cuối mỗi ngày, mô hình dùng dữ liệu phụ tải của 168 giờ trước đó và thông tin lịch để dự báo 24 giờ của ngày hôm sau.

## Dữ liệu và mô hình

Repo dùng dữ liệu phụ tải theo giờ (MW), chia theo thời gian với tập huấn luyện từ 2002 đến 2015, tập validation là năm 2016 và tập test từ 01/01/2017 đến 02/08/2018. [Tệp PJME_hourly.csv](data/01-raw/PJME_hourly.csv) · [Bộ dữ liệu Hourly Energy Consumption trên Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)

- **Seasonal Naive** lấy phụ tải cùng giờ của tuần trước làm mốc so sánh.
- **XGBoost** dự báo từ các đặc trưng thiết kế thủ công như phụ tải trễ 24, 48 và 168 giờ, thống kê phụ tải và thông tin lịch.
- **LSTM** học từ chuỗi phụ tải 168 giờ và đặc trưng lịch, rồi dự báo cùng lúc 24 giá trị.
- **XGBoost-raw** là biến thể thử nghiệm trên tập validation, dùng trực tiếp 168 giá trị phụ tải và đặc trưng lịch.

## Kết quả trên tập test

Bảng tổng hợp trên 13.893 giờ có số đo gốc trong 579 ngày. Các chỉ số của XGBoost và LSTM được trình bày theo dạng trung bình ± độ lệch chuẩn mẫu qua ba seed (42, 43, 44). MAPE là chỉ số đánh giá chính.

| Mô hình | MAPE (%) ↓ | MAE (MW) ↓ | RMSE (MW) ↓ |
| --- | ---: | ---: | ---: |
| [Seasonal Naive](results/naive_test_metrics.csv) | 10,995 | 3.511,97 | 4.794,64 |
| [XGBoost](results/xgb_test_metrics.csv) | 4,035 ± 0,014 | 1.317,62 ± 4,55 | 1.961,11 ± 2,83 |
| [LSTM](results/lstm_test_metrics.csv) | **3,847 ± 0,018** | **1.264,49 ± 4,98** | **1.950,37 ± 14,54** |

LSTM đạt sai số trung bình thấp nhất trên cả ba chỉ số. Các tệp CSV trong bảng chứa kết quả chi tiết theo giờ trong ngày, mùa và nhóm ngày. Dự báo theo từng giờ có trong [predictions/](predictions/).

## Cấu trúc thư mục

```text
.
├── config/                  # Cấu hình dữ liệu, mô hình và thực nghiệm
├── data/
│   ├── 01-raw/              # Dữ liệu PJME gốc
│   └── 02-preprocessed/     # Nơi lưu dữ liệu sau tiền xử lý
├── entrypoint/              # Script tiền xử lý, dự báo và đánh giá
├── notebooks/               # Khám phá dữ liệu, thử nghiệm LSTM và phân tích XGBoost
├── predictions/             # Dự báo theo giờ trên tập validation và test
├── results/
│   ├── figures/             # Biểu đồ dữ liệu và phân tích mô hình
│   └── *.csv                # Chỉ số đánh giá và nhật ký thực nghiệm
├── src/                     # Tiền xử lý, đặc trưng lịch, tạo mẫu và tính chỉ số
│   └── pipelines/           # Mã huấn luyện và dự báo của các mô hình
├── tests/                   # Kiểm thử tự động
└── requirements*.txt        # Thư viện dùng chung và theo từng mô hình
```

## Công cụ và thư viện

- **Python 3.13, NumPy và pandas** để xử lý chuỗi thời gian và tính chỉ số.
- **XGBoost** cho mô hình cây tăng cường, **TensorFlow/Keras** cho LSTM và **scikit-learn** để chuẩn hóa dữ liệu đầu vào của LSTM.
- **Jupyter Notebook và Matplotlib** để khám phá dữ liệu và trực quan hóa kết quả. **pytest** dùng cho kiểm thử tự động.

## Chạy nhanh

Từ thư mục gốc của repo, dùng Python 3.13 để cài thư viện dùng chung, tiền xử lý dữ liệu có sẵn và chạy baseline.

```bash
python -m pip install -r requirements.txt
python entrypoint/run_preprocess.py
python entrypoint/run_baseline.py
```

Lệnh baseline tạo lại các tệp dự báo trên tập validation và test, đồng thời in chỉ số trên tập validation. Các tệp cài đặt bổ sung dành cho từng trường hợp có sẵn. [XGBoost](requirements-xgb.txt) · [LSTM](requirements-lstm.txt) · [Jupyter trên máy local](requirements-dev.txt)

## Thành viên

- **Thanh Tùng** — Kiểm tra dữ liệu, EDA, mã dùng chung, baseline và các biến thể XGBoost.
- **Hồng Bảo** — LSTM.
