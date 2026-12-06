# Hướng dẫn làm việc cho thành viên mới

> Cập nhật: 06/12/2026, theo docs bản 26. Trước mắt dành cho **Hồng Bảo** (model C, LSTM).
>
> File này chỉ tóm tắt. **Nguồn sự thật là [ke-hoach-thuc-nghiem.md](ke-hoach-thuc-nghiem.md)**, trong file này gọi là **KH** (ví dụ "KH 4.2" là mục 4.2). Nếu hai file khác nhau thì làm theo KH và báo lại.

## 1. Bắt đầu trong 15 phút

Các lệnh dưới đây chạy trong PowerShell. Từ bước 2, chạy tại thư mục gốc của repo. Môi trường đã kiểm tra trên máy local: Python 3.13.

- [ ] **Clone repo** (cần được mời vào repo private):
  ```powershell
  git clone https://github.com/thanhtung2006/cs114-PJME PJME
  cd PJME
  ```
- [ ] **Kiểm tra file gốc:**
  ```powershell
  (Get-FileHash data\01-raw\PJME_hourly.csv -Algorithm SHA256).Hash.ToLower()
  ```
  Kết quả phải là `4eb2b16d42bf07ec41ab55cb842191594cb69452725a6d3c0991658a628fde84`. Nếu khác, dừng lại và báo Thanh Tùng. Không sửa file gốc.
- [ ] **Cài thư viện** (phiên bản tạm thời, xem KH 9). Nên dùng môi trường ảo:
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements-dev.txt
  ```
  Nếu Python khác 3.13 và `pip install` báo lỗi thì báo Thanh Tùng, **không tự sửa requirements**.

  `requirements-xgb.txt` (thêm xgboost) **chỉ cần khi làm A hoặc B**. Làm C thì không cần cài; các test cần xgboost sẽ tự được bỏ qua.

  Làm C trên máy local (hoặc chạy `entrypoint/run_lstm_final.py`) thì cài thêm `requirements-lstm.txt`: TensorFlow 2.21.0 và Keras 3.13.2 (đúng phiên bản lúc train C), scikit-learn 1.7.2.
- [ ] **Tạo file sạch** (file này không có trong git):
  ```powershell
  python entrypoint/run_preprocess.py
  ```
  Dòng cuối phải in `ac7ca17a65038ebb4d84daff4a8582bfbe288b61c2c975b1c25448899d6ad54f`. **Nếu khác, chưa phải là lỗi.** Cách ghi số có thể khác nhau giữa các phiên bản thư viện, nên hãy so giá trị trước. Xin Thanh Tùng file sạch, đặt ngoài repo, rồi chạy đoạn Python sau tại thư mục gốc của repo:
  ```python
  import pandas as pd
  from src.preprocess import load_clean

  # So cả index, giá trị tải và cột imputed; không báo lỗi nghĩa là giống nhau
  pd.testing.assert_frame_equal(load_clean(), load_clean("<đường dẫn file của Thanh Tùng>"), check_exact=True)
  ```
  Nếu đoạn này báo lỗi thì mới là dữ liệu khác nhau. Khi đó, dừng lại và báo Thanh Tùng.
- [ ] **Chạy test:** `python -m pytest`. Tất cả phải đạt.
- [ ] **Đọc tài liệu:** [CLAUDE.md](../CLAUDE.md), rồi KH 3, 4.1–4.5, 5 (phần C), 6, 7 (quy ước git), 9 và 10.

## 2. Chạy trên Kaggle

> **Phần này chưa được chạy thử trên Kaggle.** Nếu có bước nào không đúng, báo lại để sửa.

**Đưa repo lên Kaggle**, chọn một trong hai cách:
- **Cách A, upload làm dataset** (đơn giản hơn, không cần token):
  1. Commit hết thay đổi, rồi chạy tại thư mục gốc của repo trên máy local:
     ```powershell
     git archive --format=zip -o ..\pjme.zip HEAD
     git rev-parse HEAD
     ```
     Lệnh thứ hai in commit hash, dùng cho `PJME_GIT_COMMIT` ở dưới.
  2. Upload `pjme.zip` thành dataset **private**, rồi thêm vào notebook.
  3. Mỗi khi code thay đổi, upload phiên bản mới và cập nhật commit hash.
- **Cách B, `git clone`:** bật Internet và clone vào `/kaggle/working/PJME`. Repo là private nên cần token GitHub:
  - Lưu token trong **Kaggle Secrets**. Không viết token vào notebook, vào URL clone hay output.
  - Token chỉ nên có quyền đọc repo này. Nếu không tạo được token giới hạn như vậy thì dùng cách A.

**Cell đầu tiên của notebook.** Biến môi trường phải được đặt **trước khi** import `config`:
```python
import os
import sys
from pathlib import Path

REPO = Path("<thư mục chứa config/ và src/>")   # cách A: copy đường dẫn trong panel Data
os.environ["PJME_GIT_COMMIT"] = "<commit hash>"  # cần cho cách A vì không có .git
# Chỉ đặt hai biến dưới đây nếu đường dẫn tự chọn không đúng:
# os.environ["PJME_RAW_CSV"] = "<đường dẫn PJME_hourly.csv>"
# os.environ["PJME_OUTPUT_ROOT"] = "/kaggle/working/PJME"

sys.path.insert(0, str(REPO))
from config import settings as cfg

print(cfg.RAW_CSV, cfg.OUTPUT_ROOT, sep="\n")    # kiểm tra trước khi chạy tiếp
```

| Biến môi trường | Dùng để | Nếu không đặt |
|---|---|---|
| `PJME_RAW_CSV` | Chọn file gốc | Dùng file trong repo. Nếu repo không có thì tìm trong `/kaggle/input`, phải có đúng 1 file |
| `PJME_OUTPUT_ROOT` | Chọn thư mục kết quả | Cách A: `/kaggle/working/PJME`. Cách B: thư mục repo vừa clone |
| `PJME_GIT_COMMIT` | Ghi commit vào file kết quả khi không đọc được git | Ghi `unknown` và cảnh báo |

File sạch, `predictions/` và `results/` đều nằm trong `cfg.OUTPUT_ROOT`, tức là trong **`/kaggle/working`**. `/kaggle/input` chỉ đọc. Khi chạy xong, tải `predictions/` và `results/lstm.csv` về để đưa vào nhánh `lstm`. Nếu nhánh đã có `results/lstm.csv`, **chỉ thêm các dòng mới vào cuối file**, không thay cả file.

**Kiểm tra môi trường** (chạy trước khi cài bất cứ thứ gì, trên loại máy GPU sẽ dùng, rồi gửi kết quả cho Thanh Tùng):
```python
!python --version
!pip list 2>/dev/null | grep -iE "^(numpy|pandas|matplotlib|pytest|tensorflow|keras|scikit-learn) "
!pip check
!pip install --dry-run -r "{REPO}/requirements.txt"
!nvidia-smi
```
- **KHÔNG cài đè thư viện nếu có nguy cơ làm hỏng TensorFlow.** Nếu dòng `Would install` có `numpy`, `pandas` hay gói nào TensorFlow đang dùng thì **không cài**, hãy báo Thanh Tùng.
- **Thử với thư viện có sẵn trước.** Nếu preprocess và pytest đều đạt thì không cần cài thêm gì.
- Không cài `requirements-dev.txt` trên Kaggle, vì có thể làm hỏng kernel. `requirements-xgb.txt` cũng không cần khi làm C. `requirements-lstm.txt` ghi đúng phiên bản TensorFlow và Keras lúc train C trên Kaggle; trên Kaggle chỉ dùng file này để đối chiếu phiên bản, không cài đè.

```python
!python "{REPO}/entrypoint/run_preprocess.py"
!cd "{REPO}" && python -m pytest -q -p no:cacheprovider
```

## 3. Thông tin dùng chung

Luôn lấy giá trị từ `config/settings.py` (`cfg`), **không gõ lại trong code**. Bảng này chỉ để tra nhanh.

| Nội dung | Giá trị | Nguồn |
|---|---|---|
| Split theo ngày D, sau khi loại | Train 08/01/2002–31/12/2015: **5.093 ngày** · Val 2016: **366** · Test 01/01/2017–02/08/2018: **579** | `cfg.SPLITS`, KH 4.2 |
| Ngày bị loại (13, đều thuộc train) | 29/10–09/11/2012 (12 ngày): ngày D hoặc input chạm giai đoạn Sandy · 10/12/2010: input có giờ được nội suy từ 00:00 ngày D (rò rỉ) | `get_target_days`, KH 4.2 |
| Giai đoạn Sandy | 29/10/2012 00:00 → 02/11/2012 23:00, giữ nguyên giá trị | `cfg.SANDY_START`, `cfg.SANDY_END`, KH 4.1 |
| File sạch | `datetime` (nhãn **đã trừ 1 giờ**), `PJME_MW`, `imputed` (0 = gốc, 1 = nội suy, 2 = gộp trung bình). **`imputed` KHÔNG phải feature** | `cfg.CLEAN_CSV`, KH 4.1 |
| Ngày lễ | `is_holiday = 1` nếu là ngày lễ thật **hoặc** ngày nghỉ bù | `make_calendar_features`, KH 4.3 |
| Cột lịch cho LSTM | `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `doy_sin`, `doy_cos`, `is_weekend`, `is_holiday` | `cfg.LSTM_CAL_COLS`, KH 4.3 |
| Cột ngày đặc biệt | `is_prev_holiday`, `is_after_thanksgiving`, `is_dec24`, `is_dec26_31`, `is_major_holiday`, `n_holidays_prev7`. C **được quyền** thêm vào `X_day` (xem mục 5) | `cfg.CAL_FLAG_COLS`, KH 4.3 |
| Số cấu hình | Không còn mức tối đa chung: khai báo trước khi chạy (KH bản 24). A: 20 theo luật cũ; **C: 36** (03/12/2026, hợp thức hóa hồi tố); B: dừng sau 16, không đưa vào so sánh cuối (xem mục 5) | KH 4.5 |
| Lookback / horizon | 168 giờ (kết thúc lúc 23:00 ngày D−1) / 24 giờ của ngày D | `cfg.LOOKBACK`, `cfg.HORIZON`, KH 4.3 |
| Seed | Khi tune: 42 · Cấu hình cuối của LSTM: 42, 43, 44 | `cfg.SEED`, `cfg.FINAL_SEEDS`, KH 4.5 |

## 4. Cách dùng code chung

| Hàm | Dùng để |
|---|---|
| `preprocess.load_clean()` | Đọc và kiểm tra file sạch |
| `calendar_features.make_calendar_features(index)` | Tạo 18 cột lịch từ nhãn đã trừ 1 giờ. **Luôn chọn cột theo tên, không lấy toàn bộ cột** |
| `make_samples.get_target_days(clean)` | Lấy ngày D của từng tập (`.days["train"]`…) và bảng ngày bị loại (`.excluded`) |
| `make_samples.make_windows(clean, days)` | Cắt `X_raw` (N, 168) và `y` (N, 24), đơn vị MW **chưa scale**, kèm `input_index` và `target_index` |
| `make_samples.to_predictions(target_index, y_pred, clean)` | Đổi dự báo (N, 24) **ở MW** thành bảng `datetime, y_true, y_pred` |
| `evaluate.check_predictions(pred, split, clean)` | Kiểm tra bảng dự báo, không tính metric |
| `evaluate.save_predictions(pred, model, split, clean, seed)` | Kiểm tra rồi ghi file dự báo đúng tên |
| `evaluate.evaluate(pred, split, clean)` | Tính metric theo các nhóm ở KH 4.4. **Test đang bị chặn** (KH 4.5) |
| `evaluate.log_result(...)` | Thêm 1 dòng vào `results/<model>.csv` |
| `evaluate.load_all_results()` | Gộp kết quả của mọi model để làm báo cáo |

Các module trên đều nằm trong `src/`. Ví dụ một lần chạy LSTM, **chỉ dùng train và val**. Trên máy local, chạy tại thư mục gốc của repo; trên Kaggle, chạy sau cell đầu tiên ở mục 2. `train_lstm` là hàm Bảo tự viết trong `src/pipelines/lstm_*.py`:

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler  # có trong requirements-lstm.txt

from config import settings as cfg
from src.calendar_features import make_calendar_features
from src.evaluate import check_predictions, evaluate, log_result, save_predictions
from src.make_samples import get_target_days, make_windows, to_predictions
from src.preprocess import load_clean

# 1. Đọc dữ liệu, tạo mẫu
clean = load_clean()
days = get_target_days(clean).days
train = make_windows(clean, days["train"])
val = make_windows(clean, days["val"])

# 2. Scaler: chỉ cột tải, fit trên các giờ train, trừ giai đoạn Sandy (KH 5C)
in_train = clean.index <= cfg.TRAIN_END + pd.Timedelta(hours=23)  # TRAIN_END là ngày D
in_sandy = (clean.index >= cfg.SANDY_START) & (clean.index <= cfg.SANDY_END)
scaler = StandardScaler().fit(clean.loc[in_train & ~in_sandy, [cfg.LOAD_COL]].to_numpy())


def scale(mw):
    return scaler.transform(mw.reshape(-1, 1)).reshape(mw.shape)


def unscale(scaled):
    return scaler.inverse_transform(np.asarray(scaled).reshape(-1, 1)).reshape(scaled.shape)


# 3. Input: lấy feature lịch theo nhãn thời gian, chỉ CHỌN cột, không biến đổi.
#    Cách chia cột dưới đây chỉ là ví dụ theo thiết kế ban đầu ở KH 5C, Bảo tự quyết định.
SEQ_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday"]
DAY_COLS = ["dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend", "is_holiday"]
# Nếu dùng cột ngày đặc biệt thì chỉ thêm vào DAY_COLS, ví dụ: DAY_COLS += cfg.CAL_FLAG_COLS
assert set(SEQ_COLS) <= set(cfg.LSTM_CAL_COLS)
assert set(DAY_COLS) <= set(cfg.LSTM_CAL_COLS + cfg.CAL_FLAG_COLS)
features = make_calendar_features(clean.index)


def make_inputs(windows):
    seq = features.loc[windows.input_index.ravel(), SEQ_COLS].to_numpy()
    seq = seq.reshape(*windows.input_index.shape, -1)
    X_seq = np.concatenate([scale(windows.X_raw)[..., None], seq], axis=-1)  # (N, 168, 1 + số cột)
    X_day = features.loc[windows.target_index[:, 0], DAY_COLS].to_numpy()    # (N, số cột)
    return X_seq, X_day


# 4. Model (Bảo tự viết): train trên train, early stopping theo loss trên val
# Mọi tham số đã tune, kể cả loss và bộ cột lịch; không gồm seed
config = {"units": 64, "loss": "mae", "seq_cols": SEQ_COLS, "day_cols": DAY_COLS}
model, train_seconds = train_lstm(
    make_inputs(train), scale(train.y), make_inputs(val), scale(val.y), config, seed=cfg.SEED
)

# 5. Đưa dự báo về MW, kiểm tra và tính metric trên val
pred = to_predictions(val.target_index, unscale(model.predict(make_inputs(val))), clean)
check_predictions(pred, "val", clean)
val_metrics = evaluate(pred, "val", clean)
print(val_metrics[val_metrics["group"] == "overall"])  # chọn cấu hình theo overall MAPE

# 6. Ghi kết quả
log_result(
    "lstm", config, val_metrics, loss=config["loss"], seed=cfg.SEED,
    n_configs=1,  # số cấu hình đã thử tính đến lúc này (khai báo trước, KH 4.5)
    train_seconds=train_seconds, hardware="Kaggle GPU",
)

# 7. Chỉ khi đã chọn xong cấu hình: lưu file dự báo, mỗi seed một file (chạy lại sẽ ghi đè)
save_predictions(pred, "lstm", "val", clean, seed=cfg.SEED)  # predictions/lstm_val_seed42.csv
```

## 5. Quy tắc riêng cho LSTM (KH 5C và 4.5)

- **Scaler:** dùng `StandardScaler`, **chỉ cho cột tải**. Fit trên mọi giờ đến hết 31/12/2015 23:00, **trừ 120 giờ Sandy**. Các giờ từ 03/11 đến 09/11/2012 vẫn được dùng để fit.
- **Scale `y` (đã chốt):** `y` dùng cùng scaler với cột tải trong `X_seq`. Dự báo phải được inverse-transform về MW **trước khi tạo file dự báo và tính metric**.
- **Cột lịch:** Bảo quyết định cách chia 8 cột của `cfg.LSTM_CAL_COLS` vào `X_seq` và `X_day`. **Chỉ được chọn cột, không được biến đổi.**
- **6 cột ngày đặc biệt** (`cfg.CAL_FLAG_COLS`, định nghĩa ở KH 4.3). Bảo **được quyền** dùng, không bắt buộc:
  - **Chỉ thêm vào `X_day`, không thêm vào `X_seq`.** Chọn cột theo tên, không tự tạo cột tương tự. Mỗi bộ cột khác nhau tính là một cấu hình.
  - Các cột chỉ cần lịch của ngày D và các ngày trước đó. `is_prev_holiday` là `is_holiday` của D−1, bật bất kể D có là lễ hay không. `is_major_holiday` chỉ tính ngày lễ thật của Năm mới, Tạ ơn và Giáng sinh, không tính nghỉ bù.
  - `n_holidays_prev7` không phải cờ 0/1 (giá trị 0–2 trong train và val). **Giữ số nguyên, không scale.**
  - **Để có các cột này:** nhánh `calendar-flags` đã được gộp vào `main` (pull request #2). Hãy gộp `main` mới nhất vào nhánh `lstm`. Nếu dùng cách A trên Kaggle thì upload phiên bản mới và cập nhật `PJME_GIT_COMMIT`.
- **Nhóm metric ngày đặc biệt:** `evaluate` trả về thêm dòng `special_days` / `holiday_or_flag`, gồm các ngày là lễ hoặc có ít nhất 1 trong 5 cờ bật (không tính `n_holidays_prev7`). Val có 26 ngày. A dùng nhóm này trong luật giữ nhóm cờ. C vẫn chọn cấu hình theo `overall` MAPE (KH 4.4, 4.5).
- **B dùng cột lịch theo C:** model B (XGBoost-raw) dùng các cột dạng thô tương ứng với cột lịch của cấu hình LSTM cuối (ví dụ `doy_sin/cos` → `dayofyear`), kể cả các cột ngày đặc biệt nếu C dùng. B bắt đầu khi cột lịch của C đã cố định. Bảo đã báo danh sách cột lịch ngày 05/12/2026, và B dùng theo danh sách này. **Từ 05/12/2026, B không đưa vào so sánh cuối** (KH 5B), nên không cần báo thay đổi cột lịch cho B nữa.
- **Loss:** chọn MSE hoặc MAE khi tune trên val, và ghi rõ lựa chọn cuối.
- **Chọn cấu hình:** theo `overall` MAPE trên val. **Early stopping** dùng loss của model trên val. **Không retrain** trên train+val.
- **Seed:** khi tune dùng seed 42.
  - Nếu 2–3 cấu hình tốt nhất có MAPE trên val sát nhau, chạy lại các cấu hình đó với seed 42, 43, 44, rồi chọn theo MAPE trung bình.
  - **"Sát nhau"** (áp dụng cho A và C): `overall` MAPE trên val (seed 42) cách cấu hình tốt nhất **không quá 0,05 điểm phần trăm**. Trong code, so `MAPE − MAPE_tốt_nhất ≤ 0,05 + 1e-9`. Lấy tối đa 3 cấu hình, tính cả cấu hình tốt nhất. Nếu chỉ có cấu hình tốt nhất thì chọn luôn cấu hình đó, không cần chạy thêm seed để chọn (KH 4.5).
  - Cấu hình cuối chạy đủ seed 42, 43, 44, báo cáo mean ± std.
  - **Dự báo test của C** (KH 4.5, bản 26): dùng trọng số đã lưu của 3 seed, không train lại. Báo metric của từng seed và mean ± std qua 3 seed, không lấy trung bình dự báo của các seed.
  - Kiểm tra trọng số đã lưu (chỉ val, không ghi file): `python entrypoint/run_lstm_final.py check`. Test chính thức (`... test`, KH 4.5 bản 27) chỉ chạy một lần, sau khi đã chốt cả A và C.
- **Số cấu hình của C: 36** (chạy ngày 03/12/2026, khi mức tối đa còn là 20; được hợp thức hóa hồi tố theo luật mới ở dưới), tính cả việc thử các bộ cột lịch, tune tham số và loss.
  - Đếm theo cấu hình, không đếm theo số lần train. Chạy lại cùng cấu hình với seed khác thì không tính thêm.
  - Ghi dải tham số và **số cấu hình** đã thử (`n_configs` của `log_result`). Bộ cột lịch cũng phải có trong `config`.
- **Luật số cấu hình mới (05/12/2026, KH bản 24, thay mức tối đa 20 ở trên, áp dụng cho A, B và C; với C áp dụng hồi tố cho 36 cấu hình đã chạy ngày 03/12/2026):** không còn mức tối đa chung. Trước khi chạy, khai báo trong KH không gian tìm kiếm, thứ tự chạy và số cấu hình dự kiến. Muốn chạy thêm thì sửa khai báo trước. **Mọi lần chạy trên val, kể cả chạy thử, đều phải ghi bằng `log_result`.** Báo cáo nêu số cấu hình của A và C (KH 4.5; B không đưa vào báo cáo, KH bản 25).
- **Giờ imputed:** vẫn dùng trong loss khi train và early stopping. Chỉ bị loại khi báo metric (`evaluate` tự làm).
- **Tên file dự báo:** `predictions/lstm_<split>_seed<k>.csv`, với `<split>` là `val` hoặc `test` (KH 4.4). Dùng `save_predictions`, không tự đặt tên.

## 6. Làm việc với git (KH 7, Quy ước git)

- **Nhánh riêng:** Bảo dùng nhánh `lstm`, Thanh Tùng dùng nhánh `xgboost`. Việc chung có thể làm trên nhánh riêng theo chủ đề (ví dụ `eda`). Chỉ gộp vào `main` qua pull request.
  ```powershell
  git switch -c lstm             # chỉ lần đầu
  git push -u origin lstm
  ```
  Trước khi tạo pull request, commit hết thay đổi trên nhánh `lstm`, lấy `main` mới nhất rồi chạy lại test:
  ```powershell
  git fetch origin
  git merge origin/main
  python -m pytest
  git push
  ```
- **Code chung:** không tự sửa `config/` và các file trong `src/` (trừ `src/pipelines/`). Nếu cần sửa thì đề xuất. Thanh Tùng chốt và cập nhật KH **trước khi** sửa code.
- **`FINAL_MODELS` trong `config/settings.py`: chỉ Thanh Tùng sửa.** Khi chốt C, Bảo gửi cấu hình cuối cho Thanh Tùng để thêm vào, **không tự sửa phần này**, kể cả trên nhánh `lstm` (KH 4.5).
- **Chỗ đặt file:** code LSTM ở `src/pipelines/lstm_*.py`, notebook ở `notebooks/lstm_*.ipynb`. Hai người không cùng sửa một notebook.
- **Không commit** file dữ liệu trong `data/02-preprocessed/`.
- **Commit message:** không thêm dòng Co-Authored-By. Nếu dùng coding agent, nhắc agent quy tắc này.

## 7. Checklist trước khi báo kết quả

- [ ] `check_predictions` đạt cho mọi file dự báo.
- [ ] Mọi metric đều lấy từ `evaluate`, không tự tính.
- [ ] Mỗi lần chạy (mỗi cấu hình, mỗi seed) đã ghi 1 dòng vào `results/lstm.csv` bằng `log_result`. Không sửa dòng cũ.
- [ ] Cột `git_commit` là commit của code đã chạy, không phải `unknown` và không có `-dirty`. Nên commit code trước khi chạy chính thức.
- [ ] Cấu hình cuối đã chạy đủ 3 seed (42, 43, 44).
- [ ] **Chưa xem test khi chưa chốt model.** Chỉ mở test khi `cfg.FINAL_MODELS` đã có **cả A và C** (`xgb`, `lstm`). Không tự tính metric trên test bằng cách khác. Khi chốt LSTM, gửi cấu hình cuối, gồm cả danh sách cột lịch, cho Thanh Tùng để thêm vào `FINAL_MODELS`. **Không tự sửa `FINAL_MODELS`** (KH 4.5).

## 8. Việc đang chờ Bảo

- [ ] Chạy các lệnh kiểm tra môi trường Kaggle ở mục 2 và gửi kết quả (KH 9).
- [ ] Xem định nghĩa 6 cột ngày đặc biệt (KH 4.3) và lấy code mới (mục 5). Nếu thấy chỗ nào không phù hợp với LSTM thì báo Thanh Tùng.
- [ ] Sửa notebook LSTM cũ (`LSTM_PJME_dayahead.ipynb`) theo code chung, rồi lưu thành `notebooks/lstm_*.ipynb`. Những chỗ chưa khớp được liệt kê ở KH 10. **Không** dùng MAPE 4,97% cũ để so sánh.
