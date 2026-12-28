# HocMay_DoBaChien_12424TN
Project 14: xác suất thu nhập >50K và kiểm toán sai lệch.
Logistic Regression là baseline, so sánh với Gaussian Naive Bayes.

## Chạy (Python 3.12+), mở Terminal tại thư mục gốc
    python -m venv .venv
    .venv\Scripts\activate           (macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    python download_dataset.py       # 1. tải dữ liệu
    python -m src.data               # 2. làm sạch, chia 60/20/20
    python -m src.eda                # 3. trực quan hóa
    python -m src.train              # 4. mất cân bằng, huấn luyện, chọn ngưỡng
    python -m src.evaluate           # 5. đánh giá test, theo nhóm
    python app/app.py                # 6. web tại http://127.0.0.1:5001
    python -m pytest                 # kiểm thử

## API
POST /api/demo-score, gửi JSON đủ các trường:

    {"age": 35, "education_num": 13, "capital_gain": 0, "capital_loss": 0,
     "hours_per_week": 40, "workclass": "Private", "marital_status": "Never-married",
     "occupation": "Prof-specialty", "relationship": "Not-in-family",
     "native_country": "United-States"}

Trả về probability, threshold, predicted, model, warning.
Lỗi 400: không phải JSON object. Lỗi 422: thiếu, thừa hoặc ngoài miền.

## Quy tắc chống rò rỉ
Chia tập trước; tiền xử lý chỉ fit trên train; tham số và ngưỡng chọn trên validation;
test chỉ để báo cáo. random_state = 42.

## Dữ liệu
- Nguồn chính thức: UCI Adult, https://archive.ics.uci.edu/dataset/2/adult
  (DOI 10.24432/C5XW20), giấy phép CC BY 4.0.
- Tệp dùng: bản sao adult-all.csv (github.com/jbrownlee/Datasets), tải ngày 28/12/2026,
  48.842 dòng, SHA256 ghi trong download_dataset.py. Được chia lại có kiểm soát.
- Trích dẫn: Becker, B. & Kohavi, R. (1996). Adult. UCI Machine Learning Repository.

| Biến | Kiểu | Ý nghĩa / đơn vị | Vai trò |
|---|---|---|---|
| age | số | năm | feature |
| education_num | số | bậc học | feature |
| capital_gain, capital_loss | số | USD | feature |
| hours_per_week | số | giờ/tuần | feature |
| workclass, occupation | chữ | loại việc làm, nghề | feature |
| marital_status, relationship | chữ | hôn nhân, vai trò trong gia đình | feature |
| native_country | chữ | quốc gia gốc | feature |
| sex, race | chữ | giới tính, chủng tộc | nhạy cảm (2 cấu hình, luôn audit) |
| fnlwgt, education | số, chữ | trọng số điều tra, tên bậc học | không dùng |
| income | chữ | <=50K / >50K | target |

Các biến được xem là có sẵn tại thời điểm điều tra, cùng lúc với nhãn.

