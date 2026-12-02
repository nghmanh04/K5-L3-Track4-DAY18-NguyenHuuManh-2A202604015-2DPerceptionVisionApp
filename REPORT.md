# TrayCheck · Kiểm đếm linh kiện trên khay 3×3

**Bài cá nhân:** Nguyễn Hữu Mạnh · 2A202604015

## 1. Ý tưởng

TrayCheck giúp người đóng gói kiểm tra khay đựng đai ốc ở trạm chụp cố định. Người dùng nhập số linh kiện cần giao, app hiển thị số ngăn có linh kiện và gợi ý bổ sung, lấy bớt hoặc chuyển khay. Mỗi ngăn chứa tối đa một linh kiện. Mục tiêu của bản thử nghiệm là đếm chính xác ít nhất 90% số khay ở các nguồn mô phỏng chưa thấy trong train và validation. Một khay được tính đúng khi tổng dự đoán bằng tổng nhãn thật.

## 2. Dữ liệu (data card)

Tự tạo 264 ảnh PNG xám 240×240 bằng Pillow với khay, nền, đai ốc lục giác, vết xước và nhiễu sáng mô phỏng. Mỗi nguồn có seed riêng và cấu hình cố định cho độ sáng mặt khay, độ sáng lòng ngăn, hướng thay đổi ánh sáng và độ mờ. Trong từng nguồn, số lượng và vị trí linh kiện thay đổi theo ảnh. Nhãn nhị phân của chín ngăn được lấy trực tiếp từ danh sách vị trí mà bộ sinh dùng để vẽ, theo thứ tự trái sang phải và trên xuống dưới.

| Tập | Ảnh | Nguồn |
| --- | ---: | --- |
| Train | 144 | slate, stone, graphite, silver, steel, ash |
| Validation | 48 | cement, pewter |
| Test | 72 | dust, mist, charcoal |

Toàn bộ ảnh của từng nguồn nằm chung một tập. Script audit kiểm tra đường dẫn, định dạng nhãn, số lượng và SHA-256 của cả 264 ảnh, đồng thời xuất bảng ảnh tô viền theo nhãn. Đã rà cả 72 ảnh test trên ba bảng và đối chiếu vị trí đai ốc với viền xanh. Việc soát nhãn diễn ra trước khi train. Thuật toán huấn luyện chỉ nạp train và validation.

Bộ dữ liệu không dùng ảnh bên ngoài và không chứa dữ liệu cá nhân. Ảnh cùng nhãn tổng hợp được chia sẻ theo CC BY 4.0. [Bộ dữ liệu](dataset/trays.zip) · [Mô tả nguồn và nhãn](dataset/README.md)

## 3. Model và train

Train hồi quy logistic từ trọng số 0 để phân loại từng ngăn. Với ảnh đã căn sẵn, mỗi ngăn có tâm cố định. Sáu đặc trưng mô tả mức sáng tương đối so với viền ngăn và cường độ biên. Các đặc trưng này giúp nhận ra bề mặt sáng và biên của linh kiện khi nền khay thay đổi. Mean và độ lệch chuẩn chỉ được tính từ train. Mô hình nhỏ, chạy được trên CPU và có thể kiểm tra trực tiếp từng trọng số.

Chạy 100 epoch, gradient descent toàn tập, learning rate 0,15 và L2 0,01. Một lượt train và chọn ngưỡng mất khoảng một giây trên CPU laptop Windows với Python 3.12.10. Chọn epoch 100 theo log loss validation thấp nhất trong 100 epoch (0,106820). Dò ngưỡng từ 0,10 đến 0,90 với bước 0,05. Chọn ngưỡng 0,15 theo chi phí `2 × FP + FN`, vì một ngăn trống bị tính là đầy có thể khiến người đóng gói giao thiếu. Khi bằng chi phí, ưu tiên nhiều khay đúng cả sơ đồ ngăn hơn, rồi chọn ngưỡng gần 0,50 hơn. Tại ngưỡng đã chọn, validation có 0 FP, 3 FN và 45/48 khay đếm đúng. [Log train](docs/train-log.csv) · [Bảng ngưỡng validation](docs/val-thresholds.csv) · [Checkpoint và cấu hình](models/final.json)

## 4. Đo trung thực

Kết quả test: Exact Count Accuracy = 0.986111 (71/72 khay)

Đo trên 72 ảnh từ ba nguồn test với checkpoint epoch 100 và ngưỡng 0,15 đã chốt trên validation. Kết quả đạt mục tiêu 90% của bản mô phỏng. Sai số tuyệt đối trung bình là 0,013889 linh kiện mỗi khay. Kết quả theo ngăn là TP 287, TN 360, FP 0 và FN 1 trên 648 ngăn. Chính xác toàn bộ sơ đồ ngăn cũng là 71/72. [Log test và SHA-256 checkpoint](docs/test-metrics.txt) · [Dự đoán từng ảnh và từng ngăn](docs/test-predictions.csv)

Có đúng **một lỗi** trên test. Ảnh `mist-14.png` có bốn linh kiện, nhưng mô hình bỏ sót ngăn 1 ở góc trên trái. Điểm của ngăn là 0,148611, ngay dưới ngưỡng 0,15. Đai ốc trong ngăn này gần màu nền và bị nhòe, nên đặc trưng độ tương phản và biên ít rõ hơn các linh kiện sáng. Khi mục tiêu là bốn, app báo `ADD` và yêu cầu thêm một linh kiện dù khay đã đủ.

![Ảnh lỗi mist-14, ngăn bỏ sót có viền cam](docs/errors/mist-14.png)

Ba nguồn test có thông số và seed riêng nhưng vẫn dùng cùng bộ sinh với train. Kết quả phản ánh khả năng tổng quát trong mô phỏng với hình học cố định. Độ chính xác trên ảnh camera thực tế chưa được đo.

## 5. App

CLI nạp checkpoint, dự đoán ngăn có linh kiện, cộng số ngăn rồi đối chiếu với mục tiêu từ 0 đến 9. Kết quả `ADD` báo số cần bổ sung, `REMOVE` báo số cần lấy bớt, `READY` báo đã đủ theo dự đoán. App in kết quả ra terminal và lưu PNG có vị trí, nhãn dự đoán và điểm của từng ngăn. Đầu vào là ảnh đã căn vuông 240×240 có bố cục ngăn như dữ liệu mẫu.

Demo: docs/demo/traycheck.gif

Demo dài 30 giây, gồm [ca đúng](docs/demo/ready.png), [ca khó với linh kiện ít tương phản](docs/demo/remove.png) và [ca bỏ sót trên test](docs/demo/add.png). Ảnh đầu vào cho ba ca lần lượt là `pewter-14` và `cement-14` từ validation, cùng `mist-14` từ test.

## 6. Thử nghiệm thêm (tuỳ chọn)

So sánh hai cấu hình ngưỡng trên cùng 48 ảnh validation với checkpoint epoch 100. Ngưỡng 0,50 đếm đúng 40/48 khay, có 0 FP và 11 FN. Ngưỡng 0,15 đếm đúng 45/48 khay, có 0 FP và 3 FN. Chỉ cấu hình được chọn được báo cáo trên test. [Bảng kết quả đầy đủ](docs/val-thresholds.csv)

## 7. Hạn chế và bước tiếp

Ảnh bị lệch tâm, chụp xiên, che khuất hoặc có nhiều linh kiện trong cùng một ngăn có thể cho kết quả sai. Độ phân giải 240×240 cũng làm mất chi tiết của chi tiết nhỏ, tối hoặc mờ. Bước tiếp theo là thu thập các buổi chụp khay thật với nhiều điều kiện sáng, tách theo buổi, rồi kiểm tra riêng những ảnh có phản quang và sai lệch góc. Có thể thêm bước căn khay và đo lại số khay đếm đúng trên một tập ảnh thật độc lập.

## 8. Cách chạy lại

Chạy từ gốc repo với Python 3.10 trở lên. Dữ liệu và mô hình đã được lưu trong repo. Lệnh tạo dữ liệu tái tạo `dataset/trays.zip`. Khi train lại, `models/final.json` lưu cả trọng số, thống kê chuẩn hóa, epoch và ngưỡng. `src.evaluate` đọc đúng file này và lưu dự đoán, metric và ảnh lỗi. Có thể chạy riêng lệnh app sau khi cài thư viện để thử checkpoint có sẵn.

```sh
python -m pip install -r requirements.txt
python -m src.dataset
python -m src.audit
python -m src.train
python -m src.evaluate
python -m src.app docs/demo/input.png --target 4 --output runs/tray-result.png
python -X utf8 verify.py
```

Với ảnh mẫu trên, terminal báo `READY | occupied=4/9 | target=4`. Mở `runs/tray-result.png` để xem các ngăn. Ảnh audit ở `runs/audit/`, ảnh lỗi sinh lại ở `runs/test-errors/`.
