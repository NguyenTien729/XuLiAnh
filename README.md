# Nhận dạng chữ viết và hình dạng đơn giản bằng CNN – Chương 7

Ứng dụng Python nhận dạng **một chữ số viết tay (0–9)** và phát hiện, phân biệt **hình tròn, hình vuông, hình tam giác, hình chữ nhật** trong ảnh. Mỗi vùng được gán nhãn riêng kèm khung bao và điểm softmax; giao diện đếm số lượng từng loại. Không sử dụng OpenCV. PyTorch thực hiện CNN, Pillow đọc/vẽ/co giãn ảnh, NumPy xử lý mặt nạ; Tkinter cung cấp giao diện desktop.

## Cài đặt và chạy trên Windows

Cài Python 3.11 hoặc 3.12 có pip và Tkinter, chọn “Add python.exe to PATH”. Chạy trong thư mục dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --task mnist --epochs 5
.\.venv\Scripts\python.exe train.py --task shapes --epochs 10
.\.venv\Scripts\python.exe app.py
```

Lần huấn luyện MNIST đầu tiên cần Internet để tải dữ liệu vào `data/`. Hình học được sinh tự động, không cần tải dữ liệu. Mô hình được lưu vào `models/mnist.pt` và `models/shapes.pt`. Huấn luyện dùng GPU CUDA nếu PyTorch nhận được GPU, còn lại dùng CPU. Thời gian phụ thuộc máy.

**Nếu đã huấn luyện phiên bản cũ:** cần chạy lại lệnh huấn luyện `shapes` ở trên và khởi động lại ứng dụng. Mô hình cũ có 3 lớp không tương thích với phiên bản mới gồm 5 lớp: Tròn, Vuông, Tam giác, Chữ nhật, Khác. Không cần huấn luyện lại MNIST.

## Sử dụng và nghiệm thu

1. Nhấn **Xóa / vẽ mới**, kéo chuột trái để viết một chữ số lớn ở giữa. Nhấn **Nhận dạng chữ số** để xem ba dự đoán có điểm softmax cao nhất. Có thể mở ảnh chữ số bằng **Mở ảnh**.
2. Mở ảnh nền trắng có các hình tròn, vuông, tam giác và chữ nhật màu đen, tách rời nhau; nhấn **Phát hiện hình** để xem nhãn riêng từng hình. Hỗ trợ hình tô kín hoặc nét viền, có xoay. Hình vuông có hai cạnh bằng nhau; dữ liệu chữ nhật có tỉ lệ cạnh dài/cạnh ngắn từ 1,4 trở lên. Các chữ nhật gần vuông có thể khó phân biệt. Vùng có điểm thấp hoặc thuộc lớp Khác được ghi “Khác / chưa xác định”.
3. Ghi nhận loss, accuracy trên tập kiểm tra và ma trận nhầm lẫn được in khi huấn luyện. MNIST dùng 60.000 ảnh train và 10.000 ảnh test chuẩn. Hình học dùng 10.000 ảnh train và 2.000 ảnh test sinh từ các seed khác nhau, chia đều cho 5 lớp. Thứ tự hàng/cột: Tròn, Vuông, Tam giác, Chữ nhật, Khác. Kiểm tra riêng các ô nhầm lẫn Vuông–Chữ nhật.
4. Thử thêm ảnh tự chụp hoặc tự vẽ để đánh giá khả năng tổng quát. Không dùng độ chính xác trên ảnh tổng hợp để khẳng định độ chính xác trên ảnh thực tế. Dự án chưa kèm trọng số đã huấn luyện hay kết quả accuracy thực nghiệm.

## Quá trình xử lý và trích chọn đặc trưng

**Chữ số:** ảnh → mức xám → ước lượng nền từ viền → ngưỡng nhị phân → cắt vùng chứa nét → giữ tỉ lệ và đặt vào khung 28×28 (vùng nét tối đa 20×20) → giá trị [0,1] → CNN 10 lớp. MNIST đã có nền đen, nét sáng và được huấn luyện ở kích thước chuẩn 28×28.

**Hình học:** ảnh → mặt nạ nhị phân → duyệt BFS tìm vùng liên thông 8 hướng → bỏ nhiễu nhỏ → cắt riêng từng vùng → giữ tỉ lệ và đặt vào khung 64×64 → CNN 5 lớp phân biệt tròn/vuông/tam giác/chữ nhật/khác → hiển thị khung bao và nhãn. Bốn loại hình mục tiêu cần softmax ≥70%; các vùng còn lại ghi chưa xác định. Tìm vị trí bằng vùng liên thông, phân loại bằng CNN; đây là pipeline phát hiện đơn giản, không phải mô hình phát hiện vật thể đầu cuối như YOLO.

**CNN:** Conv 3×3 (1→16) → ReLU → MaxPool → Conv 3×3 (16→32) → ReLU → MaxPool → Conv 3×3 (32→64) → ReLU → AdaptiveAvgPool 4×4 → Flatten → Linear 128 → ReLU → Dropout 0,2 → Linear số lớp. Các lớp convolution học đặc trưng từ nét/cạnh đến cấu trúc hình; pooling giảm kích thước không gian. CrossEntropyLoss dùng logits khi huấn luyện; softmax chỉ dùng khi dự đoán. Adam cập nhật trọng số qua lan truyền ngược.

## Giới hạn

- Ảnh đầu vào cần nền đồng nhất, tương phản rõ. Hai hình chạm nhau sẽ thành một vùng; hình bị đứt nét có thể thành nhiều vùng. Ảnh được thu nhỏ để vừa giao diện 560×400 nên vật thể rất nhỏ có thể mất chi tiết.
- Chức năng chữ số xử lý một số duy nhất, không đọc từ hoặc chuỗi nhiều chữ số.
- Dữ liệu hình học tổng hợp gồm bốn loại hình mục tiêu; lớp “khác” gồm đoạn thẳng và ngũ giác, không bảo đảm loại bỏ mọi vật thể lạ. Điểm softmax không phải xác suất chính xác đã được hiệu chuẩn.
- Mô hình chữ số và mô hình hình học độc lập. Cần huấn luyện cả hai trước khi dùng đủ chức năng.

## Cấu trúc

- `networks.py`: kiến trúc CNN.
- `imaging.py`: tiền xử lý và tìm vùng liên thông.
- `train.py`: dữ liệu, huấn luyện và đánh giá.
- `app.py`: giao diện vẽ, mở ảnh và suy luận.

Môi trường tạo dự án chưa nhận được lệnh `python`, nên chưa chạy huấn luyện, giao diện hoặc đo độ chính xác tại đây.
