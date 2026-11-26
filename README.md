```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --task mnist --epochs 5
.\.venv\Scripts\python.exe train.py --task shapes --epochs 10
.\.venv\Scripts\python.exe app.py
```

Lần huấn luyện MNIST đầu tiên cần Internet để tải dữ liệu vào `data/`. Hình học được sinh tự động, không cần tải dữ liệu. Mô hình được lưu vào `models/mnist.pt` và `models/shapes.pt`. Huấn luyện dùng GPU CUDA nếu PyTorch nhận được GPU, còn lại dùng CPU. Thời gian phụ thuộc máy.

## Ảnh màu và nét vẽ đè

Khi mở ảnh, ứng dụng tự tắt **Cho phép vẽ lên ảnh**. Bật lại nếu muốn vẽ; dùng **Khôi phục ảnh** để bỏ nét thêm trong ứng dụng. Nếu nét đen đã có trong tệp gốc, cần dùng ảnh sạch để phân loại đáng tin cậy. Hình bị che hoặc chạm nhau vẫn có thể bị gộp hoặc phân loại sai. Phần lớn viền ảnh phải thuộc nền đồng nhất để ước lượng màu nền.

Kiểm tra tách hình màu: chạy python -m unittest test_imaging. Các kiểm tra này xác minh tách vùng, không đo độ chính xác CNN.
