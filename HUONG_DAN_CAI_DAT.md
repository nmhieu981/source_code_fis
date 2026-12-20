# Hướng dẫn cài đặt và chạy mô hình trên Windows

Hướng dẫn này dành cho bản mã nguồn trong `backup_code`. Chạy các lệnh bằng PowerShell từ thư mục chứa `run_upgraded_model.py`.

## 1. Chuẩn bị

- Cài Python 64-bit. Dự án yêu cầu Python 3.11 trở lên. Các lệnh dưới đây dùng Python 3.12, cùng phiên bản chính và phụ đã dùng để kiểm tra bản sao.
- Giữ nguyên cấu trúc thư mục khi chép source sang máy khác. Các ảnh đầu vào nằm trong `data/picture`. Chương trình đọc `paper/user_abcd_formula.png` và kiểm tra các tệp theo `paper/user_joint_fcm/manifest.json` lúc bắt đầu huấn luyện.

## 2. Tạo môi trường và cài thư viện

```powershell
Set-Location -LiteralPath 'D:\NghienCuuAnhHoang\backup_code'
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
```

Nếu đặt bản sao ở nơi khác, thay đường dẫn trong lệnh `Set-Location`. Nếu máy có Python 3.12 nhưng không có lệnh `py`, chạy `python --version` để kiểm tra rồi dùng `python -m venv .venv`.

Lệnh cài đặt lấy danh sách phụ thuộc từ `pyproject.toml`, gồm NumPy, SciPy, Pillow, PyYAML và Matplotlib. Máy cần truy cập được kho gói Python hoặc kho nội bộ đã cấu hình. Các lệnh bên dưới gọi trực tiếp Python trong `.venv`, nên không cần chạy `Activate.ps1`.

## 3. Kiểm tra đầu vào

```powershell
.\.venv\Scripts\python.exe .\run_upgraded_model.py --check-data
.\.venv\Scripts\python.exe .\run_upgraded_model.py --mode pfs_a --check-data
.\.venv\Scripts\python.exe .\run_upgraded_model.py --mode pfs_b --check-data
```

Với dữ liệu đi kèm, mỗi lệnh sẽ báo tìm thấy 200 ảnh hợp lệ. Tùy chọn `--check-data` kiểm tra cấu hình và ảnh đầu vào rồi thoát trước khi huấn luyện.

## 4. Chạy mô hình

Chọn một trong ba lệnh sau:

| Chế độ | Lệnh PowerShell | Cấu hình mô hình |
| --- | --- | --- |
| V9 mặc định | `.\.venv\Scripts\python.exe .\run_upgraded_model.py` | `configs/thesis_chapter2.yaml` |
| PFS A | `.\.venv\Scripts\python.exe .\run_upgraded_model.py --mode pfs_a` | `configs/picture_fuzzy.yaml` |
| PFS B | `.\.venv\Scripts\python.exe .\run_upgraded_model.py --mode pfs_b` | `configs/picture_fuzzy.yaml` |

Cả ba chế độ đọc mục `picture` trong `configs/experiments.yaml` để lấy thư mục ảnh, thời điểm của ảnh đầu và khoảng cách giữa hai ảnh. Khi thay bộ dữ liệu, cập nhật `images`, `start_time` có múi giờ và `interval_minutes`. Đặt tên tệp sao cho thứ tự tên trùng với thứ tự thời gian. Các ảnh phải cùng kích thước và có chế độ RGB hoặc ảnh xám 8-bit.

## 5. Mở kết quả

Mỗi lần chạy tạo một thư mục riêng trong `outputs`. Khi terminal in **HOÀN TẤT**, mở tệp `XEM_KET_QUA.html` theo đường dẫn ở dòng `MỞ FILE NÀY ĐỂ XEM SO SÁNH 3 ẢNH`. Giữ nguyên cả thư mục lần chạy để các liên kết đến ảnh, biểu đồ và báo cáo tiếp tục hoạt động.

## Nếu gặp lỗi

- **`ModuleNotFoundError`**. Chạy lại bước cài thư viện và kiểm tra lệnh chạy bắt đầu bằng `.\.venv\Scripts\python.exe`.
- **Không tìm thấy ảnh hoặc ảnh khác kích thước**. Kiểm tra `data/picture` hoặc đường dẫn `images` trong `configs/experiments.yaml`.
- **Thiếu tệp ABCD/FCM hoặc sai checksum khi bắt đầu huấn luyện**. Chép lại tệp báo thiếu hoặc bị thay đổi từ bản gốc vào đúng đường dẫn dưới `paper`.

