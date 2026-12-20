# PFS V10 · Hướng dẫn thực nghiệm

**V10 cố định ρ = κ = 0,5 theo xác nhận của người dùng.** Hai hệ số này chỉ dùng khi sinh luật. Cả A và B giữ nguyên tám mốc của mỗi luật trong suốt quá trình huấn luyện và dự báo. Mặc định Adam chỉ học β, h và h′.

Lệnh mặc định vẫn chạy V9. Chọn một trong hai nhánh V10 tại thư mục gốc.

~~~powershell
python .\run_upgraded_model.py --mode pfs_a
python .\run_upgraded_model.py --mode pfs_b
~~~

Để kiểm tra nhanh khi bộ nhớ hạn chế, thêm `--epochs 1 --beta-scope rule`. Thêm `--demo` để thử với ảnh tổng hợp. Mỗi lần chạy có thư mục riêng trong outputs. Xem [cấu hình](../../configs/picture_fuzzy.yaml), [hai buổi họp](ghi_chu_hai_buoi_hop_pfs.md) và [thiết kế](de_xuat_nang_cap_pfs.md).

## Chính sách và nguồn

Bản thử nghiệm documented_variant. Không xác nhận tái lập Adaptive CFIS++ hoặc FWADAM+. Trạng thái verified dưới đây chỉ áp dụng đối với nguồn được chỉ rõ.

| Thành phần | Trạng thái | Cách áp dụng |
|---|---|---|
| Dữ liệu và FCM | verified theo V9 tại 37676b3, HoD conflicting với công thức có dấu | Ảnh xám chuẩn hóa, mặc định HoD tuyệt đối, FCM chung, giữ FIFO tối đa 60 luật. Học trên tập train, cố định luật khi đánh giá. |
| Bộ bốn | verified theo bảng buổi 1 ở 23:38 | Dương, trung tính, âm, từ chối. Tỷ lệ chia phần dư neutral_share mặc định 0,5 là assumed. |
| Điểm ngoài | assumed theo buổi 1 ở 15:10–19:36 | Khoảng cách Euclid đến đáy đóng, giữ nguyên điểm gốc. Âm bằng 1 trừ exp(-r), từ chối bằng exp(-r). Phép kết hợp bốn khoảng cách còn missing. |
| Viền và luật suy biến | assumed theo thiết kế §2 | So sánh chính xác trên float64. Cạnh đứng và singleton giữ độ thuộc dương nếu có. Điểm trên viền có độ cao 0 dùng công thức viền. Kiểm tổng bộ bốn với sai số tuyệt đối 1e-12. |
| A | assumed, buổi 2 ở 16:20–18:39, [27] tr.4530 và 4545 | Tổng tất cả tích β q chia tổng mọi β, một W mỗi pixel nhân trung bình DEF. Bỏ số hạng chệch ở (12) vì bảng chưa ghi cách chuyển sang bộ bốn. |
| B | assumed, đối chứng thiết kế §3 | Chia từng S cho tổng bốn β của luật, chuẩn hóa tiếp theo luật rồi nhân DEF. Tổng điểm bằng 0 giữ giá trị ảnh hiện tại. |
| DEF | verified theo buổi 2 ở 21:54–22:20, conflicting với hệ số riêng của V9 | Hai vector h, h_prime chia sẻ giữa luật, DEF riêng từng luật. Ảnh cuối theo (15)–(18) của [27]. Hệ số phối hợp alpha mặc định cố định 0,5, có tùy chọn learn_alpha. |
| Học | assumed, buổi 2 ở 20:32–22:42 và thiết kế §§5–7 | Adam trên RMSE chung của pixel mẫu, cập nhật đồng thời β, h và h_prime. Chỉ học thêm alpha nếu bật learn_alpha. Không áp dụng lịch hai giai đoạn, alpha_epochs hay patience của V9. Lưu epoch cuối. |

## Gradient và dung lượng

- β mặc định có dạng [pixel, luật, 4], cố định theo vị trí trong cùng vùng ảnh. Mỗi cặp ảnh mỗi epoch lấy tối đa 4.096 pixel không hoàn lại. Chỉ cập nhật các hàng β được chọn với số bước Adam riêng. Các hàng chưa được chọn giữ khởi tạo. Trường beta_rows_updated trong optimizer_trace.json cho biết độ phủ. Dùng beta_scope=rule để thử chia sẻ giữa các pixel, khi đó gradient được cộng theo pixel. Tên chế độ A/B và phạm vi β nằm trong effective_config.yaml.
- Với 300.000 pixel và 60 luật, riêng β và hai moment float64 cần 1,728 GB thập phân. Còn cần bộ nhớ cho FCM, bảng tích lũy hai đuôi, gradient lô và xuất kết quả. Thay đổi chunk_pixels để giới hạn kích thước khối dự báo.
- Dùng quy tắc đạo hàm dây chuyền. Ở nhánh B tổng điểm 0, đạo hàm phần dự báo giữ nguyên ảnh bằng 0. Tại RMSE bằng 0 chọn gradient 0.
- Chiếu β vào [0.001,1], h và h_prime vào [0.001,2], alpha vào [0,1] khi bật learn_alpha. Các ngưỡng này là lựa chọn thực nghiệm. Chưa áp đặt điều kiện mức đóng góp giảm theo khoảng cách. Nếu bốn β bằng nhau, A cho W=0,25 và B cho trọng số đều.

## Đọc kết quả

Mở XEM_KET_QUA.html. Trong thư mục kết quả huấn luyện, picture_pixels.csv ghi từng cặp pixel–luật của ba tọa độ mẫu trên cặp ảnh cuối tập train. W là giá trị chung của A hoặc điểm từng luật trước chuẩn hóa của B. DEF_weight là hệ số nhân DEF thực tế. picture_summary.json chứa tham số sau học, thống kê mọi luật gồm luật dẹt. four_point_trace.json ghi lúc khởi tạo trước Adam. Bản tương ứng trong future_forecasts dùng cặp quan sát cuối để dự báo bước tương lai đầu tiên.

Mô hình .npz phiên bản 2 dùng để suy diễn, không chứa moment để tiếp tục huấn luyện. Tên các tensor là picture_beta, picture_h, picture_h_prime và picture_alpha. Hai hệ số cố định lưu trong cấu hình four_point. Bản lưu thử nghiệm trước đây có học ρ, κ dùng chính sách khác và không nạp được vào bản này. Không trộn bản lưu V9 và V10. Tách kết quả online_observed và recursive_predicted. Chỉ so sánh các lần chạy cùng dữ liệu, thời điểm, chế độ lấy mẫu và ngân sách huấn luyện.
