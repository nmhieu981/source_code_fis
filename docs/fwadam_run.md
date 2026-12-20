# Chạy FWADAM+ với quy ước nguồn tường minh

Cập nhật 10/10/2026. Lệnh `run_upgraded_model.py` nay chọn preset
`thesis_fwadam_plus_explicit_v3`, optimizer `FWADAM+ explicit_policy_v1`.
Preset cũ `thesis_integrated_v2` vẫn dùng BoxMomentOptimizer để đối chiếu,
không được đổi nhãn thành kết quả FWADAM+.

## Lệnh chạy

```powershell
cd F:\NghienCuuAnhHoang\code
.\.venv\Scripts\python.exe run_upgraded_model.py
```

Đầu màn hình phải có `Optimizer: FWADAM+ explicit_policy_v1`.
Lệnh tương đương dùng `run_model.py --mode fwadam` với dataset/start-time/interval-minutes.
Script nâng cấp tự lấy metadata picture đã cấu hình. Mỗi lần chạy train lại
và xuất thư mục mới; checkpoint cũ không tự biến thành model huấn luyện FWADAM+.

## Cơ chế thực sự được chạy

Nguồn: [27] Table 3, Eqs.21–22; luận án đầy đủ trang in79–81 (PDF93–95),
Hình3.3 và Eqs.3.19–3.21. Đã đọc trực tiếp ảnh các trang công thức.

1. Tính cosine của các vector nhóm hiện tại và trước cập nhật; chọn nhóm.
2. Lấy gradient của sqrt(SSE) theo Eq3.19. Vẫn báo RMSE chuẩn để so sánh độ đo.
3. Gọi kernel moment nguồn, rho1_t=rho1*decay**(t-1); không bias correction Adam.
4. Dựng hệ số phạt từ thay đổi tham số, tính gradient của
   F(x)=eta*<sum m,x>+||sum_k P_k*x||².
5. Giải bài toán tuyến tính min <grad F,s> trên miền hộp khai báo,
   bằng cách chọn cận dưới/cận trên theo dấu gradient.
6. Gọi công thức bước12: x_new=x+(s-x)/sqrt(t*v).
7. Áp dụng policy khả thi/zero bên dưới, đánh giá loss sau cập nhật và ghi log.
8. Cập nhật ngưỡng cosine theo chu kỳ khai báo.

Không gọi BoxMomentOptimizer, không dùng quadratic oracle của bản cũ,
không backtracking theo loss, không fallback sang gradient optimizer khác.
Một bước được giữ kể cả khi loss tăng. Toàn bộ epoch vẫn dùng quy tắc chọn
checkpoint theo mean post-update training batch RMSE đã có trong pipeline;
đây không phải validation độc lập, cũng không phải lịch được tác giả xác nhận.

## Những quy ước còn assumed, không khẳng định tác giả đã xác nhận

| Vướng | Policy thực thi |
|---|---|
| Chỉ số vòng lặp | t tăng một lần mỗi batch, bắt đầu1 |
| Chọn nhóm | Xét lại tất cả nhóm đang học; gamma luôn được chọn; không có nhóm trong cửa sổ thì lấy cosine lớn nhất; hòa lấy nhóm đầu theo thứ tự ổn định. Nguồn có cách viết giới hạn theo L trước đó, chưa khẳng định tương đương |
| Cosine vector0 | Cả hai0 cho1, chỉ một0 cho0 |
| Ngưỡng | Khởi tạo .5/1; mỗi10batch nhân ngưỡng dưới với1.1 nếu đang nhỏ hơn ngưỡng trên; không clamp sau phép nhân |
| P Eq3.20 | w_k=sum_i delta_ki*exp(-1/delta_ki) / sum_ji delta_ji; sửa chỉ số tổng thành từng nhóm ở tử và toàn nhóm ở mẫu; P_k là w_k nhân toán tử chiếu đường chéo vào nhóm k |
| delta0 | Đóng góp tử số0 theo giới hạn; mọi delta0 thì giữ weights trước; lần đầu weights1 |
| Miền oracle | beta trong [.001,1], h/hprime trong [.001,2], gamma trong [0,1] |
| v=0 | Giữ nguyên đúng các tọa độ đó; không thêm epsilon/moment floor |
| Bước vượt miền | Chiếu kết quả bước12 về hộp đã khai báo, ghi số tọa độ bị chiếu. Đây là bổ sung khả thi của bản thực nghiệm, không nằm trong công thức12 nguyên văn |
| Nhóm không chọn | Giữ nguyên tham số, moment và tổng moment của nhóm |

Các quy ước nằm trong `configs/thesis_fwadam.yaml` và được lưu trong mỗi run.
Sai khác nguồn B05/B06/B07 chưa được đổi thành verified. Cách gán P này là
một diễn giải có tên, không phải công thức nguyên văn duy nhất. Phép tính
đường chéo được kiểm tra so với hàm toán tử ma trận nguồn tương đương.

## Phạm vi tham số được nối vào dataset

Optimizer hỗ trợ layout nhóm được cung cấp tường minh, kể cả alpha/beta/h/gamma.
Adapter dataset hiện có beta theo luật và bias dùng chung pixel, nhóm h gồm
h/hprime, và gamma. Alpha giữ cố định; không tạo nhóm alpha giả với gradient0
rồi báo là đã học alpha. Học beta riêng từng pixel, gradient alpha qua hình học,
kappa/block và các quy ước histogram/review vẫn là phần còn thiếu của toàn mô hình.
Vì vậy đây là đường chạy FWADAM+ có policy trên tập hệ số hiện tại,
**chưa phải toàn bộ mô hình Adaptive/FWADAM+ gốc được xác nhận khớp100%**.
Mode audited và hàm full trainer chưa có đặc tả vẫn dừng như trước;
không bypass chúng bằng việc đổi tên policy.

## Xác nhận optimizer đã được gọi

- `effective_config.yaml`: variant_name `thesis_fwadam_plus_explicit_v3`.
- `optimizer_trace.json`: từng bước, nhóm chọn, cosine, P, ngưỡng, số tọa độ
  moment0/bị chiếu, objective sqrt(SSE), RMSE và số gọi kernel/oracle thực tế.
- `training_history.csv`: optimizer và optimizer_step ở từng batch.
- `integration_coverage.json`: tổng số gọi source_moment/source_update/linear_oracle.
- Checkpoint lưu m,v,t,tổng moment, vector trước cập nhật, weights và ngưỡng;
  kiểm thử roundtrip kiểm tra bước tiếp theo khớp, không chỉ khớp ảnh dự đoán.

Báo cáo, ảnh so sánh ba ô, online/recursive và dự báo sau ảnh cuối hoạt động
như cũ. Không lấy kết quả v2 làm kết quả v3; khi đổi optimizer cần chạy lại.

## Kiểm chứng

Có kiểm thử tính tay bước FWADAM+ và linear oracle, P so với toán tử dense,
chọn nhóm/fallback/ngưỡng, v=0, checkpoint và pipeline. Test tích hợp thay
BoxMomentOptimizer bằng hàm luôn báo lỗi để bảo đảm v3 không gọi bộ tối ưu cũ.
Kết quả chạy thử được lưu vào outputs riêng; chạy trên một phần dữ liệu chỉ
xác nhận đường chương trình, không phải benchmark toàn bộ525ảnh.


Lần kiểm chứng hoàn tất: `outputs/20261010T142240Z_fwadam_real_12frame_validation_f7cebc7e`.
12ảnh thật (8train/4test),3epoch,9bước optimizer và9lần linear oracle;
checkpoint nạp lại đúng class FWAdamPlus; hash package khớp code đã chạy.
Đã hoàn tất online/recursive/rolling và2ảnh tương lai, xuất ảnh so sánh.
Toàn bộ kiểm thử131passed. Đây là chạy kiểm tra tích hợp trên12ảnh,
không phải toàn bộ525ảnh hoặc xác nhận chất lượng tốt hơn bản cũ.
