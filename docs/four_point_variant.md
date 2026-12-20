# Biến thể ABCD — 28/10/2026

Cập nhật 04/11/2026: mặc định run_upgraded_model.py chuyển sang joint FCM + ABCD V5; xem docs/joint_fcm_abcd.md. V4/histogram bên dưới áp dụng khi chọn --mode four_point và với checkpoint V4 cũ.

Người dùng yêu cầu đổi `abc, a'b'c'` sang `abcd, a'b'c'd'` và giao lựa chọn
cấu hình để sửa sau. Tên chạy: `user_abcd_fwadam_v4`, status **assumed**.
Chế độ audited và checkpoint sáu biên giữ hợp đồng cũ.

## Nguồn và công thức

Đã xem trực tiếp ảnh `paper/user_abcd_formula.png`, trang ghi chú 9/9.
SHA256: `b4a3109512ed4384071db64145df86a7b69a7d4660bfa6a892a5267b195a979d`.
Ký hiệu tâm, ngưỡng chia đuôi và mẫu số chưa đủ rõ; diễn giải sau là lựa chọn
được người dùng giao, không phải chứng nhận ý nghĩa duy nhất của ảnh.

```
v   = weighted_quantile(x, U, 0.50)
Q25 = weighted_quantile(x, U, 0.25)
Q75 = weighted_quantile(x, U, 0.75)
b = v - rho * (v - Q25)
c = v + rho * (Q75 - v)
left_mean  = sum(U_i*x_i, x_i <= b) / sum(U_i, x_i <= b)
right_mean = sum(U_i*x_i, x_i >= c) / sum(U_i, x_i >= c)
a = b - k * (b - left_mean)
d = c + k * (right_mean - c)
```

Quantile là giá trị quan sát đầu tiên có CDF trọng số >= xác suất yêu cầu;
loại trọng số 0, không nội suy. Tính trung bình đuôi bằng dạng tương đương
`threshold + sum(U*(x-threshold))/sum(U)` để mẫu hằng không bị đảo biên do làm tròn.
U vẫn là tích Gaussian có floor. Áp dụng độc lập cho amplitude và HoD tuyệt đối;
không suy ra kênh HoD từ riêng bốn số amplitude. Giữ tọa độ pixel và thời gian.

## Cấu hình

Sửa `configs/four_point.yaml`:

- `four_point.rho: 0.5`: độ rộng lõi. `0` tạo tam giác `b=c=v`; `1` đưa lõi
  về `[Q25,Q75]`. Miền hợp lệ `[0,1]`.
- `four_point.k: 2.0`: giãn hai sườn, phải dương.
- `four_point.boundary_tolerance: 1e-12`: đơn vị tọa độ chia 255.
- `rules.min_half_width: 0.04`: mở rộng sườn bị suy biến.

Hợp đồng `a<b<=c<d`. Lõi rộng dương không vượt tolerance được gộp về v;
sườn rộng không vượt tolerance được đặt rộng bằng min_half_width.
Biên thô, quartile, trung bình và mọi sửa suy biến được lưu trong
`four_point_trace.json` và checkpoint. Không sort hay clip biên về `[0,1]`.
NaN/Inf, tổng U=0, tham số không hợp lệ và tràn số đều báo lỗi.

## Hình học và suy diễn

Đồ thị `(a,0),(b,1),(c,1),(d,0)` là **hình thang**, khi b=c là tam giác.
Đây là cách hiểu đã chọn cho “hình bình hành” trong yêu cầu; không triển khai
hình bình hành tổng quát hoặc ánh xạ đa giác tùy ý.

Độ thuộc tham chiếu: `max(0,min(1,(x-a)/(b-a),(d-x)/(d-c)))`.
Firing chung: `min(mu_amplitude,mu_HoD)`. Miền V là khối bên dưới firing:
đáy `(a,d) × (a',d')` tại z=0 và lõi `(b,c) × (b',c')` tại z=1.
Bao lồi các đỉnh này chính là giao các nửa không gian của sườn tuyến tính;
không thay V bằng hộp bao Ω. Lõi có thể là hình chữ nhật, đoạn thẳng hoặc điểm.
Review dùng chung grid voxel, khoảng cách tham số scale 1 cho cả hai kênh,
merge tám biên theo trọng số support. Không chứng nhận sai số thể tích.

Giải mờ `sum(h_i*p_i)/sum(h_i)` có bốn hệ số mỗi kênh, khởi tạo đều 1.
Đây là mở rộng [27] Eqs13–14, không phải trọng tâm diện tích hình thang.
Interpolation và kết hợp kênh giữ kernel [27] Eqs12,15–18. Gradient giải tích
kiểm tra bằng sai phân hữu hạn. FWADAM+ explicit policy v1 vẫn chạy, layout
`9*R+2` thay `7*R+2`; không đổi sang Adam. Alpha/rho/k không học bằng gradient.

V4 dùng histogram từ đầu; không chạy FCM khởi tạo, miền ngũ giác hay tìm hệ số
ngoại miền của V3. Đây là thay đổi hình học có tên, không phải parity bài báo.
Gaussian ddof=1, HoD tuyệt đối và zero-sigma fallback kế thừa adapter thesis.
Train/observed/recursive đều dùng tám biên; không dùng ảnh đích để dự báo nó.
Checkpoint chọn layout bằng variant, không tự chuyển sáu biên sang tám biên.
Mỗi run lưu config, seed, môi trường, manifest và hash nguồn/code.

## Chạy

```
.\.venv\Scripts\python.exe run_upgraded_model.py
.\.venv\Scripts\python.exe run_model.py --mode four_point --demo --horizon 2
```

`run_upgraded_model.py` mặc định V4 trên bộ ảnh đã cấu hình.
Chạy V3 bằng `run_upgraded_model.py --mode fwadam`.
`run_model.py` không truyền mode vẫn mặc định audited.

|ID|Status|Thành phần và policy|
|---|---|---|
|F01|assumed|Công thức ảnh; tâm/quartile có trọng số, chia đuôi tại b/c, mẫu số từng đuôi.|
|F02|assumed|Ngưỡng số, gộp lõi, mở rộng sườn và tính trung bình ổn định như trên.|
|F03|assumed|Hai hàm thuộc hình thang và miền 3D chính xác của min; không khẳng định geometry gốc.|
|F04|assumed|Bốn hệ số giải mờ, gradient, review tám biên và histogram từ đầu; [27] chỉ cho bộ ba.|

Blocker A01–A16/B01–B12 vẫn áp dụng với audited. Kiểm thử V4 chứng minh hợp
đồng biến thể và khả năng chạy, không chứng minh parity hay chất lượng dự báo
trên dữ liệu nghiên cứu gốc.

## Xem miền 3D và đếm pixel

Từ 28/10/2026, mỗi run train/forecast ABCD tự xuất thư mục `domain_3d/`
ngay trong thư mục kết quả run. Từ 09/11/2026 (yêu cầu người dùng) mặc định
đếm theo hình chiếu xuống đáy (`count_mode=base_projection`), không còn lát cắt
z=0.5; run cũ trước ngày này là lát cắt z=0.5. Có PNG, HTML xoay/chọn
luật, CSV số đếm và ma trận phân loại pixel. `XEM_KET_QUA.html` hiển thị hình
3D cùng liên kết bảng đếm. Hình sau train dùng cặp cuối tập train; hình trong
run forecast dùng cặp đầu vào tại cutoff dự báo, có checkpoint nguồn đi kèm.
Không xuất một hình cho từng epoch hoặc từng ảnh; PNG chọn luật có nhiều điểm
thuộc miền nhất, còn HTML cho chọn mọi luật của checkpoint đó.

Lệnh riêng dưới đây vẫn dùng được để chọn checkpoint; bỏ `--height` là đếm theo
hình chiếu, có `--height` là lát cắt cũ tại độ cao đó:

```
.\.venv\Scripts\python.exe experiments/inspect_abcd_3d.py DUONG_DAN_MODEL.npz
.\.venv\Scripts\python.exe experiments/inspect_abcd_3d.py DUONG_DAN_MODEL.npz --height 0.5
```

Chỉ nhận checkpoint V4; không train lại. Đếm toàn bộ pixel của cặp previous/current
được lưu trong checkpoint, không phải toàn bộ ảnh lịch sử. X=HoD tuyệt đối,
Y=amplitude. Pixel chỉ có hai tọa độ này; Z không phải đại lượng đo thứ ba của
pixel và không được tự đặt bằng firing của chính luật đang kiểm tra.

`base_projection` (mặc định, `domain_inspection.classify_projection`): pixel
thuộc miền luật khi đường thẳng đứng qua (HoD, amplitude) cắt khối đóng, tức là
chiếu xuống mặt phẳng z=0 thì rơi vào bao lồi hình chiếu các đỉnh. Với ABCD
(a<=b<=c<=d) bao lồi đó chính là đáy [a',d']×[a,d], nên nhãn 1 trùng với
min(mu_amplitude,mu_HoD)>0, nhãn 0 là đúng mép đáy (trong tolerance, pháp tuyến
cạnh đơn vị), nhãn -1 là ngoài. Điểm được vẽ trên z=0. Cột `positive_membership`
đếm mu>0 tính trực tiếp tại pixel để đối chiếu.

`height_slice` (khi truyền `--height`): mỗi điểm đặt tại z đã chọn và xét bằng
các mặt phẳng đơn vị của miền thật:
`max(n·point+d) <= tolerance` là thuộc miền kể cả biên;
`max(n·point+d) < -tolerance` là bên trong nghiêm ngặt.
Mặc định tolerance=1e-10, cùng policy A06 trong geometry/halfspaces.py.
Đây là phân loại theo tọa độ, không phải đếm voxel hoặc lấy hộp bao.
Tại z=0, mọi điểm thuộc miền đều trên mặt đáy nên strict-interior bằng 0.
Tại z=0.5, đếm điểm còn nằm trong lát cắt nửa chiều cao (mu>=0.5). `positive_firing`
là số pixel có firing>0 sau khi Bước 4.1 dịch điểm ngoài miền vào đáy, không phụ
thuộc z; không đồng nhất nó với số điểm thuộc miền. Pixel trùng tọa độ vẫn được
đếm riêng.

Output mỗi run trong `outputs/domain_inspection/`:

- `domain_3d.html`: chọn luật, xoay góc nhìn, số đếm đầy đủ; chạy offline.
- `domain_3d.png`: ảnh 3D của luật có nhiều điểm thuộc miền nhất theo cách đếm đã chọn.
- `point_counts.csv`: trong/kể cả biên, trong nghiêm ngặt, trên biên, ngoài,
  `positive_membership` (mu>0 tại pixel), `positive_firing` (sau Bước 4.1).
- `v*_classification.npy`: ma trận đúng vị trí pixel, -1 ngoài / 0 biên / 1 trong.
- `summary.json`: checkpoint/hash, hai ảnh nguồn, config, tolerance, tổng hợp hợp
  các miền (mỗi pixel chỉ đếm một lần), số điểm hiển thị và phạm vi phép đếm.
- `environment.json`, `implementation_hashes.json`: môi trường và nguồn code.

Hình lấy mẫu tối đa 2500 pixel theo chỉ số trải đều; số đếm không lấy mẫu.
Các trục co giãn riêng cho dễ nhìn, không dùng diện tích màn hình để suy thể tích.
Kiểm thử gồm điểm trên mặt/cạnh/đỉnh, trùng tọa độ, nhiễu trong tolerance và
điểm nằm trong hộp bao nhưng ngoài mặt nghiêng. Đã kiểm tra xuất PNG/HTML/counts
từ checkpoint thực sự train trên fixture synthetic; không suy ra chất lượng
dự báo từ hình minh họa này.
