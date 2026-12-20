# Báo cáo sửa lệch theo Chương 2 — V8 (05/11/2026), miền luật sửa ở V9 (09/11/2026)

Biến thể hiện hành: `user_abcd_thesis_chapter2_v9`. V9 chỉ thay hình học miền luật của V8 (mục 0); các mục 1–8 bên dưới
mô tả V8 và vẫn đúng cho mọi phần khác. Checkpoint V8 và V7 không nạp được nữa.

## 0. V9 — miền luật là giao hai lăng trụ (09/11/2026)

**Nguồn.** Cách dựng GeoGebra của người dùng: <https://www.geogebra.org/3d/yvzsmuys>. Bản xuất đủ 62 đối tượng:
`paper/user_joint_fcm/geogebra_luat_hinh_thang.txt`, SHA256 `afbbc59e…ab66` (đã thêm vào
`paper/user_joint_fcm/manifest.json`, pipeline kiểm tra mã băm). Người dùng xác nhận đây là logic dựng hình đúng.

**Cách dựng.** Kéo hình thang biên độ `(a,b,c,d)` dọc trục HoD được lăng trụ `P_X = {0 ≤ z ≤ μ_X(y)}`; kéo hình thang pha
`(a′,b′,c′,d′)` dọc trục biên độ được `P_H = {0 ≤ z ≤ μ_H(x)}`. Miền luật `𝒱 = P_X ∩ P_H`, tương đương bao lồi của đáy
`[a′,d′] × [a,d]` ở `z = 0` và lõi `[b′,c′] × [b,c]` ở `z = 1` (điểm T, R, S, Q và E, F, G, H của GeoGebra; GeoGebra đặt
phần biên độ trên trục x, mã đặt trên trục y). Độ thuộc `μ = min(μ_X, μ_H)`. Status: **verified** theo cách dựng của
người dùng (khối GeoGebra trùng `four_point_rules.domain`; chiều cao bằng `min` trên 4.000 điểm ngẫu nhiên).

**Vì sao V8 sai.** V8 coi hai hình thang trên hai mặt phẳng tọa độ là mặt của khối và neo chân ở
`x0 = a′ − |a′|`, `y0 = a − |a|`. Khi đó độ cao các mặt trộn hai kênh, ví dụ mặt "phần pha" của luật `v1100` có
`z = 3.2613·y`. Cùng luật, điểm `(HoD 0.08; X 0.20)`: V8 cho 0.6523, V9 cho 0.1289; điểm `(0.01; 0.10)` nằm ngoài đáy:
V8 cho 0.3261, V9 cho 0. Lát cắt `z = 0.5` trên cặp ảnh 21:56→22:01: V8 có 26.257 pixel trong khối, V9 có 23.023
(chỉ 17.537 pixel chung).

| File | Thay đổi |
|---|---|
| `src/adaptive_spatial_cfis/thesis_chapter2.py` | Bỏ `anchors` và import `interior_vertical_firing`; thêm `prism_membership` (dòng 52–55); `_abcd_domain` (64–86) dựng bao lồi 8 điểm đáy + lõi; `flat_axes` dùng `a = d` hoặc `a′ = d′`; `firing` (146–172) tính `min(μ_X, μ_H)` tại điểm đã dịch |
| `src/adaptive_spatial_cfis/variant_config.py` | Tên biến thể `user_abcd_thesis_chapter2_v9` (dòng 70), policy `abcd_intersection_of_two_prisms_min_membership` (dòng 78) |
| `src/adaptive_spatial_cfis/pipeline.py` | Năm chỗ đổi v8 → v9 (dòng 49, 57, 62, 159, 165) |
| `configs/thesis_chapter2.yaml` | `variant_name` và policy miền luật V9; giữ nguyên các lựa chọn của người dùng (HoD trị tuyệt đối, `adam_alpha = 1e-3`) |
| `paper/user_joint_fcm/geogebra_luat_hinh_thang.txt`, `manifest.json` | Bản xuất GeoGebra và mã băm |
| `tests/test_thesis_chapter2.py` | Kiểm thử V9: khối trùng GeoGebra, `min` bằng chiều cao khối, lát cắt là hình của từng phần, mọi mốc là đỉnh, luật dẹt, dịch điểm vùng 2 |
| `docs/paper/vi_du_minh_hoa_3x3.py`, `giai_thich_chi_tiet_thuat_toan.md`, `ve_mien_luat_3d.py`, `ve_mien_luat_3d_tung_buoc.md`, hai bản thảo bài báo | Viết lại phần hình học theo V9 |

Không đổi: Step 4.1 (dịch điểm, hệ số δ theo từng pixel), CT 2.13–2.14, hai giai đoạn Adam, FCM và công thức ABCD.
Luật dẹt (`a = d` hoặc `a′ = d′`): độ thuộc `min` trên đường thẳng, không dịch điểm (assumed, giữ policy V8).

Kiểm thử: `pytest` toàn bộ 190 passed (09/11/2026).

**Chạy lại V9 trên cùng 180 ảnh của lần chạy V8** (`outputs/20261109_dataset_180_tu_git/picture`, lấy lại từ git bằng
`git show HEAD:data/picture/...`; 180/180 SHA256 trùng manifest đầu vào của lần chạy V8). Lần chạy V9:
`outputs/20261108T204636Z_quickstart_dataset_eb8f4979`, checkpoint SHA256 `bfb1868f…04d5`. Cùng cấu hình, seed 42, 125 ảnh
huấn luyện, 55 ảnh kiểm thử. RMSE thang 0–255, gộp mọi pixel; số đo thật, không phải số in trong luận án.

| Giao thức | V8 (`20261106T165016Z…5a217dd9`) | V9 | Persistence |
|---|---:|---:|---:|
| Online một bước (55 ảnh) | 16,393 | 16,420 | 16,359 |
| Đệ quy một mốc, bước 1 / 5 | 16,52 / 30,21 | 16,53 / 30,32 | 16,65 / 30,83 |
| Đệ quy cuốn chiếu 11 mốc, bước 1 / 5 | 16,44 / 39,63 | 16,46 / 39,75 | 16,42 / 39,76 |
| Thời gian huấn luyện | 3.726 s | 3.568 s | — |

Đổi hình học gần như không đổi độ chính xác: V9 kém V8 0,03 RMSE ở online và vẫn ngang persistence (−0,38%). Giai đoạn 1
của V9 dừng ở giới hạn 100 epoch (V8 dừng theo patience ở epoch 100). Thời gian đo trên cùng máy nhưng có tiến trình khác
chạy song song, nên không dùng để so tốc độ.
Lệnh chạy: `python run_upgraded_model.py` hoặc `python run_model.py --mode thesis_ch2`.
Cấu hình: `configs/thesis_chapter2.yaml`.

V4, V5, V6 giữ nguyên hành vi và checkpoint cũ. V6 vẫn chạy được bằng `--mode fcm_abcd`.
Đây là biến thể thực nghiệm có nhãn riêng, không phải tái lập Adaptive CFIS++ hay FWADAM+.

Nguồn đối chiếu:
- PDF người dùng gửi, in tr.24–57, SHA256 `d592ed07…5b42`. Đã xem trang render tr.36, 37, 40–43; các trang ví dụ tr.44–57 đọc qua text.
- Công thức ABCD đánh máy: `paper/user_joint_fcm/abcd_formula_typeset.png`, SHA256 `d0226b61…ec14`.

## 1. Kết quả kiểm tra công thức ABCD

| Thành phần công thức | Code | Kết luận |
|---|---|---|
| `b = v − ρ(v − Q25)`, `c = v + ρ(Q75 − v)` | `four_point_rules.py:58` | Khớp |
| `a° = Σ_{x≤b} u·x / Σ_{x≤b} u`, `d° = Σ_{x≥c} u·x / Σ_{x≥c} u` | `four_point_rules.py:63-67` | Khớp, kể cả điều kiện đuôi `x ≥ c` |
| `a = b − κ(b − a°)`, `d = c + κ(d° − c)` | `four_point_rules.py:70` | Khớp |
| `v` | V6 dùng trung vị có trọng số | **Lệch với Eq. (2.7) `b = V_j`, đã sửa ở V8** |

Công thức không định nghĩa `v`. V8 lấy `v = V_j`, người dùng đã xác nhận ý nghĩa giống `b` của abc, vì Bước 3 sinh luật từ tâm cụm (tr.39–40) và
vì với `ρ = 0`, `κ = 1` công thức suy biến đúng về Eq. (2.7)–(2.9). Status **confirmed by user**.
Tôi không đổi `ρ = 0.5`, `κ = 2`.

## 2. Các phần đã sửa

Status: **verified** là có số in hoặc công thức làm bằng chứng và có test; **assumed** là lựa chọn
có tên vì nguồn không quy định.

| # | Bước | Trước (V6) | Sau (V8) | File và dòng | Nguồn | Status |
|---|---|---|---|---|---|---|
| 1 | 2 | FCM trên thang 0–255 | FCM trên [0,1] | `four_point_rules.py:156-160`; `variant_model.py:127-129` | Bước 2.1 tr.46 | verified |
| 2 | 3 | `v` là trung vị | `v = V_j` cho cả hai kênh | `four_point_rules.py:37,40-41,55,177-178` | Eq. (2.7), (2.10) | confirmed by user |
| 3 | 3 | Gộp/bỏ luật, trần 24 | Không rà soát, luật mọi ảnh cộng dồn, trần FIFO 60 | `variant_model.py:137-148`; yaml `max_rules` | Bước 3 tr.50 | assumed |
| 4 | Test | Luật cập nhật cả lúc test | Khóa hệ luật sau huấn luyện | `variant_model.py:102-104`; `variant_config.py:231-232` | Hình 2.1 | assumed |
| 5 | 4.1 | Điểm ngoài có độ thuộc 0 | Lấy trị tuyệt đối phần âm, vùng 1 nhân δ, vùng 2 chia δ | `thesis_chapter2.py:113-163` | Bước 4.1 tr.52 | verified cho δ chung, assumed cho δ từng pixel |
| 6 | 4.2 | `min` hai hình thang | Chóp đáy ngũ giác, đỉnh mở rộng thành mặt phẳng lõi | `thesis_chapter2.py:27-36,81-111,166-188` | tr.51–53, Hình 2.3 | verified khi `b = c`, assumed cho mở rộng |
| 7 | 4.2 | Trung bình DEF nhân độ thuộc, có β, bias | Eq. (2.13), (2.14): DEF riêng từng luật, chia Σμ, không β | `thesis_chapter2.py:190-221`; `variant_model.py:417-421` | Eq. (2.13)–(2.14) | verified |
| 8 | 5 | FWADAM+ | ADAM theo Thuật toán 2.1 | `thesis_chapter2.py:275-304`; `variant_model.py:53-56` | Thuật toán 2.1 tr.43 | verified, trừ hộp giới hạn |
| 9 | 5–6 | Học đồng thời β, `h`, γ | Học `h`, `h′` trước, rồi học α | `variant_model.py:306-378`; `thesis_chapter2.py:231-272,307-313` | Bước 5, 6 | assumed cho hàm mục tiêu từng kênh |
| 10 | 6 | Eq. (2.18), (2.19) | Giữ nguyên dạng, hiện thực lại | `thesis_chapter2.py:199-221` | Eq. (2.18)–(2.19) | verified |

## 3. File thay đổi

| File | Dòng | Nội dung |
|---|---|---|
| `src/adaptive_spatial_cfis/thesis_chapter2.py` | mới, 313 dòng | Toàn bộ kernel V8 |
| `src/adaptive_spatial_cfis/four_point_rules.py` | 26-34, 37, 40-46, 54-57, 72-87, 156-160, 177-178 | `classify_shape`, `center`, `keep_shapes`, thang FCM |
| `src/adaptive_spatial_cfis/variant_config.py` | 70-84, 110-116, 146-150, 221-232, 243 | Tên biến thể, policy, kiểm tra cấu hình |
| `src/adaptive_spatial_cfis/variant_model.py` | 23-25, 53-56, 102-104, 125-129, 137-148, 220-221, 306-378, 387-389, 417-421 | Nối V8 vào huấn luyện, dự báo |
| `src/adaptive_spatial_cfis/pipeline.py` | 49, 57, 62, 159-162, 165 | Manifest và `optimizer_trace.json` |
| `src/adaptive_spatial_cfis/domain_export.py` | 8-9, 24, 37-41, 66 | Hình 3D dùng đúng hình học V8, bỏ qua luật không có thể tích |
| `run_model.py` | 21, 35, 45-47 | Thêm `--mode thesis_ch2` |
| `run_upgraded_model.py` | 1, 14 | Mặc định chuyển sang V8 |
| `configs/thesis_chapter2.yaml` | mới | Cấu hình V8 |
| `paper/user_joint_fcm/manifest.json` | thêm mục | Hash công thức và PDF |
| `src/adaptive_spatial_cfis/variant_rules.py` | kiểm tra biên 8 mốc | Cho phép `a ≤ b ≤ c ≤ d` |
| `tests/test_thesis_chapter2.py` | mới, 303 dòng | Xem mục 4 |
| `tests/test_thesis_integrated.py` | 161 | Lệnh mặc định đổi từ `fcm_abcd` sang `thesis_ch2` |

## 4. Kiểm thử

`pytest tests`: **186 passed**. Các test chính trong `tests/test_thesis_chapter2.py`:

| Test (dòng) | Chứng minh |
|---|---|
| `test_typeset_formula_by_hand` (29) | Công thức ABCD tính tay khớp code |
| `test_rho0_kappa1_reduces_to_eqs2_7_to_2_9` (41) | `ρ = 0`, `κ = 1` về đúng Eq. (2.7)–(2.9) |
| `test_domain_reduces_to_printed_membership` (51) | DF = 0.5782 và 0.7810 như tr.53 |
| `test_shared_delta_3_reproduces_printed_memberships_pp53_55` (57) | δ = 3 khớp 16/18 giá trị in, sai lệch < 0.0008 |
| `test_eq2_13_recovers_printed_rulewise_form` (90) | Dạng Eq. (2.13); `h = (1,1,1,1)` tại `b = c` bằng `(1,2,1)` |
| `test_gradients_match_finite_differences` (112) | Gradient giải tích khớp sai phân |
| `test_adam_matches_algorithm_2_1_by_hand` (135) | ADAM khớp tính tay |
| `test_v8_pipeline_stages_freeze_and_checkpoint` (160) | Hai giai đoạn, không rà soát, khóa luật, lưu và nạp checkpoint |
| `test_v6_center_stays_median` (199) | V6 không đổi |

Ngoài test: với số in tr.53–56, Eq. (2.13) khớp 9 giá trị `O*_Rel` với sai lệch tối đa 3.8e-7.
Công thức cũ của code, dù chọn hệ số tốt nhất, vẫn lệch 0.0026.

## 5. Kết quả chạy thật

Dữ liệu: 15 ảnh hiện có trong `data/picture`, 10 train, 5 test, thay thế chứ không phải dữ liệu gốc.
Chạy trên máy này, không so được với bảng số của bài báo.
Chạy V8 mặc định `1e-3`: `outputs/20261104T183950Z_quickstart_dataset_b69827f4`. Chạy `1e-4`: `outputs/20261104T180205Z_quickstart_dataset_ec986503`.

RMSE trên thang 0–255, gộp mọi pixel của 5 ảnh test:

| Cấu hình | α sau học | Online | Recursive |
|---|---|---|---|
| Giữ nguyên ảnh trước (mốc so sánh) | — | 11.25 | 18.79 |
| V6 | 0.011 | 12.51 | 22.35 |
| V8, `adam_alpha = 1e-4` (số in trong luận án) | 0.420 | 22.26 | 47.33 |
| **V8, `adam_alpha = 1e-3` (mặc định từ 05/11/2026, người dùng chọn)** | 0.089 | 11.54 | 20.53 |
| V8, `adam_alpha = 1e-2` | 0.067 | 11.43 | 19.96 |
| V7 đã thay, lần lượt `1e-4`, `1e-3`, `1e-2` | 0.420, 0.080, 0.057 | 22.81, 11.58, 11.40 | 43.52, 20.49, 19.53 |

- Dòng `1e-3` và `1e-2` là thử độ nhạy bằng script ngoài pipeline, chỉ đổi learning rate.
- `adam_alpha = 1e-3` là lựa chọn của người dùng, **khác** Thuật toán 2.1 (in `1e-4`). Đây là độ lệch có chủ đích so với PDF.
- Với `1e-4`, hệ số gần như chưa học: `h` chỉ trong 0.95–1.05, α còn 0.42.
- Với `1e-2`, `h` chạm hai đầu hộp giới hạn (0.001 và 2.0), nên cấu hình này không sạch.
- Sửa hình học từ V7 sang V8 chỉ đổi RMSE rất ít; riêng recursive ở `1e-4` xấu đi rõ (43.52 lên 47.33).
- Chưa cấu hình nào thắng mốc giữ nguyên ảnh trước trên 5 ảnh test này. Mẫu quá nhỏ để kết luận chung.

Chẩn đoán lần chạy V8 `1e-4`: 45 luật; 58% cặp pixel–luật cần dịch điểm; không có điểm nào không dịch được;
không pixel nào có tổng độ thuộc bằng 0; cả 360 góc của 45 luật đều còn là đỉnh của vùng luật.

## 6. Vấn đề còn mở

1. **δ chung hay δ từng pixel.** Luận án dùng một δ, ví dụ δ = 3 cho mọi điểm và cả hai luật. Phép tìm δ
   nguyên văn không có nghiệm tổng quát (B04), nên V8 chọn trung điểm khoảng khả thi của từng pixel.
   Giá trị khác ví dụ: pixel 3, luật 1 là 0.3825, số in là 0.2303.
2. **HoD có dấu hay trị tuyệt đối.** Eq. (2.2) có dấu, ví dụ tr.45 là trị tuyệt đối. V8 giữ có dấu, vì
   Bước 4.1 có nhánh cho giá trị âm. Mâu thuẫn A01 vẫn còn. Hệ quả: `a′ < 0` ở mọi luật, trong khi
   hình ngũ giác của luận án giả định `a′ > 0`.
3. **Mở rộng hình chóp sang ABCD** là thiết kế của tôi, nguồn chỉ cho công thức biên. Cần bạn duyệt.
4. **Learning rate:** đã chọn `1e-3`, lệch có chủ đích so với số in `1e-4`, xem mục 5.
5. **ε chưa đạt.** Đưa FCM về [0,1] chưa đủ: cả 9/9 cặp ảnh vẫn dừng ở cap 30 vòng. Trước đó tôi nhận định
   việc đưa về [0,1] sẽ giải quyết; nhận định đó sai. Luận án cho phép dừng ở cap.
6. **`rules.max_rules = 60`** là giới hạn tài nguyên, không có nguồn. Với 525 ảnh chỉ còn luật của 12 cặp ảnh cuối.
7. **Không làm theo ví dụ ở 2 chỗ:** ghép `X2` với hiệu tới `Ảnh 3 − Ảnh 2` (dùng ảnh tương lai), và Eq. (2.18)
   dùng Ảnh 1 để dự đoán Ảnh 3. Code dùng hiệu lùi và ảnh liền trước, theo công thức.
8. **Số in không tái lập được:** `U⁽¹⁾` trở đi tr.48–49, độ lệch 0.2623, pixel 2 tr.54, DEF tr.55.
9. **"Loại bỏ nhiễu" Bước 6.3** không có định nghĩa. Code chỉ làm tròn, khớp cả 9 số in.
10. **`rule weights`:** Hình 2.1 có ô "trọng số luật", nhưng Eq. (2.13) và Thuật toán 2.1 không có. V8 theo công thức.
11. **Tách `ADAM` khỏi FWADAM+** chỉ đúng với Chương 2. Mục tiêu dự án (Adaptive CFIS++) vẫn cần FWADAM+ và rà soát luật.

## 7. Đính chính báo cáo trước

- Tôi ghi `h` khởi tạo là lệch. Thực tế `(1,1,1,1)` là đúng, vì tại `b = c` nó cho `(a+2b+c)/4`, bằng `(1,2,1)` của luận án.
- Tôi nêu HoD trị tuyệt đối khác Eq. (2.2) mà ban đầu chưa nêu ví dụ tr.45 dùng trị tuyệt đối.

## 8. Xác nhận của người dùng và nâng cấp V8

Người dùng xác nhận: tư tưởng giống Chương 2; `abcd` thay `abc` và giữ cùng ý nghĩa; mỗi bộ `abcd`, `a′b′c′d′`
tạo đường thẳng, tam giác hoặc hình thang.

Ý nghĩa trong luận án: `(a,b,c)` là mặt `ACB′`, `(a′,b′,c′)` là mặt `A′C′B′` của khối chóp (Hình 2.3, 2.5).
Vì vậy `abcd` phải tạo **mặt** `ABCD`, và mặt này chiếu xuống đúng đồ thị `(a,0),(b,1),(c,1),(d,0)`.

Các dạng hình theo công thức, với `κ > 0` (luôn có `a ≤ b ≤ c ≤ d`, vì `c − b = ρ(Q75 − Q25) ≥ 0`):

| Dạng | Điều kiện | Khi nào xảy ra |
|---|---|---|
| Hình thang | `a < b < c < d` | Mặc định `ρ > 0` |
| Tam giác | `b = c` | `ρ = 0` hoặc `Q25 = Q75` |
| Đường thẳng | `a = b = c = d` | Kênh hằng trên toàn ảnh, ví dụ hai ảnh giống hệt thì HoD = 0 |
| Dạng vuông, chữ nhật | `a = b` hoặc `c = d` | Dữ liệu tập trung ở mép; là trường hợp riêng của tam giác, hình thang |

Lỗi phát hiện ở V7 và cách sửa:

| Lỗi V7 | Bằng chứng | Sửa ở V8 | Chỗ sửa |
|---|---|---|---|
| Góc `A` mất khỏi vùng luật, `a` không có tác dụng | 45/45 luật | Neo `x0 = a′ − abs(a′)`, `y0 = a − abs(a)`; với `a, a′ > 0` về đúng luận án | `thesis_chapter2.py:27-36` |
| Đường thẳng bị ép thành hình khác bằng `min_half_width` | Hợp đồng cũ `a < b ≤ c < d` | `keep_shapes=True`: giữ `a ≤ b ≤ c ≤ d`, chỉ gộp sai số làm tròn | `four_point_rules.py:72-87`, `variant_rules.py` |
| Hai ảnh giống hệt làm vùng luật phẳng, có thể gây lỗi | HoD hằng bằng 0 không có thể tích 3D | Tính độ thuộc trực tiếp trên mặt phẳng đó | `thesis_chapter2.py:39-78,166-188` |

Test mới: `test_formula_keeps_every_shape_without_widening`, `test_every_boundary_is_a_domain_vertex`,
`test_two_faces_project_to_the_abcd_graphs`, `test_each_boundary_changes_the_domain`,
`test_constant_zero_hod_is_flat_face`, `test_v8_identical_frames_train_with_zero_hod`.

Số đo trên dữ liệu thật: 90/90 kênh là hình thang. Với `ρ = 0.5`, tam giác và đường thẳng chỉ xuất hiện khi dữ liệu suy biến.
`V_j` nằm trong lõi `[b, c]` ở cả 90/90 kênh.

Giả định còn lại về hình học: mặt phẳng lõi `[b′,c′] × [b,c]` nối hai mặt và cách neo khi `a′ < 0`.
