# Thiết kế thử nghiệm mờ bức tranh cho ABCD Spatial CFIS

**Bản thảo để nhóm duyệt trước khi lập trình** · 13/12/2026 · [Ghi chú, ảnh bảng và mốc video](ghi_chu_hai_buoi_hop_pfs.md)

**Khuyến nghị.** Giữ V9 làm đối chứng. Trước tiên cho một cặp pixel–luật đi trọn từ tọa độ gốc đến bốn giá trị, rồi tính tay trên hai luật. Sau đó mới học tham số. Cần so sánh hai cách tổng hợp vì gộp hết các luật vào một số $W_i$ trước khi nhân DEF sẽ làm mất liên hệ giữa độ phù hợp và đầu ra riêng của từng luật.

Mốc kiểm tra là nhánh **nang-cap-theo-toan-moi**, commit **37676b3**. Đây là đề xuất cho một biến thể nghiên cứu có nhãn riêng. Chưa thay đổi thuật toán, chưa huấn luyện và chưa đo cải thiện. Các tên mô-đun mới bên dưới chỉ là gợi ý thiết kế.

## 1. Luồng hiện tại và luồng đề xuất

[run_upgraded_model.py](../../run_upgraded_model.py) truyền chế độ **thesis_ch2** cho [run_model.py](../../run_model.py), từ đó nạp [thesis_chapter2.yaml](../../configs/thesis_chapter2.yaml). Cấu hình chỉ rõ **user_abcd_thesis_chapter2_v9**, dù mô tả đầu tệp chạy còn ghi V7. Bảng dùng cách chia bảy bước của [tài liệu thuật toán](giai_thich_chi_tiet_thuat_toan.md), mục 1–8 và [bản thảo tiếng Việt](abcd_spatial_cfis_q1_draft_vi.md), mục IV, phụ lục A.

| Bước | V9 đang chạy | Bản thử theo hai buổi họp |
|---|---|---|
| 1. Tiền xử lý | RGB thành xám, chia 255, HoD tuyệt đối giữa hai ảnh | Giữ nguyên để so sánh. |
| 2. FCM | Phân cụm chung $(X,\mathrm{HoD})$, mặc định 5 cụm mỗi cặp ảnh, $m=2$ | Giữ $V,U$ và dữ liệu dùng tính mốc. Không dùng $U$ của FCM thay cho độ thuộc hình học. |
| 3. Sinh luật | Hai bộ ABCD, $\rho=\kappa=0{,}5$, tối đa 60 luật theo FIFO | Khởi đầu như V9. Thử học $\rho_j,\kappa_j$ theo luật ở giai đoạn sau. |
| 4. Miền luật | Giao hai lăng trụ, độ cao bằng min hai kênh | Giữ hình. Xuất thêm vị trí gốc, độ cao và khoảng cách ngoài đáy. |
| 5. Suy diễn | Với luật không dẹt, thử dịch điểm ngoài bằng $\delta$ trước khi tính một độ thuộc | Phân loại điểm gốc, trả bốn giá trị cho mỗi cặp pixel–luật theo buổi 1. |
| 6. Dự báo | Mỗi luật có $h_j,h'_j$ riêng. Chuẩn hóa độ thuộc theo luật, sau đó nhân DEF | Dùng $h,h'$ chung. Thử cách tính $W_i$ của buổi 2 và đối chứng giữ trọng số theo luật. |
| 7. Học | Adam học $h,h'$ rồi học $\alpha$ trên tập luật cố định. Mục tiêu từng giai đoạn là căn tổng bình phương sai số | Thử RMSE ảnh cuối, học β và hai bộ $h,h'$ trước, rồi mới mở nhóm hình học. Cần ghi rõ xử lý $\alpha$. |

Theo cách chia sáu bước trước đây, thay đổi lớn nằm ở **nội suy đầu ra, huấn luyện và dự báo**, cùng phần học mốc ở bước sinh luật.

**Luồng tính cho một ảnh**

Ảnh trước và ảnh hiện tại → $X,\mathrm{HoD}$ → đối chiếu từng luật ABCD → vị trí gốc và $z$ hoặc $r$ → $q_{ij}$ → nhân trọng số $B_{ijc}$ → gộp theo phương án A hoặc B → hai kênh dự báo → ảnh kế tiếp.

FCM và sinh luật chạy trên phần huấn luyện. Khi dự báo, lấy luật từ mô hình đã học. Ảnh thật kế tiếp chỉ làm nhãn hoặc dùng để đánh giá sau dự báo.

## 2. Hình học và bộ bốn của buổi 1

**Đã kiểm tra ở V9** · [thesis_chapter2.py](../../src/adaptive_spatial_cfis/thesis_chapter2.py), dòng 28–64 và 93–174. Tọa độ hình học đảo thứ tự so với đầu vào FCM. Đặt $x=\mathrm{HoD}_i$, $y=X_i$, $P_i=(x,y)$. Đáy của luật $j$ và chiều cao tại chính pixel là

$$
D_j=[a'_j,d'_j]\times[a_j,d_j],\qquad
z_{ij}=\min(\mu_{H,j}(x),\mu_{X,j}(y)).
$$

**Đề xuất hình học cho bản thử.** Phân loại trên hình chiếu xuống đáy theo [classify_projection](../../src/adaptive_spatial_cfis/domain_inspection.py), dòng 40–67. Nếu kiểm tra “nằm trong khối 3D” tại $z=0$, toàn bộ điểm trong đáy có thể bị gọi là điểm biên. Không dùng cách đó. Trong nhánh thử, bỏ qua dịch $\delta$ để giữ đúng vị trí trước khi lập bộ bốn. V9 vẫn giữ phép dịch làm đối chứng.

Với điểm ngoài, thử khoảng cách Euclid đến **điểm gần nhất trên đáy**. Đây là cách cụ thể hóa đề xuất ở buổi 1, chưa được nhóm chốt.

$$
r_{ij}=\sqrt{\max(a'_j-x,0,x-d'_j)^2+\max(a_j-y,0,y-d_j)^2}.
$$

Điểm gần cạnh được hạ vuông góc xuống cạnh. Điểm vượt cả hai trục đi tới góc. So sánh riêng với khoảng cách nhỏ nhất tới bốn **đỉnh** như các đoạn trên hình. Ví dụ với đáy $[0,1]^2$, điểm $(1{,}1;\ 0{,}5)$ cách mép $0{,}1$ nhưng cách đỉnh gần nhất $\sqrt{0{,}26}\approx0{,}5099$. Chưa có cơ sở để cộng bốn khoảng cách.

**Theo bảng buổi 1, 23:38** · thứ tự dương, trung tính, âm, từ chối. Ký hiệu $\lambda$ là tỷ lệ chia phần dư của buổi 1. Không gộp nó với β của buổi 2 hay các hệ số động lượng của Adam.

$$
q_{ij}=
\begin{cases}
(z,\lambda(1-z),(1-\lambda)(1-z),0) & \text{trong},\\
(0,\lambda,1-\lambda,0) & \text{viền},\\
(0,0,1-e^{-r},e^{-r}) & \text{ngoài}.
\end{cases}
$$

**Ngoại lệ phải ghi thành quy ước trước khi chạy.**

- Viền có độ cao 0 với sườn thông thường. Nếu $a=b$ hoặc $c=d$ thì cạnh đứng có thể có độ thuộc dương. Khi $a=b=c=d=s$, kênh đó bằng 1 đúng tại $s$ và bằng 0 ở ngoài. Đề xuất ưu tiên độ cao trực tiếp khi điểm nằm trên phần suy biến và $z>0$, đồng thời lưu nhãn hình học riêng. Ép mọi mép về 0 sẽ triệt tiêu luật dạng đoạn đứng. Không tự nới rộng mốc.
- Với luật dẹt, tính khoảng cách trực tiếp đến đoạn hoặc điểm. Không dựa vào bộ đếm 3D vốn bỏ qua luật dẹt. Phân biệt sai số kiểm tra mép với điều kiện trùng đúng của singleton. Ghi dung sai vào cấu hình.
- Chưa rõ phạm vi $\lambda$. Bản tính tay dùng $0{,}5$ để minh họa. Khi thử nghiệm ban đầu nên cố định và công bố, vì bên trong luật hai phần dư luôn tỷ lệ với nhau. Nếu học luôn cả $\lambda$ và $B$, nhiều tổ hợp có thể tạo cùng đóng góp.

## 3. Hai cách đưa bộ bốn vào dự báo

Gọi $B_{ijc}$ là trọng số của pixel $i$, luật $j$, thành phần $c$. Đặt $S_{ij}=\sum_c B_{ijc}q_{ijc}$. Đề xuất hệ số không âm, tổng dương. Với $p_j=(a_j,b_j,c_j,d_j)$ và $p'_j$ tương tự, hai bộ bốn hệ số **dùng chung** cho ra DEF riêng từng luật

$$
D^X_j=\frac{h\cdot p_j}{\sum_c h_c},\qquad
D^H_j=\frac{h'\cdot p'_j}{\sum_c h'_c}.
$$

### A · Bản thử bám bảng buổi 2 và bài được chiếu

Buổi 2, 16:20–18:39 và 23:10–23:25. Dùng tổng chung, chưa thêm số hạng chệch. Phần sau theo [bài Co-Spatial CFIS+](../../A-new-co-learning-method-in-spatial-complex-fuzzy-inference-systems-for-change-detection.pdf), công thức (15)–(18), trang 4530 và ví dụ trang 4545.

$$
W_i=\frac{\sum_j S_{ij}}{\sum_j\sum_c B_{ijc}},\qquad
O_{i,\mathrm{Rel}}=W_i\frac{\sum_j D^X_j}{R},\qquad
G_i=W_i\frac{\sum_j D^H_j}{R}.
$$

Giữ một số $W_i$ cho cả hai kênh. Cách này không còn phân biệt luật nào đóng góp nhiều hơn khi lấy trung bình DEF. Nếu hoán đổi hai DEF mà giữ nguyên $W_i$, kết quả không đổi.

### B · Đối chứng do người phân tích đề xuất, giữ cách gộp theo luật của V9

$$
s_{ij}=\frac{S_{ij}}{\sum_c B_{ijc}},\qquad
\omega_{ij}=\frac{s_{ij}}{\sum_\ell s_{i\ell}},\qquad
O_{i,\mathrm{Rel}}=\sum_j\omega_{ij}D^X_j,\qquad
G_i=\sum_j\omega_{ij}D^H_j.
$$

Cách B giữ liên hệ giữa mức phù hợp và DEF của từng luật, nhưng chuẩn hóa có thể khuếch đại các điểm số đều rất nhỏ. Cần theo dõi riêng pixel ngoài mọi luật. Nếu tổng điểm bằng 0, đề xuất giữ $X_i$ và ghi cờ như V9. Tổng hệ số $B$ bằng 0 là cấu hình không hợp lệ, cần báo lỗi riêng.

### Phần cuối cho cả hai cách

$$
O_{i,\mathrm{Pha}}=X_i(1+G_i),\qquad
\widehat X_i^{(t+1)}=\alpha O_{i,\mathrm{Rel}}+(1-\alpha)O_{i,\mathrm{Pha}}.
$$

Đây là hệ số $\gamma$ trong bài được chiếu và gọi là $\alpha$ ở nhánh Chương 2. Buổi 2 nêu ba nhóm cần học, chưa nói rõ có tiếp tục học riêng hệ số này. Khi đối chiếu A và B, dùng cùng một giá trị cố định đã công bố, sau đó thử mở lại giai đoạn học $\alpha$ của V9.

## 4. Ví dụ tính tay cùng một pixel

Dữ liệu tự đặt để kiểm tra công thức, không phải kết quả chạy trên ảnh vệ tinh. Chọn $X=0{,}30$, $\mathrm{HoD}=0{,}05$, $\lambda=\alpha=0{,}5$, $h=h'=(1,1,1,1)$.

| Luật | ABCD biên độ | ABCD pha | $D^X_j$ | $D^H_j$ |
|---|---|---|---:|---:|
| 1 | (0.20, 0.40, 0.50, 0.70) | (0.01, 0.03, 0.07, 0.09) | 0.45 | 0.05 |
| 2 | (0.40, 0.50, 0.60, 0.70) | (0.02, 0.04, 0.10, 0.12) | 0.55 | 0.07 |

1. **Luật 1.** Pixel ở trong. Độ thuộc biên độ là $(0{,}30-0{,}20)/(0{,}40-0{,}20)=0{,}5$, pha bằng 1. Vậy $z=0{,}5$ và $q_1=(0{,}5;\ 0{,}25;\ 0{,}25;\ 0)$.
2. **Luật 2.** Biên độ dưới chân trái 0,10, HoD nằm trong lõi. Khoảng cách đến cạnh là 0,10. Suy ra $q_2\approx(0;\ 0;\ 0{,}095163;\ 0{,}904837)$.
3. **Trọng số minh họa.** Dùng cùng $B=(1;\ 0{,}3;\ 0;\ 0{,}1)$ cho mỗi luật. Khi đó $S_1=0{,}575$, $S_2\approx0{,}090484$, tổng hệ số mỗi luật là 1,4.
4. **Cách A.** $W=(0{,}575+0{,}090484)/2{,}8\approx0{,}237673$. Nhánh thực là $0{,}237673\times0{,}5$. Nhánh pha là $0{,}30(1+0{,}237673\times0{,}06)$.
5. **Cách B.** Hai tổng hệ số bằng nhau nên $\omega_1=0{,}575/(0{,}575+0{,}090484)\approx0{,}864033$, $\omega_2\approx0{,}135967$. Nhân từng trọng số với DEF tương ứng rồi cộng.

| Cách | Nhánh thực | $G_i$ | Nhánh pha sau biến đổi | Ảnh cuối tại pixel |
|---|---:|---:|---:|---:|
| A | 0.118836 | 0.014260 | 0.304278 | **0.211557** |
| B | 0.463597 | 0.052719 | 0.315816 | **0.389706** |

Hai kết quả khác nhau ngay khi dùng chung dữ liệu và tham số. Chưa có ảnh đích để kết luận cách nào chính xác hơn.

## 5. Ba kiểm tra toán học cần làm trước khi tối ưu

**1. Đồng nhất trọng số có thể làm mất tín hiệu.** Nếu bốn hệ số của luật $j$ bằng nhau và cùng bằng $b_{ij}>0$, thì $S_{ij}=b_{ij}$ vì tổng bốn thành phần bằng 1. Cách A cho $W_i=\sum_j b_{ij}/(4\sum_j b_{ij})=1/4$. Cách B cho mọi luật trọng số $1/R$. Khi đó phần suy diễn không phân biệt điểm trong và ngoài. Ảnh cuối vẫn có thể khác giữa các pixel do thừa số $X_i$. Đây là tính chất tại bộ tham số đó, không chứng minh rằng mô hình không thể học. Kiểm tra cả khởi tạo đều và không đều.

**2. Xa hơn có làm luật yếu hơn không?** Với một bộ $B$ cố định và điểm ngoài, tử số của luật bằng

$$
S(r)=B_3+(B_4-B_3)e^{-r},\qquad S'(r)=(B_3-B_4)e^{-r}.
$$

Muốn đóng góp giảm khi ra xa thì cần $B_3<B_4$. Muốn tiến về 0 thì cần thêm $B_3=0$. Nếu để Adam học tự do, chiều này có thể đảo. Khi đi qua viền thường, muốn tử số liên tục cần $B_4=\lambda B_2+(1-\lambda)B_3$. Đây là các điều kiện suy ra cho công thức tạm, chưa phải ràng buộc nhóm đã thông qua. Trên tọa độ chuẩn hóa, $r=0{,}1$ vẫn cho $e^{-r}\approx0{,}905$. Thử độ nhạy theo khoảng cách trước khi nghĩ đến việc thêm hệ số thang đo.

**3. Học mốc sẽ làm thay đổi chính mẫu dùng tính mốc.** Trong [four_point_boundaries](../../src/adaptive_spatial_cfis/four_point_rules.py), dòng 37–88, thay $\rho$ sẽ đổi $b,c$, từ đó có thể đổi tập $x\le b$ và $x\ge c$. Cần tính lại hai trung bình đuôi với $U$ gốc, rồi mới tính $a,d$ theo $\kappa$. Thay mốc còn có thể đổi nhãn trong, viền, ngoài. Gradient theo từng miền trơn không mô tả được bước nhảy tại ngưỡng. Adam chỉ cập nhật từ gradient đã tính. Lớp Adam hiện tại không tự sinh đạo hàm cho các công thức mới.

## 6. Cấu trúc triển khai đề xuất

Giữ riêng cấu hình V9 và hai nhánh A, B. Không thay chế độ mặc định của lệnh chạy hiện tại. Mọi đường dẫn mô-đun dưới đây tính từ [src/adaptive_spatial_cfis](../../src/adaptive_spatial_cfis). Các tệp có chữ **mới** chưa được tạo.

| Thành phần | Điểm nối hiện tại | Trách nhiệm khi nâng cấp |
|---|---|---|
| Chọn biến thể | [variant_config.py](../../src/adaptive_spatial_cfis/variant_config.py) · validate_variant_config, [run_model.py](../../run_model.py) | Khai báo riêng phương án gộp, cách đo khoảng cách, $\lambda$, chia sẻ β, hệ số chệch, luật dẹt và lịch học. Tránh để nhánh mới rơi vào đường histogram do điều kiện nhận diện tên biến thể. |
| Dữ liệu và luật | [variant_model.py](../../src/adaptive_spatial_cfis/variant_model.py) · _decode, _hod, update_rules · [four_point_rules.py](../../src/adaptive_spatial_cfis/four_point_rules.py) · fcm_rules | Tái sử dụng tiền xử lý, FCM, phân vị và mốc hiện tại. Gắn dữ liệu nguồn theo mã luật còn giữ lại. Để học mốc có thể lưu mẫu và $U$ hoặc bảng giá trị đã sắp xếp với tổng tích lũy $U,Ux$ cho từng kênh. Chỉ lưu tám mốc hoặc ma trận FCM của cặp cuối là thiếu. |
| Hình học · **mới** picture_geometry.py | [thesis_chapter2.py](../../src/adaptive_spatial_cfis/thesis_chapter2.py) · channel_membership, prism_membership | Nhận điểm gốc và tám mốc, trả vị trí, $z$, $r$ và cờ suy biến. Không gọi firing của V9 trước bước này vì nó đã dịch điểm. |
| Mờ bức tranh · **mới** picture_membership.py | Ba dòng công thức buổi 1 | Nhận vị trí và $z,r,\lambda$, trả bộ bốn theo thứ tự cố định. Kiểm tra khoảng giá trị, tổng và số hữu hạn. |
| Nội suy · **mới** picture_inference.py | [inference/interpolation.py](../../src/adaptive_spatial_cfis/inference/interpolation.py), [inference/dependency.py](../../src/adaptive_spatial_cfis/inference/dependency.py), thesis_chapter2.defuzzify | Tách riêng tổng hợp A và B. Hàm interpolate cũ nhận $R+1$ hệ số kèm chệch, không nhận $4R$. Có thể dùng combine_channels cho A sau khi tính $W_i$. B cần nhân trọng số từng luật trước khi cộng. |
| Tham số và học · **mới** picture_training.py | [variant_training.py](../../src/adaptive_spatial_cfis/variant_training.py) · pack_parameters, [thesis_chapter2.py](../../src/adaptive_spatial_cfis/thesis_chapter2.py) · coefficient_masks, ThesisAdam.step | Lưu riêng từng nhóm tham số, quy tắc ràng buộc, đạo hàm và trạng thái Adam. V9 dùng độ dài $9R+2$ và mặt nạ chỉ cho $h,h',\alpha$. Cần tránh cắt nhầm đoạn vector. |
| Điều phối | [variant_model.py](../../src/adaptive_spatial_cfis/variant_model.py) · fit, _training_triples, _fit_chapter2, predict_next, forecast, save, load | Chọn cùng một hàm suy diễn cho học và dự báo. Lưu phiên bản mô hình riêng, thứ tự luật, kích thước ảnh, cách chia sẻ β, quy ước và tham số. Chặn đọc nhầm bản lưu V9. |
| Báo cáo | [domain_export.py](../../src/adaptive_spatial_cfis/domain_export.py) | Đếm vị trí điểm gốc theo luật. Với một pixel truy vết được $q,B,S,W$ hoặc $\omega$, hai DEF, hai nhánh và ảnh cuối. Tách đếm luật dẹt, số pixel ngoài mọi luật và số có đóng góp dương. |

### Kích thước dữ liệu và cách chia sẻ

Gọi $N$ là số pixel trong một ảnh, $M$ là số pixel trong một khối xử lý, $R$ là số luật đang giữ.

| Dữ liệu | Kích thước | Ghi chú |
|---|---|---|
| Mốc | $R\times8$ | Thứ tự $a,b,c,d,a',b',c',d'$. |
| Vị trí, độ cao, khoảng cách | Mỗi bảng $M\times R$ | Sinh theo khối để giới hạn RAM. |
| Bộ bốn | $M\times R\times4$ | Mỗi pixel có một bộ riêng cho từng luật. |
| β đúng chỉ số được mô tả | $N\times R\times4$ nếu học tự do theo tọa độ | Phải dùng chỉ số pixel gốc qua lấy mẫu và chia khối. Cần chính sách khi đổi vùng ảnh hoặc độ phân giải. |
| Hệ số giải mờ | $4+4$ | Hai vector dùng chung. Đạo hàm của một hệ số phải cộng đóng góp từ mọi luật. |
| Tham số hình học | Đề xuất $R\times2$ | Một cặp $\rho_j,\kappa_j$ cho hai kênh của một luật trước khi thử tách kênh. |

Với 300.000 pixel và 60 luật, β tự do có 72 triệu giá trị. Riêng β dùng 576 MB ở float64. Cộng hai moment Adam và gradient là khoảng 2,304 GB theo đơn vị thập phân, chưa tính bộ bốn và dữ liệu ảnh. Chia khối giảm bộ nhớ tạm nhưng không tự giảm số tham số. Đề nghị kiểm tra đúng ba chỉ số trên ảnh nhỏ. Nếu dùng $R\times4$ chia sẻ theo pixel trên ảnh lớn, phải báo cáo thành biến thể riêng vì chỉ còn 240 tham số β.


## 7. Trình tự thử nghiệm và điều kiện đi tiếp

| Mốc | Việc làm ở lần triển khai tới | Điều kiện để đi tiếp |
|---|---|---|
| 0 · V9 | Ghi cấu hình, checksum ảnh nguồn, seed, tập luật, mốc thời gian và kích thước ảnh. Dùng cùng bộ chia theo thời gian cho mọi phương án. | Có đầu ra tham chiếu lặp lại được. Không dùng ảnh tương lai để sinh luật cho dự báo đánh giá. |
| 1 · Hình học | Cố định luật, chưa học. Kiểm tra lõi, sườn, cạnh, góc, sát hai phía của viền, ngoài một trục và ngoài hai trục. Thử cả tam giác, hình thang, singleton và cạnh đứng trên hai kênh. | Mỗi cặp có đúng một nhãn vị trí. Các phần tử của $q$ hữu hạn trong $[0,1]$, tổng bằng 1 trong sai số đã công bố. Không dịch điểm trước khi phân loại. |
| 2 · Nội suy | Kiểm tra một luật rồi hai luật ở mục 4, β bằng nhau, hoán đổi luật, tổng hệ số bằng 0 và pixel ngoài mọi luật. | Kết quả khớp tính tay. Hoán vị đồng thời luật và tham số không đổi ảnh. Chia khối cho cùng kết quả như chạy nguyên ảnh. |
| 3 · Học đầu ra | Giữ mốc cố định. Huấn luyện $B,h,h'$ bằng Adam trên RMSE ảnh cuối. So sánh với thử nghiệm chỉ đổi $h,h'$ chung trên V9. | Đạo hàm tại điểm trơn khớp sai phân hữu hạn. Kiểm tra hệ số dùng chung nhận gradient từ mọi luật. Lưu và nạp lại cho cùng dự báo. |
| 4 · Học hình học | Mở $\rho_j,\kappa_j$, kiểm tra $\rho_j\in[0,1]$, $\kappa_j>0$. Tính lại mốc, vị trí, bộ bốn và DEF mỗi khi mốc thay đổi. | Xác minh đủ dữ liệu nguồn từng luật, thứ tự mốc, đuôi không rỗng, chuyển hình và gradient trên từng đoạn. Ghi riêng bước nhảy tại ngưỡng. Nếu chưa có quy tắc cho ngưỡng, dừng phần học mốc và báo là cố định. |
| 5 · Đánh giá | So V9, V9 chỉ chia sẻ $h,h'$, A và B với mốc cố định, rồi A và B khi học mốc. Thử riêng ảnh hưởng của việc học $\alpha$. | Báo cáo RMSE cùng thang ảnh, tỷ lệ ngoài mọi luật, sai số từng nhóm vị trí, phân bố $W$, thời gian và bộ nhớ. Tách dự báo có ảnh thật cập nhật và dự báo đệ quy theo từng chân trời. |

**Mục tiêu thử ở mốc 3.** Với $n$ pixel đánh giá có nhãn thật, dùng $\sqrt{\sum_i(\widehat X_i-X_i^{(t+1)})^2/n}$. Cần ghi rõ nếu học trên mẫu pixel. Không loại các điểm khó khỏi chỉ số đánh giá cuối. Dùng validation theo thời gian để chọn tham số, giữ test độc lập. So sánh với V9 trên cùng tập ảnh, không diễn giải khác biệt do thay nhiều thành phần cùng lúc là tác dụng riêng của mờ bức tranh.

## 8. Danh sách cần thống nhất trong buổi tiếp theo

| Nội dung còn mở | Đề nghị cho bản thử đầu tiên |
|---|---|
| Phần âm hay phần từ chối tăng khi ra xa? | Giữ đúng bảng và vẽ đóng góp theo khoảng cách. Nếu đổi chiều, gắn nhãn thử nghiệm riêng. |
| Đo đến cạnh, góc hay tổng hợp bốn khoảng cách? | Dùng điểm gần nhất trên đáy cho A và B, đối chiếu bốn đỉnh riêng. |
| Tỷ lệ chia phần dư của buổi 1 có học không? | Cố định giá trị minh họa 0,5 và ghi tách khỏi β buổi 2. |
| Tổng β và số hạng chệch? | A dùng mẫu chung như đoạn 17:00, không chệch. B là đối chứng theo luật. |
| β có gắn cố định với tọa độ không? | Kiểm tra bản đủ ba chỉ số trước. Ghi rõ nếu chuyển sang chia sẻ giữa các pixel. |
| Học hệ số phối hợp và hai bộ mốc ra sao? | So A và B trên cùng $\alpha$ trước. Thử $\rho_j,\kappa_j$ chung cho hai kênh của một luật, sau đó mới tách nếu có lý do. |

Đọc kèm [sổ các điểm chưa xác định](../ambiguity_register.md) và [hướng dẫn dựng miền luật](ve_mien_luat_3d_tung_buoc.md). Đề xuất này không thay đổi các lựa chọn của bản tái hiện có kiểm toán và không xác nhận tương đương Adaptive Spatial CFIS++ hay FWADAM+.

