# Từ một độ thuộc đến bốn giá trị suy diễn

**Ghi chú hai buổi họp · ABCD Spatial CFIS · 13/12/2026**  
[Đọc tiếp bản thiết kế và ví dụ tính tay](de_xuat_nang_cap_pfs.md)

Hai buổi giải quyết hai câu hỏi nối tiếp nhau. **Buổi 1** tìm cách mô tả một pixel đối với một luật bằng bốn giá trị. **Buổi 2** bàn cách dùng bốn giá trị ấy để dự báo một pixel. Nhóm đề nghị thử nghiệm trước khi kết luận về chất lượng.

Ghi chú tóm lược theo chủ đề, dựa trên nhận dạng lời nói tiếng Việt cục bộ, nghe lại các đoạn quan trọng và xem khung hình bảng viết tay. Mốc phút giây tính từ đầu từng video, có thể xê dịch vài giây. Ký hiệu được chuẩn hóa bên dưới vì trong lúc họp có đổi tên và dùng trùng chữ. Các công thức viết đủ dấu tổng là diễn giải từ lời nói và bảng.

## 1. Buổi 1 · Phân biệt vị trí và thái độ của luật

[Mở video buổi 1](Hop_buoi_1.mp4) · 27 phút 11 giây

| Mốc | Nội dung và ý nghĩa |
|---|---|
| 00:00–03:12 | Có **ba vị trí** so với một luật, gồm trong, viền, ngoài. Mờ bức tranh có **bốn thành phần**. Ví dụ bỏ phiếu phân biệt phản đối với từ chối tham gia. Một vị trí có thể cho nhiều thành phần khác 0. |
| 03:13–05:18 | Thành phần từ chối bằng 1 trừ tổng ba thành phần còn lại. Với điểm trong, nhóm đặt từ chối bằng 0 vì xác định được độ thuộc. |
| 05:19–07:20 | Giữ độ cao thẳng đứng của khối làm phần dương. Chia phần dư thành trung tính và âm bằng một tỷ lệ. Ý tưởng là sử dụng cả bộ bốn giá trị khi nội suy. |
| 07:21–08:22 | Trên mép đáy thông thường, độ cao bằng 0. Vẫn xác định được điểm nên phần từ chối bằng 0. |
| 09:08–11:55 | Ngoài miền, nhóm đề xuất dương và trung tính cùng bằng 0. Cần một đại lượng khác để phân chia âm và từ chối vì đường thẳng đứng không cắt khối. |
| 12:00–15:09 | Tìm lại hình 3D để minh họa phép chiếu. |
| 15:10–17:34 | Nhìn từ trên xuống, xét điểm ngoài và các đường đến biên. Phương án lấy luôn bộ giá trị của điểm trên viền được nêu rồi xem xét lại. |
| 17:35–19:35 | Đề xuất dùng khoảng cách và hàm mũ. Hình vẽ nối đến bốn góc. Người trình bày cũng nêu bài toán dùng cả bốn kết quả thay vì một khoảng cách. Chưa có công thức gộp bốn khoảng cách. |
| 19:36–22:38 | Tổng kết ba trường hợp. Còn phải xây dựng cách tổng hợp bốn thành phần vào đầu ra. Đây là nội dung chuyển sang buổi 2. |
| 22:39–25:57 | Giải thích vì sao chọn hàm mũ âm. Mong muốn điểm càng xa càng ít liên quan. Cần đối chiếu mong muốn này với thứ tự hai thành phần ở công thức ngoài miền. |
| 25:58–27:11 | Phân biệt việc chứng minh tính chất toán học với việc chứng minh kết quả dự báo tốt hơn. Chưa có kết quả thực nghiệm cho phương án mới. |

### Cách đọc bảng

Gọi $i$ là pixel, $j$ là luật. Dùng thứ tự cố định $q_{ij}=(\mu,\eta,\nu,\xi)$ tương ứng **dương, trung tính, âm, từ chối**. Ở đây $\nu$ là ký hiệu thay cho chữ đọc là “sigma” trong video. Đổi $\beta$ của buổi 1 thành $\lambda\in[0,1]$ để phân biệt với bộ trọng số của buổi 2.

| Vị trí | Dương $\mu$ | Trung tính $\eta$ | Âm $\nu$ | Từ chối $\xi$ |
|---|---:|---:|---:|---:|
| Trong | $z$ | $\lambda(1-z)$ | $(1-\lambda)(1-z)$ | $0$ |
| Trên viền | $0$ | $\lambda$ | $1-\lambda$ | $0$ |
| Ngoài | $0$ | $0$ | $1-e^{-r}$ | $e^{-r}$ |

Trong bảng viết tay, $HH'$ có hai nghĩa. Ở trong, $z$ là **độ cao** của khối. Ở ngoài, $r$ là **khoảng cách** từ điểm đến vị trí tham chiếu ở đáy. Không lấy độ cao sau khi dịch điểm làm $r$. Cả ba dòng đều cho tổng 1. Giá trị cụ thể và phạm vi chia sẻ của $\lambda$ chưa được xác định.

![Ba trường hợp trên bảng ở buổi 1, phút 23 giây 38](minh_hoa_hop_pfs/buoi1_23m38.jpg)

*Buổi 1 · 23:38. Dòng cuối ghi rõ phần âm bằng $1-\exp(-r)$ và phần từ chối bằng $\exp(-r)$.*

![Hình chiếu và bốn đoạn nối ở buổi 1, phút 19 giây 38](minh_hoa_hop_pfs/buoi1_19m38.jpg)

*Buổi 1 · 19:38. Hai dải của hai lăng trụ giao nhau tại hình chữ nhật trung tâm. Với cấu trúc V9, phần giao đó là đáy luật. Điểm minh họa nằm chéo phía ngoài nên góc gần nhất cũng là điểm gần nhất trên đáy. Trường hợp nằm ngang một cạnh sẽ khác.*

**Điểm cần làm rõ.** Khi $r$ tăng, bảng cho $\nu$ tăng và $\xi$ giảm. Nếu “loại bỏ” ở phút 24:33 có nghĩa là tăng mức âm thì chiều này phù hợp. Nếu nghĩa là tăng mức từ chối thì chiều đang ngược. Ngoài ra, vừa bước qua viền, bộ giá trị chuyển từ $(0,\lambda,1-\lambda,0)$ sang gần $(0,0,0,1)$. Việc tổng bằng 1 chưa đảm bảo tính liên tục hay mức ảnh hưởng giảm theo khoảng cách.

## 2. Buổi 2 · Từ bốn thành phần đến dự báo

[Mở video buổi 2](Hop_buoi_2.mp4) · 23 phút 57 giây

| Mốc | Nội dung và ý nghĩa |
|---|---|
| 00:00–04:42 | Tiếp tục từ bộ bốn của buổi 1. Tìm lại công thức trong bài Co-Spatial CFIS+ và phân biệt giá trị suy diễn theo luật với kết quả tổng hợp theo pixel. |
| 04:43–06:06 | Đề xuất thay một giá trị của mỗi luật bằng bốn thành phần. Tạm gắn một hệ số cho mỗi thành phần và chia cho tổng hệ số. |
| 06:07–08:01 | Mở rộng DEF ba mốc trong bài báo thành bốn mốc trên từng kênh. Các giá trị chọn lúc đầu chỉ là khởi tạo, sau đó phải học. V9 đã có DEF bốn mốc. |
| 08:02–10:25 | Giữ cách tính nhánh thực, nhánh pha và ảnh cuối theo bài đang chiếu. Duyệt đủ $R$ luật, mỗi luật có bốn giá trị của pixel đang xét. |
| 10:26–12:53 | Chuyển sang bảng viết tay để minh họa. |
| 12:54–15:38 | $w_{ij}$ cũ thuộc một cặp pixel–luật. $W_i$ là kết quả tổng hợp của pixel có cả biên độ và HoD. Mỗi nhóm $w_{ij}$ được thay bởi bốn tích thành phần với bốn hệ số. |
| 16:20–17:14 | Viết hai tích đầu và nói rõ mẫu số tạm thời là **tổng tất cả các β**. |
| 17:15–18:39 | Nhóm băn khoăn phép cộng chưa thể hiện đúng vai trò từng thành phần và quan hệ giữa các luật. Tạm dùng bản đơn giản để thử nghiệm. |
| 18:40–20:07 | Giải thích ba chỉ số của β, lần lượt là pixel, luật và thành phần từ 1 đến 4. |
| 20:08–21:26 | Bàn ý nghĩa của β và việc cập nhật bằng Adam. Không đưa ra công thức độ tin cậy riêng hay cập nhật chi tiết cho từng nhóm. |
| 21:27–21:53 | Đề xuất học $\rho,\kappa$ vì các luật có thể cần giá trị khác nhau. Hiện hai giá trị cùng là 0,5. |
| 21:54–22:20 | Chốt lại bằng lời rằng hai bộ $h_1,\ldots,h_4$ và $h'_1,\ldots,h'_4$ **dùng chung cho tất cả luật**. Mỗi luật vẫn có mốc riêng. |
| 22:21–22:42 | Nhắc ba nhóm cần huấn luyện và RMSE. Chưa xác định lịch học hệ số phối hợp hai kênh. |
| 22:43–23:57 | Đề nghị thử nghiệm vì phép tính $W$ có thể quá đơn giản. Xác nhận tiếp tục dùng công thức đầu ra vừa xem. Đọc lại, thống nhất cách hiểu trước khi lập trình. |

![Chỉ số pixel, luật và thành phần ở buổi 2, phút 20 giây 08](minh_hoa_hop_pfs/buoi2_20m08.jpg)

*Buổi 2 · 20:08. Trên bảng, một nhóm ở tử số cũ được mở ra thành các tích với ba chỉ số.*

### Công thức tạm để chạy thử

Viết đầy đủ theo đoạn 16:20–18:39, với $B_{ijc}$ là β của buổi 2, $c=1,2,3,4$ theo đúng thứ tự của $q$.

$$
S_{ij}=\sum_{c=1}^{4}B_{ijc}q_{ijc},\qquad
W_i=\frac{\sum_{j=1}^{R}S_{ij}}{\sum_{j=1}^{R}\sum_{c=1}^{4}B_{ijc}}.
$$

Đây là cách hiểu **một lần chia cho tổng chung**, chưa thêm hệ số chệch. Khi chỉ có một luật, mẫu số đúng bằng tổng bốn β như lời giải thích ở 05:50. Mẫu số phải dương. Việc buộc $B$ không âm là đề xuất để giữ $W_i$ trong $[0,1]$. Không có bằng chứng trong cuộc họp rằng $B$ là xác suất đã hiệu chuẩn.

### Bài đang chiếu và phần nhóm thay đổi

Đối chiếu [bản PDF tại dự án](../../A-new-co-learning-method-in-spatial-complex-fuzzy-inference-systems-for-change-detection.pdf), trang in 4530 và 4545, tương ứng trang PDF 12 và 27.

- **(12)** có thêm hệ số chệch $\beta_{i,R+1}$. Mẫu in rút gọn hoặc thiếu hạng khi $R>2$. Ví dụ hai luật ở trang 4545 có cộng hệ số thứ ba vào cả tử và mẫu. Bảng buổi 2 không ghi rõ cách mang số hạng này sang bộ bốn. Cần ghi rõ có dùng hay không khi chạy thử.
- **(13)–(14)** dùng ba mốc và hệ số có chỉ số luật. Nhóm muốn bốn mốc và hai bộ hệ số chung. Chỉ chia sẻ hệ số, không chia sẻ kết quả DEF giữa các luật.
- **(15)–(18)** dùng cùng $W_i$ trong tổng theo luật rồi chia cho $R$. Ví dụ Step 4.4, trang 4545, lặp lại cùng $W_1$ cho cả hai DEF. V9 hiện dùng trọng số riêng từng luật. Câu “giữ nguyên đầu ra” cần ghi rõ đang theo nguồn nào.

## 3. Những gì có thể mang vào thiết kế

| Trạng thái | Nội dung |
|---|---|
| Đã xác định từ video | Ba vị trí, bốn thành phần, thứ tự chỉ số $i,j,c$, DEF bốn mốc, hai bộ $h,h'$ dùng chung, hướng học $\rho,\kappa$, β và hệ số giải mờ. |
| Đề xuất tạm trong video | Khoảng cách ngoài miền kèm hàm mũ, tổng có trọng số chia tổng β, Adam và RMSE để thử nghiệm. |
| Còn mở | Khoảng cách đến cạnh hay góc, cách dùng bốn khoảng cách, nghĩa của “loại bỏ”, giá trị $\lambda$, số hạng chệch, hệ số phối hợp hai kênh và lịch học. |
| Đề xuất riêng trong bản thiết kế | Tách hai cách tổng hợp, xử lý luật suy biến, kiểm tra gradient và thí nghiệm tách từng thay đổi. |

**Thông tin đối chiếu nguồn** · SHA-256 của các video tại thời điểm đọc

- Buổi 1 · A49BFC39A17D74D9E5040826F5D73B20F713BE64F5527158CADD4AD145E1BB34
- Buổi 2 · 46EA9E9CD8721E7A5B89CF62B29BA545503AF32574F063F553B0DAB485C9E9DC
