# Adaptive Spatial CFIS — mã tái hiện có kiểm toán

Mặc định hiện tại (28/10/2026): `run_upgraded_model.py` chọn **hai bộ bốn biên ABCD**, preset `user_abcd_fwadam_v4`, vẫn dùng FWADAM+ explicit_policy_v1. Chỉnh `rho`, `k` tại `configs/four_point.yaml`; xem [công thức, hình học và lệnh chạy](docs/four_point_variant.md). `rho=0` tạo tam giác; `rho>0` cho phép hình thang. Chạy bản sáu biên V3 bằng `--mode fwadam`. Các mô tả/kết quả V2/V3 bên dưới là lịch sử, không phải kết quả V4.

Hướng dẫn thao tác từng bước với bản nâng cấp hiện tại: [HƯỚNG DẪN CHẠY MÔ HÌNH](HUONG_DAN_CHAY_MO_HINH.md) — chuẩn bị ảnh, lệnh PowerShell, tìm kết quả, đọc ảnh so sánh và xử lý lỗi.

Có hai chế độ: **`documented_variant` đã có pipeline huấn luyện, lưu/nạp model, dự báo và đánh giá từ đầu đến cuối**; **`audited` là bộ thành phần đối chiếu nguồn, vẫn chặn các đặc tả khoa học chưa giải quyết**. Bản thực nghiệm được triển khai theo yêu cầu người dùng ngày 06/10/2026; mọi quy ước nằm trong `configs/variant.yaml`, `docs/variant_spec.md` và output mỗi run. Không gọi bản thực nghiệm là tái hiện đúng toàn bộ thuật toán hoặc kết quả bài báo.

## Nâng cấp theo bài báo và luận án

Mặc định các script nay chọn `audited`. Chạy kiểm tra các thành phần đã nối theo nguồn:

```powershell
.\.venv\Scripts\python.exe run_paper.py
```

Mười hai nhóm kiểm tra thành phần/chẩn đoán tạo báo cáo riêng trong `outputs/paper_reproduction`; exit code2 báo còn đặc tả chưa giải quyết. **Chưa có mô hình gốc hoàn chỉnh khớp 100%.** Đã thêm bộ tham số α/β/h/h′/γ, FCM khởi tạo với đầu vào tường minh, suy diễn hình học [27], bảo toàn tọa độ block/tái tạo ảnh, policy chia điểm ngoài miền từ luận án, kiểm soát sai số voxel, trung bình mốc luật và các bước số FWADAM+ với P/oracle được cung cấp. Đợt đối chiếu bản luận án đầy đủ ngày 08/10/2026 còn sửa FCM, bổ sung kế thừa tham số từng mẫu, chia mẫu đúng ví dụ, ước lượng Gaussian và xử lý hai vùng ngoài miền. Một kiểm tra xác nhận phản ví dụ của thủ tục tìm hệ số, không phải xác nhận dự báo thành công. Chi tiết: [đối chiếu bản đầy đủ](docs/full_thesis_review.md), [nâng cấp](docs/paper_upgrade.md).

## Chạy bản tích hợp nâng cấp luận án trên picture

```powershell
.\.venv\Scripts\python.exe run_upgraded_model.py
```

Preset `thesis_integrated_v2` gọi các kernel FCM/Gaussian/ngũ giác/ngoài miền đã sửa trong cả huấn luyện và dự báo, dùng thời gian/cadence đã cấu hình cho picture. Có `integration_coverage.json` để kiểm tra các lời gọi thực tế và phần còn assumed/chưa tích hợp. Đây vẫn là bản thực nghiệm; chi tiết và giới hạn tại [hướng dẫn bản tích hợp](docs/thesis_integrated_run.md).

## Chạy bộ báo cáo thực nghiệm để đối chiếu bài báo

```powershell
.\.venv\Scripts\python.exe run_experiments.py --mode documented_variant
```

Cấu hình tại `configs/experiments.yaml`: mặc định quét toàn bộ `data/picture`, mốc đầu/cadence đã xác nhận cho chuỗi hiện tại. Nếu thay chuỗi ảnh, sửa thời gian; nếu thêm dataset độc lập, thêm mục cấu hình. Xuất RMSE/R² theo ảnh và horizon, persistence, timing, số luật, bảng số bài báo riêng và ANOVA/Bonferroni khi đủ dữ liệu. Xem [hướng dẫn đầy đủ](docs/experiment_reporting.md). Mỗi run nằm trong `outputs/experiments`; `latest_experiment.txt` ghi đường dẫn mới nhất. Các baseline tác giả chưa có triển khai được kiểm chứng được ghi rõ là thiếu.

## Cách chạy đơn giản nhất

Mở PowerShell và chạy tại project:

```powershell
cd F:\NghienCuuAnhHoang\code
.\.venv\Scripts\python.exe run_model.py --demo
```

Đây là demo synthetic có nhãn rõ để thử cách chạy, chưa cần dataset. Khi có dataset thật:

```powershell
.\.venv\Scripts\python.exe run_model.py --mode documented_variant
```

Trong mode `documented_variant`, file mặc định đọc `F:\NghienCuuAnhHoang\code\data\picture`, không hỏi đường dẫn. Nếu đủ ảnh, nhập thời gian chụp ảnh đầu có múi giờ và khoảng cách giữa hai ảnh tính bằng phút. Không tự suy đoán timestamp hoặc múi giờ từ tên file. Sau đó tự tạo manifest, train/test 70/30, huấn luyện, đánh giá và dự báo thêm 5 ảnh sau ảnh cuối dataset. Cuối lệnh sẽ in đường dẫn model, metrics, ảnh PNG và báo cáo. Không ghi lại ảnh gốc.

Đổi thư mục bằng `--dataset "DUONG_DAN_THU_MUC_HOAC_MANIFEST"`. Kiểm tra nhanh bằng `.\.venv\Scripts\python.exe run_model.py --check-data`. Có thể truyền `--start-time "TIMESTAMP_CO_MUI_GIO" --interval-minutes SO_PHUT` để không cần nhập tương tác. Ảnh cùng khu vực, cùng kích thước, RGB hoặc xám 8-bit; ít nhất 5 ảnh. Tên file phải theo thứ tự thời gian, ví dụ 0001.png,0002.png. Nếu ảnh không chụp cách đều hoặc có timestamp riêng, dùng manifest từ metadata thật. Script không tự suy đoán thời gian chụp.

## Chạy mô hình với dataset của bạn

Dùng Python của `.venv`; không cần dependency mới. Đặt ảnh gốc vào `data/raw/my_region/`. Mỗi manifest chỉ chứa một khu vực; ảnh RGB hoặc grayscale 8-bit, cùng kích thước và thứ tự thời gian. Với tỷ lệ 70/30 cần ít nhất 5 ảnh; thực tế nên có nhiều ảnh hơn để đánh giá.

**Nếu chưa có manifest:** tên file phải sắp xếp từ cũ đến mới, ví dụ `000001.png`, `000002.png`. Lệnh dưới gán thời gian từ timestamp đầu và interval do bạn chỉ định; không đọc timestamp vệ tinh tự động. Thay ngày giờ/khu vực/interval bằng dữ liệu thật. Nếu có metadata chụp thật, tạo manifest trực tiếp từ metadata theo `data/manifests/README.md`.

```powershell
.\.venv\Scripts\python.exe -m adaptive_spatial_cfis.cli prepare-data --images data/raw/my_region --start-time "2023-01-01T00:00:00+07:00" --interval-seconds 1800 --region my_region --output data/manifests/my_region.csv
```

**Chạy tất cả: huấn luyện + checkpoint + đánh giá online và recursive:**

```powershell
.\.venv\Scripts\python.exe -m adaptive_spatial_cfis.cli run --config configs/variant.yaml --manifest data/manifests/my_region.csv
```

Hoặc chạy script PowerShell: `.\scripts\run_dataset.ps1 -Manifest data/manifests/my_region.csv`.

Lệnh in đường dẫn thư mục run riêng trong `outputs/`. Kết quả gồm `model.npz`, `effective_config.yaml`, `assumptions.json`, `split.json`, `training_history.csv`, `rulebase.json`, biểu đồ train/test, `pipeline_report.md`; hai thư mục `online/`, `recursive/` có ảnh `.npy`, PNG preview, `predictions.csv`, `metrics.csv`, `summary.json` và hình so sánh ảnh đích cuối. `online_final_model.npz` chứa trạng thái sau khi đã quan sát test; không dùng nó để dự báo ngược về thời điểm train.

**Dự báo 5 ảnh tiếp theo từ checkpoint:** thay `TEN_RUN` bằng thư mục lệnh trước in ra. Không cần có ảnh tương lai.

```powershell
.\.venv\Scripts\python.exe -m adaptive_spatial_cfis.cli forecast --config outputs/TEN_RUN/effective_config.yaml --checkpoint outputs/TEN_RUN/model.npz --horizon 5
```

Output `.npy` là ảnh xám float64 scale 1, không clip. PNG chỉ dùng để xem và có clip 0..1. Cùng config checkpoint là bắt buộc. Khi đưa thêm ảnh đã quan sát: thêm `--manifest ... --cutoff "TIMESTAMP_CO_MUI_GIO"`; chỉ ảnh tới cutoff được đọc, cutoff phải khớp một ảnh và không trước trạng thái checkpoint.

Để chỉ train: đổi `run` thành `train`. Có thể dùng `--training-cutoff "TIMESTAMP_CO_MUI_GIO"` để chốt tập train hoặc `--train-ratio 0.7`. Để đánh giá riêng: `backtest --config ... --checkpoint ... --manifest ...`. Multi-step `online_observed` phải predict rồi observe tuần tự; lệnh `run/backtest` thực hiện điều đó. Multi-step `forecast` mặc định dùng `recursive_predicted`.

Điều chỉnh epochs, bins, max rules, sigma floor, voxel theta, số pixel học/cặp trong `configs/variant.yaml` **trước khi train**. Không giảm theta vô hạn; có voxel budget và lỗi rõ. Mô hình học hệ số beta/h/hprime/gamma; antecedent được sinh/adapt từ histogram. Oracle/penalty tối ưu và miền chóp là quy ước thực nghiệm, không phải FWADAM+ đã xác minh. Xem `docs/variant_spec.md`.

## Kiểm thử và đối chiếu nguồn

PowerShell, tại `F:\NghienCuuAnhHoang\code`:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m adaptive_spatial_cfis.cli audit --config configs/paper_example.yaml
.\.venv\Scripts\python.exe -m adaptive_spatial_cfis.cli reproduce-example --config configs/paper_example.yaml
```

Kiểm thử mặc định tạo thư mục tạm riêng cho mỗi lần chạy tại `tmp/pytest/run-*` trong project. Cách này tránh dùng chung thư mục `%TEMP%/pytest-of-wind` giữa tài khoản sandbox và PowerShell, vốn có thể gây lỗi quyền truy cập ở fixture `tmp_path`. Không cần chạy PowerShell bằng Administrator hoặc sửa quyền thư mục hệ thống. Có thể chỉ định thư mục tạm bằng `--basetemp`; pytest sẽ xóa nội dung thư mục được chỉ định trước khi dùng. Các thư mục mặc định trong `tmp/pytest` được giữ để xem lại khi kiểm thử lỗi và không đưa vào Git.

Mỗi lệnh audit/example tạo thư mục riêng dưới `outputs/`. Example xuất:
- `example_audit.json`: Tables1–8, sai khác từng ô, dung sai làm tròn, tỷ lệ overlap và suy diễn ví dụ [27].
- `computed_from_inputs.json`: số tính lại, tách số được in trong PDF.
- `geometry_sensitivity.csv`, `geometry_sensitivity.png`, `stage_timings.csv`: đo thực trên hình học kiểm chứng.
- `effective_config.yaml`, `environment.json`, `source_manifest.json`, `availability.json`, `decision_table.json`.
- `reproduction_report.md`: báo cáo đọc được; không có benchmark/dự báo giả.

```powershell
# Chỉ rõ thư mục run đã tạo ở lệnh trước:
.\.venv\Scripts\python.exe -m adaptive_spatial_cfis.cli report --run outputs/TEN_THU_MUC_RUN
# Đánh giá hai mảng .npy thật do người dùng cung cấp; scale bắt buộc:
.\.venv\Scripts\python.exe -m adaptive_spatial_cfis.cli evaluate --target target.npy --prediction prediction.npy --scale 255 --output outputs/metrics.csv
```

`train --config configs/data1.yaml` và `forecast --config configs/data1.yaml` trong mode **audited** vẫn **trả exit code2 với danh sách blocker**, không sinh checkpoint/dự báo. Config `*_example` không được sử dụng âm thầm làm cấu hình benchmark.

## Cài đặt lại

Đã chạy với Python3.12.14 trên Windows. `requirements.lock` là lockfile thật có phiên bản và SHA256, được giải quyết cho Python3.12. Python3.11+ là khai báo package; để tái tạo đúng môi trường đã kiểm tra hãy dùng3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pytest
```

Trong máy hiện tại, môi trường `.venv` đã sẵn sàng; Python hệ thống3.10 và launcher2.7 không phải môi trường dùng cho dự án. Không cần cài PyTorch/JAX.

## Mã đã có

- `preprocessing.py`, `membership.py`: RGB float64, signed/absolute HoD có tên riêng,Gaussian2 kênh.
- `rule_generation.py`, `histogram_regions.py`: ternary lookup,weighted subset means,alpha scaling từ[27],giữ tọa độ nhóm pixel.
- `geometry/`: Omega riêng,convex polyhedron có mặt/đỉnh rõ,miền ví dụ[27],offset d,shared voxel grid,ô biên,scalar/vector parity,tích phân3 lớp.
- `inference/`: FCM update kernels cho nền,nội suy có bias R+1,giải mờ,hệ số phụ thuộc,hình học firing bên trong miền,neighborhood formulas. Các giá trị ngoài miền cần policy nguồn.
- `optimization/fwadam_plus.py`: cosine,moments,step12,Eq22 và contraction surrogate với P cung cấp tường minh. **Không phải toàn bộ FWADAM+ trainer**.
- `data.py`, `serialization.py`, `rulebase.py`: đọc manifest theo cutoff,hash,checkpoint trạng thái thành phần,lineage và vô hiệu cache.
- `evaluation/`: RMSE/R2 chuẩn với scale/pooling rõ,loss literal[27],ANOVA không lặp,timing/memory tracing.

Notebook `notebooks/inspect_rule_domains.ipynb` đã chạy các cell Python tuần tự; hiển thị miền[27] và sai số voxel. Không cần notebook để chạy package/CLI. Nếu mở tương tác, chọn kernel của môi trường đã cài package; Jupyter không phải dependency runtime bắt buộc.

## Kết quả và giới hạn

Bộ kiểm thử hiện có **106 tests**, gồm kiểm tra thành phần theo luận án và hồi quy pipeline thực nghiệm. Kết quả kiểm chứng nâng cấp tại `outputs/paper_reproduction/20261007T160745Z_paper_components_48451997/validation_tests.xml`. Các file `outputs/variant_validation_tests.xml` và `outputs/validation_tests.xml` là kết quả lịch sử của các giai đoạn trước. Chạy pytest thành công không tự xác nhận parity tác giả.
Suy diễn[27] từ firing được in sẵn khớp sai số làm tròn (max sai khác kết quả phối hợp khoảng9.18e-5). Đó là kiểm chứng phép tính, không phải parity firing/optimizer từ code tác giả.
Trên chóp vuông synthetic,theta=.01 cho thể tích.3334 so với1/3,sai số.02%. Notebook miền[27] còn cho thấy sai số có thể tăng khi giảm theta một bước.

Hai PDF chính đã lưu trong `paper/` cùng SHA256. Hai URL repo được in trong nguồn có bản ghi API HTTP404 lịch sử; đây không phải xác minh lại tình trạng Internet hôm nay. Chưa có commit/mã tác giả để đối chiếu. Nguồn luận án bổ sung có manifest riêng. Đã bổ sung nhiều công thức nhờ toàn văn[27], nhưng vẫn còn: histogram/key/U; ký hiệu b/bprime; miền Adaptive; dịch điểm ngoài miền; merge/drop/schedule; tập ràng buộc và penalty/selection FWADAM+; temporal alignment; dữ liệu gốc và baseline.

Đọc `docs/final_audit.md`, `docs/reproduction_status.md`, `docs/ambiguity_register.md`, `docs/paper_spec.md`, `docs/equation_map.csv`, `docs/experiment_protocol.md` để xem ranh giới đã/chưa triển khai. Bản gốc playbook được giữ nguyên; các đính chính được ghi trong docs. Không gọi số trong bài là số đo thực tế.

Bản thực nghiệm đã được đo trên chuỗi 60 ảnh tại `outputs/experiments/20261007T151518Z_experiment_suite_9759ecd9`; đó vẫn là kết quả biến thể, không phải xác nhận kết quả mô hình gốc. Nâng cấp thành phần hiện tại chưa tạo benchmark vệ tinh mới.

Manifest ảnh: xem `data/manifests/README.md`. Không sửa ảnh gốc; không tải dữ liệu NOAA mới rồi gọi là bộ dữ liệu gốc. Thêm nguồn tác giả/errata phải đi qua cập nhật kiểm toán trước khi mở các bước full model.
