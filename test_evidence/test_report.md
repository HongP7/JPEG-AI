# Báo cáo kiểm thử dự án LIC Autoencoder–Hyperprior

## 1. Kết luận

Hai kế hoạch kiểm thử đã hoàn tất. Bộ kiểm thử code đạt; luồng huấn luyện thử nghiệm, resume checkpoint, đánh giá trên Kodak, mã hóa bitstream thử nghiệm, phân tích artifact và tổng hợp báo cáo đều chạy được.

Kết quả huấn luyện trong báo cáo này chỉ là **pilot/smoke test**, không phải kết quả nghiên cứu cuối: mỗi mô hình chỉ huấn luyện 1 epoch trên 8 ảnh, patch 192×192, kích thước kênh 8/8/4. Chất lượng tái tạo còn thấp và không đủ cơ sở để kết luận mô hình cạnh tranh với JPEG.

Dự án là nguyên mẫu LIC phục vụ học tập. Bitstream range-coded là định dạng riêng của dự án, không tương thích và không tuyên bố tuân thủ chuẩn JPEG AI.

## 2. Môi trường và dữ liệu

- Python 3.11.18; PyTorch 2.6.0+cu124; CUDA 12.4.
- GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU.
- constriction 0.5.0.
- 150 ảnh trong `data/train`; 24 ảnh Kodak trong `data/kodak`.
- Kodak chỉ được dùng làm tập test; split pilot lấy từ `data/train` (8 train, 2 validation).
- Cấu hình pilot, giao thức và manifest/hash đầu vào được lưu trong [`inputs/`](./inputs/), [`plan2_project/01_protocol/`](./plan2_project/01_protocol/) và [`logs/environment.json`](./logs/environment.json).

## 3. Kế hoạch 1 - Kiểm thử code

| Hạng mục | Kết quả |
| --- | --- |
| Unit tests: dataset, padding, quantization, likelihood, loss, model/checkpoint, codec, evaluation, artifacts/report | 38 đạt; 0 failure, 0 error, 0 skipped |
| Integration tests: train/resume, codec, evaluation | 12 đạt; 0 failure, 0 error |
| R-D learned pilots | 24/24 ảnh cho mỗi cấu hình và chế độ: MSE estimated, MS-SSIM estimated, MSE bitstream, MS-SSIM bitstream |
| JPEG baseline | 24 ảnh mỗi mức Q30/Q50/Q70/Q90; tổng 96 dòng |
| Tổng hợp | 192 dòng đầu vào, 8 nhóm cấu hình; CSV và Markdown được tạo |
| Artifact | 6 PNG đầu ra được Pillow mở/kiểm tra; có báo cáo phân tích |

Estimated bpp được ghi riêng với actual bpp. Các dòng bitstream có `actual_bpp` tính từ số byte stream; JPEG có `actual_bpp` tính từ kích thước JPEG. Không diễn giải các nguồn rate này như cùng một phép đo.

### Trung bình pilot và baseline

| Cấu hình / rate source | bpp chính | estimated bpp | actual bpp | PSNR (dB) | MS-SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| MSE - estimated entropy | 0.0561 | 0.0561 | - | 12.1421 | 0.4359 |
| MS-SSIM - estimated entropy | 0.0561 | 0.0561 | - | 12.1424 | 0.4360 |
| MSE - experimental bitstream | 0.1596 | 0.0561 | 0.1596 | 12.1421 | 0.4359 |
| MS-SSIM - experimental bitstream | 0.1596 | 0.0561 | 0.1596 | 12.1424 | 0.4360 |
| JPEG Q30 | 1.1060 | - | 1.1060 | 29.7480 | 0.8818 |
| JPEG Q50 | 1.3483 | - | 1.3483 | 31.8607 | 0.9156 |
| JPEG Q70 | 1.8647 | - | 1.8647 | 36.4717 | 0.9715 |
| JPEG Q90 | 2.6470 | - | 2.6470 | 46.2756 | 0.9963 |

Pilot LIC cho rate thấp nhưng chất lượng tái tạo thấp hơn JPEG rõ rệt trong lần chạy này. Đây là kết quả phù hợp với pilot 1 epoch và không được xem là kết luận về khả năng nén tổng quát. Chênh lệch estimated/actual bitstream cũng cho thấy overhead và hạn chế của coder thử nghiệm cần được nghiên cứu thêm.

## 4. Kế hoạch 2 - Kiểm chứng thực nghiệm dự án

1. **Protocol:** ghi rõ tập train/validation/test, seed, cấu hình, phương pháp tính rate và mức JPEG.
2. **Pilot:** huấn luyện một epoch cho loss MSE và MS-SSIM; mỗi run có config, split, environment, log và checkpoint.
3. **Đánh giá:** chạy cả 24 ảnh Kodak cho estimated entropy và bitstream; chạy JPEG ở 4 mức quality.
4. **Artifact/report:** tạo ảnh so sánh và patch lỗi cho 3 ảnh đầu, báo cáo heuristic, bảng tổng hợp CSV và Markdown.

Danh sách 24 ảnh Kodak cùng SHA-256 nằm trong [`inputs/kodak_test_manifest.json`](./inputs/kodak_test_manifest.json); ảnh đầu vào mẫu là [`inputs/kodim01t.jpg`](./inputs/kodim01t.jpg). Ảnh tái tạo/so sánh và patch đầu ra nằm trong [`outputs/rd_evaluation/artifacts_analysis/`](./outputs/rd_evaluation/artifacts_analysis/).

## 5. Vấn đề trong quá trình chạy và xử lý

- Một lần gọi integration test ban đầu dùng cách import module không phù hợp với thư mục `tests`; đây là lỗi invocation, không phải lỗi test. Chạy lại bằng unittest discovery hợp lệ và cả 12 integration tests đều đạt.
- Lần chạy CLI evaluator đầu tiên ghi đủ 24 dòng CSV nhưng báo lỗi khi in đường dẫn có dấu trong Windows console code page cp1252. Đã sửa output đường dẫn trong [`src/eval_rd.py`](../src/eval_rd.py) để escape ký tự không ASCII và thêm regression test; sau đó đánh giá đủ Kodak thành công với encoding mặc định, không cần override UTF-8.
- Log lần đầu và log chạy lại được giữ trong thư mục minh chứng để phân biệt lỗi invocation/môi trường với kết quả cuối.

## 6. Vị trí minh chứng chính

- Unit: [`plan1_code/01_unit/final_unittest.log`](./plan1_code/01_unit/final_unittest.log), [`plan1_code/01_unit/final_result.json`](./plan1_code/01_unit/final_result.json).
- Integration: [`plan1_code/02_integration/final_integration.log`](./plan1_code/02_integration/final_integration.log), [`plan1_code/02_integration/final_result.json`](./plan1_code/02_integration/final_result.json).
- R-D và baseline: [`outputs/rd_evaluation/`](./outputs/rd_evaluation/).
- Ảnh đầu ra và báo cáo artifact: [`outputs/rd_evaluation/artifacts_analysis/`](./outputs/rd_evaluation/artifacts_analysis/).
- Bảng tổng hợp cuối: [`outputs/rd_evaluation/final_report/`](./outputs/rd_evaluation/final_report/).
- Cấu hình, checkpoint, log train, split và environment pilot: [`outputs/runs/`](./outputs/runs/).

