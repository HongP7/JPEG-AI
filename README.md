# LIC Autoencoder–Hyperprior: khảo sát nguyên lý JPEG AI

Dự án là một nguyên mẫu học thuật về Learned Image Compression (LIC), dùng Autoencoder và Hyperprior để khảo sát tối ưu Rate–Distortion. Đây **không phải** bộ mã hóa tuân thủ chuẩn JPEG AI: chưa triển khai các tính năng chuẩn hóa như quality map/ROI, progressive decoding, truy cập tile hoặc bit-exact conformance.

Mô hình học likelihood của latent `y` và hyper-latent `z`. Khi đánh giá có hai chế độ rate:

- `estimated`: ước lượng bpp từ likelihood.
- `bitstream`: mã hóa `z` rồi `y` bằng range coder `constriction`; tính actual bpp từ kích thước bitstream, đồng thời báo cáo estimated bpp để đối chiếu.

Bitstream là định dạng thực nghiệm riêng, cần đúng checkpoint mô hình để giải mã; không tương thích với JPEG AI.

## Môi trường

Đã kiểm tra với Python 3.11 và PyTorch 2.6.0. Cài dependency trong môi trường Conda:

```powershell
conda activate jpeg-ai
python -m pip install -r requirements.txt
```

Chạy kiểm thử:

```powershell
python -m unittest discover -s tests -v
```

## Dữ liệu và cấu hình

- Ảnh huấn luyện: `data/train/`.
- Validation được chia xác định từ dữ liệu huấn luyện theo seed và `data.val_fraction` trong `configs/base.yaml`.
- Kodak (`data/kodak/`, 24 ảnh) chỉ dành cho đánh giá cuối; không được dùng chọn checkpoint.
- Mặc định dùng patch 256×256, micro-batch 1 và gradient accumulation 8. Có thể chỉnh các tham số trong `configs/base.yaml`.
- Mỗi run lưu cấu hình đã giải quyết, thông tin môi trường, danh sách train/validation, log và checkpoint trong `runs/<exp_name>/`.

## Huấn luyện

```powershell
python -m src.train --config configs/base.yaml
```

Có thể ghi đè một số trường qua CLI:

```powershell
python -m src.train --config configs/base.yaml --arch mean_scale_hyperprior --loss-type msssim --lmbda 0.08 --exp-name mean_scale_msssim
```

Tiếp tục từ checkpoint cuối:

```powershell
python -m src.train --config configs/base.yaml --resume last
```

Các kiến trúc: `scale_hyperprior`, `mean_scale_hyperprior`, `residual_hyperprior`. Biến thể residual/attention trong dự án là cấu hình tự xây dựng.

## Đánh giá trên Kodak

Đánh giá estimated bpp cho một checkpoint:

```powershell
python -m src.eval_rd --checkpoint runs/hyperprior_mse_0.01/checkpoints/best.pt --arch scale_hyperprior --codec-mode estimated
```

Đánh giá bằng bitstream thật của nguyên mẫu:

```powershell
python -m src.eval_rd --checkpoint runs/hyperprior_mse_0.01/checkpoints/best.pt --arch scale_hyperprior --codec-mode bitstream
```

Quét baseline JPEG ở nhiều mức quality:

```powershell
python -m src.eval_rd --qualities 30 45 60 75 90
```

Kết quả mặc định ghi vào `runs/summary_metrics_v2.csv`. Cột `rate_source` phân biệt rate ước lượng, actual bpp JPEG và actual bpp của bitstream LIC. CSV có schema cũ sẽ không bị ghi nối nhầm; hãy chọn file đầu ra mới nếu cần.

## Phân tích artifacts và tổng hợp

```powershell
python -m src.analyze_artifacts --mse-ckpt runs/mse/checkpoints/best.pt --msssim-ckpt runs/msssim/checkpoints/best.pt --out-dir runs/artifacts_analysis
python -m src.synthesize_report --summary-csv runs/summary_metrics_v2.csv --out-dir runs/final_v2
```

Phân loại artifact là heuristic hỗ trợ xem xét định tính. Top-k patch được chọn không chồng lấp; cần kiểm tra trực quan trước khi đưa ra kết luận.

## Cấu trúc mã nguồn

```text
configs/base.yaml
src/
  config.py             Chuẩn hóa, kiểm tra và lưu cấu hình/môi trường
  datasets.py           Dataset ảnh, chia train/validation, crop/padding
  models.py             Autoencoder, Hyperprior, các biến thể
  losses.py             Rate–Distortion loss (MSE/MS-SSIM)
  train.py              Huấn luyện, validation và checkpoint
  codec.py              Range-coded bitstream thử nghiệm
  eval_rd.py            Đánh giá LIC/JPEG, rate và chất lượng
  analyze_artifacts.py  Error map, top-k patch và ảnh so sánh
  synthesize_report.py  Tổng hợp CSV và báo cáo Markdown
tests/                  Kiểm thử đơn vị và smoke test
```
