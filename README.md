# LIC Autoencoder–Hyperprior: khảo sát nguyên lý JPEG AI

Dự án là một nguyên mẫu học thuật về Learned Image Compression (LIC), dùng Autoencoder và Hyperprior để khảo sát tối ưu Rate–Distortion. Đây **không phải** bộ mã hóa tuân thủ chuẩn JPEG AI: chưa triển khai các tính năng chuẩn hóa như quality map/ROI, progressive decoding, truy cập tile hoặc bit-exact conformance.

Mô hình học likelihood của latent `y` và hyper-latent `z`. Khi đánh giá có hai chế độ rate:

- `estimated`: ước lượng bpp từ likelihood.
- `bitstream`: mã hóa `z` rồi `y` bằng range coder `constriction`; tính actual bpp từ kích thước bitstream, đồng thời báo cáo estimated bpp để đối chiếu.

Bitstream là định dạng thực nghiệm riêng, cần đúng checkpoint mô hình để giải mã; không tương thích với JPEG AI.

## Tiến độ và tài liệu đồ án

Phần mã nguồn và thực nghiệm cốt lõi đã có: huấn luyện/đánh giá LIC, PCA/eigenface,
baseline JPEG/WebP/AVIF, đánh giá semantic, thống kê MACs và minh chứng test. Báo cáo
năm chương và nội dung thuyết trình:

- [Báo cáo đồ án (Chương 1–5)](BAO_CAO.md)
- [Dàn ý slide bảo vệ](SLIDES.md)
- [Báo cáo DOCX theo biểu mẫu](BAO_CAO_DO_AN.docx)
- [Slide bảo vệ PPTX](SLIDES_BAO_VE.pptx)

Tệp DOCX/PPTX được tạo lại từ Markdown bằng `tools/generate_deliverables.py`;
cài thêm các gói tùy chọn trong `requirements-docs.txt` và truyền biểu mẫu DOCX:

```powershell
python -m pip install -r requirements-docs.txt
python tools/generate_deliverables.py --template "C:\path\to\report format.docx"
```

Các thí nghiệm face dùng ORL tại `data/faces/`; kết quả tổng hợp ở
`runs/faces_bench/` và `runs/pca_face/final/`. `configs/base.yaml` cần bộ ảnh train
được cung cấp riêng trong `data/train/`, thư mục này không có trong checkout hiện tại.
Bitstream LIC là định dạng nghiên cứu riêng, không tương thích/không chứng nhận tuân
thủ JPEG AI. Chi tiết giới hạn, giao thức và diễn giải số liệu nằm trong báo cáo.

## Môi trường

Pilot được lưu trong `test_evidence/` chạy trên Python 3.11/PyTorch 2.6; lần kiểm
chứng worktree hiện tại chạy trên Python 3.13.14/PyTorch 2.15.0+cpu. Cài dependency
theo `requirements.txt` trong môi trường Conda:

```powershell
conda activate jpeg-ai
python -m pip install -r requirements.txt
```

Chạy kiểm thử:

```powershell
python -m unittest discover -s tests -v
```

## Dữ liệu và cấu hình

- Thư mục `data/` bị loại khỏi Git; cần tự cung cấp dữ liệu. Cấu hình RGB tổng quát
  yêu cầu ảnh huấn luyện trong `data/train/`, hiện chưa có trong checkout.
- Nhánh ảnh mặt dùng ORL tại `data/faces/` khi bộ dữ liệu được đặt vào workspace;
  lệnh `python -m src.prepare_faces --image-dir data/faces --out-dir runs/faces_train`
  tạo train-only images theo split identity để dùng với `configs/faces_lic.yaml`.
  Script không ghi đè thư mục output đã có.
- Có thể huấn luyện baseline RGB với DIV2K train HR theo điều kiện academic research
  của nhà cung cấp. Sau khi tải archive từ URL chính thức, giải nén an toàn và tạo
  manifest bằng `python tools/prepare_div2k.py`; xem `configs/div2k_lic.yaml` và
  `test_evidence/stage_m6/`. Không commit hoặc phân phối lại ảnh.
- Validation được chia xác định từ dữ liệu huấn luyện theo seed và `data.val_fraction` trong `configs/base.yaml`.
- Kodak (`data/kodak/`, 24 ảnh) chỉ dành cho đánh giá cuối; không được dùng chọn checkpoint.
- Mặc định dùng patch 256×256, micro-batch 1 và gradient accumulation 8. Có thể chỉnh các tham số trong `configs/base.yaml`.
- Mỗi run lưu cấu hình đã giải quyết, thông tin môi trường, danh sách train/validation, log và checkpoint trong `runs/<exp_name>/`.

Thí nghiệm DIV2K pilot được tái lập bằng:

```powershell
python tools/prepare_div2k.py
python -m src.train --config configs/div2k_lic.yaml
foreach ($codec in @("jpeg", "webp", "avif")) {
    python -m src.eval_rd --eval-dir data/kodak --baseline $codec --qualities 10 20 30 40 50 60 70 80 90 --exp_name "div2k_$codec" --out_csv test_evidence/stage_m6/kodak_rd.csv
}
python -m src.eval_rd --eval-dir data/kodak --checkpoint runs/div2k_train/div2k_lic_mse/checkpoints/best.pt --codec-mode bitstream --arch scale_hyperprior --config configs/div2k_lic.yaml --exp_name div2k_lic_mse --out_csv test_evidence/stage_m6/kodak_rd.csv
python -m src.train --config configs/div2k_lic.yaml --lmbda 0.2 --epochs 10 --exp-name div2k_lic_mse_lam0_2 --seed 42
python -m src.eval_rd --eval-dir data/kodak --checkpoint runs/div2k_train/div2k_lic_mse_lam0_2/checkpoints/best.pt --codec-mode bitstream --arch scale_hyperprior --config configs/div2k_lic.yaml --lambda_val 0.2 --exp_name div2k_lic_mse_lam0_2 --out_csv test_evidence/stage_m6/kodak_rd.csv
python tools/summarize_kodak_rd.py
```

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

## Đánh giá mở rộng: nhánh PCA, codec hiện đại, metric ngữ nghĩa

```bash
# Sweep PCA (eigenface) theo k, số bit; chia train/test theo danh tính
python -m src.pca_sweep --image-dir data/faces --out-dir runs/pca_face \
  --k 5 10 20 40 80 160 --bits 2 4 6 8 --export-test-dir runs/pca_face/test_images

# Codec cổ điển trên cùng 60 ảnh test: JPEG / WebP / AVIF, lưu ảnh giải mã
python -m src.eval_rd --eval-dir runs/pca_face/test_images --baseline webp \
  --qualities 1 5 30 90 --exp_name webp --out_csv runs/faces_bench/codecs.csv \
  --save-decoded-dir runs/faces_bench/decoded

# cosine / rank-1 cho mọi codec trên cùng basis PCA
python -m src.semantic_eval --train-dir data/faces \
  --reference-dir runs/pca_face/test_images --k 160 --metrics-csv runs/faces_bench/codecs.csv \
  --decoded webp_q30=runs/faces_bench/decoded/webp_q30 --out-csv runs/faces_bench/semantic.csv

# Bitstream thật cho PCA (range coder) + điểm hoà vốn so với codec cổ điển
python -m src.pca_codec --image-dir data/faces --k 20 160 --bits 4 8 \
  --out-csv runs/faces_bench/pca_bitstream.csv

# Chi phí padding 64-multiple và MACs/tham số của mô hình
python -m src.pad_overhead --csv runs/faces_bench/lic.csv \
  --eval-dir runs/pca_face/test_images --out-csv runs/faces_bench/pad_overhead.csv
python -m src.model_stats --checkpoint <best.pt> --height 128 --width 128 \
  --out-json runs/faces_bench/model_stats.json
```

Chuẩn bị split identity trước khi huấn luyện face LIC trên checkout mới:

```powershell
python -m src.prepare_faces --image-dir data/faces --out-dir runs/faces_train --seed 42
python -m src.pca_sweep --image-dir data/faces --out-dir runs/pca_face `
  --k 5 10 20 40 80 160 --bits 2 4 6 8 --export-test-dir runs/pca_face/test_images
python -m src.train --config configs/faces_lic.yaml
```

Huấn luyện LIC RGB trên subset DIV2K và đánh giá trên Kodak:

```powershell
python -m src.train --config configs/div2k_lic.yaml
python -m src.eval_rd --eval-dir data/kodak `
  --checkpoint runs/div2k_train/div2k_lic_mse/checkpoints/best.pt `
  --codec-mode bitstream --out_csv runs/div2k_rd/lic_bitstream.csv
```

Kết quả chi tiết và bảng số nằm trong `BAO_CAO.md` (Chương 4) và `test_evidence/stage_m5/`.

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
  eval_rd.py            Đánh giá LIC/JPEG/WebP/AVIF, rate và chất lượng
  analyze_artifacts.py  Error map, top-k patch và ảnh so sánh
  synthesize_report.py  Tổng hợp CSV và báo cáo Markdown
  pca_features.py       PCA/eigenface closed-form, lượng tử, water-filling, basis bytes
  pca_sweep.py          Sweep k×bits, chia theo danh tính, cosine/rank-1
  prepare_faces.py      Tạo train-only ORL image folder theo identity split
  eval_rd.py            Đánh giá LIC/JPEG/WebP/AVIF, rate và chất lượng
  pca_codec.py          Range coder cho hệ số PCA, phân tích điểm hoà vốn
  semantic_eval.py      cosine/rank-1 cho ảnh giải mã của mọi codec
  pad_overhead.py       Chi phí padding bội số 64 của LIC
  model_stats.py        Tham số và MACs của mô hình
tests/                  Kiểm thử đơn vị và smoke test
```
