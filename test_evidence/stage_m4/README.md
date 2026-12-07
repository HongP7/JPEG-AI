# Minh chứng M4 — số liệu đo thật (Kodak + tập mặt ORL)

Thư mục này chứa kết quả của đợt chạy M3–M4, sinh bằng chính code trong `src/`.
Không có số nào được chép tay vào CSV.

## Cấu trúc

| Thư mục | Nội dung |
| --- | --- |
| `kodak/` | `summary.csv` (JPEG 7 mức Q × 24 ảnh Kodak), `final_synthesis_table.csv`, `bd_rate_table.csv`, 2 hình R–D |
| `faces/` | `pca_sweep.csv` (1.440 dòng = 24 cấu hình `k×b` × 60 ảnh test), `pca_sweep_summary.json` (split, basis bytes), `summary.csv` (PCA + JPEG + LIC), 2 hình R–D, `bd_rate_table.csv` |
| `lic/` | `summary.csv` (3 mô hình LIC × 2 chế độ rate trên 60 ảnh mặt test), `identity_split.json` (28/6/6 danh tính) |
| `manifest_kodak.json`, `manifest_faces.json` | SHA-256 của từng file dữ liệu dùng để đo (tái lập được tập test) |

## Cách tái lập

```bash
# 0. Môi trường
python -m venv .venv && .venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt

# 1. PCA sweep trên ORL (kèm xuất 60 ảnh test dạng PNG cho baseline)
.venv/Scripts/python -m src.pca_sweep --image-dir data/faces --out-dir runs/pca_face \
    --k 5 10 20 40 80 160 --bits 2 4 6 8 --export-test-dir runs/pca_face/test_images

# 2. Baseline JPEG cùng tập test
.venv/Scripts/python -m src.eval_rd --qualities 5 10 20 30 45 60 75 90 \
    --eval-dir runs/pca_face/test_images --out_csv runs/pca_face/jpeg.csv --exp_name face_jpeg
.venv/Scripts/python -m src.eval_rd --qualities 1 2 3 \
    --eval-dir runs/pca_face/test_images --out_csv runs/pca_face/jpeg_low.csv --exp_name face_jpeg_low

# 3. LIC nhỏ trên tập mặt (train chỉ chứa 28 danh tính train, xem lic/identity_split.json)
.venv/Scripts/python -m src.train --config configs/faces_lic.yaml
.venv/Scripts/python -m src.train --config configs/faces_lic.yaml --lmbda 0.08 --exp-name lic_faces_mse_008
.venv/Scripts/python -m src.train --config configs/faces_lic.yaml --lmbda 0.3  --exp-name lic_faces_mse_030
.venv/Scripts/python -m src.eval_rd --checkpoint runs/faces_train/runs/lic_faces_mse/checkpoints/best.pt \
    --arch scale_hyperprior --codec-mode bitstream \
    --eval-dir runs/pca_face/test_images --out_csv runs/faces_lic/summary.csv --exp_name lic_faces_mse

# 4. Kodak
.venv/Scripts/python -m src.eval_rd --qualities 10 20 30 45 60 75 90 \
    --eval-dir data/kodak --out_csv runs/rd_kodak/summary.csv --exp_name jpeg_baseline

# 5. Báo cáo + hình
.venv/Scripts/python -m src.synthesize_report --summary-csv runs/rd_kodak/summary.csv --out-dir runs/rd_kodak/final
.venv/Scripts/python -m src.synthesize_report --summary-csv runs/pca_face/summary.csv --out-dir runs/pca_face/final
```

`runs/pca_face/summary.csv` trong thư mục này được ghép từ `pca_sweep.csv` +
`jpeg.csv` + `jpeg_low.csv` + `runs/faces_lic/summary.csv` bằng `pandas.concat`
(giữ nguyên cột gốc của `src/eval_rd.py`).

## Điều KHÔNG có trong đợt này

- **LIC trên Kodak**: không có checkpoint nào được commit (`*.pt` bị gitignore), và
  huấn luyện lại cần DIV2K/CLIC + GPU. Vì vậy `kodak/summary.csv` chỉ có JPEG.
- **Mốc pretrained SOTA**: `pip install compressai` thất bại trên máy này
  (`Failed to build installable wheels`, cần MSVC cho C++ extension).
- **BD-rate định lượng**: đường PCA và JPEG chỉ chồng lấn chất lượng trong khoảng
  0,18 dB ([22,41; 22,59]), và LIC pilot nằm hoàn toàn dưới JPEG → bảng BD-rate
  ghi đúng "do not overlap" thay vì một con số vô nghĩa.
