# Khảo sát & Thực nghiệm Nén ảnh Học sâu (Learned Image Compression — JPEG AI)

Dự án xây dựng và đánh giá hệ thống **Nén ảnh dựa trên học máy (Learned Image Compression — LIC)** theo định hướng **JPEG AI** sử dụng kiến trúc **Autoencoder kết hợp Hyperprior** trên nền tảng thuần **PyTorch** + `pytorch-msssim` (không phụ thuộc biên dịch C++ mở rộng), tối ưu hóa để chạy ổn định trên **NVIDIA GeForce RTX 3050 Ti (4 GB VRAM)**.

---

## 1. Mục tiêu & Phạm vi dự án

* **Bài toán nén / giải nén:**
  * **Chiều nén (Encoding):** Nhận ảnh RGB đầu vào kích thước $H \times W$ (được đệm theo bội số `64` khi cần), ánh xạ sang biểu diễn tiềm ẩn và ước lượng chi phí bit trên mỗi pixel (`bpp`).
  * **Chiều giải nén (Decoding):** Tái tạo ảnh từ biểu diễn tiềm ẩn đã lượng tử hóa, cắt bỏ phần đệm về kích thước gốc $H \times W$ và đánh giá chất lượng qua `PSNR`, `MS-SSIM` cùng thời gian suy diễn (`enc_ms`, `dec_ms`).
* **Hai trục thực nghiệm cốt lõi:**
  1. **Trục 1 — Hàm mất mát & hệ số cân bằng $\lambda$ (`mse` vs `msssim`):** Khảo sát sự đánh đổi giữa `bpp`, `PSNR` và `MS-SSIM` trên `scale_hyperprior`.
  2. **Trục 2 — Kiến trúc nhánh Hyperprior:** So sánh `scale_hyperprior`, `mean_scale_hyperprior`, và `residual_hyperprior` trên cùng hàm loss `mse` và tập đánh giá **Kodak**.
* **Phân tích chất lượng & Artifacts (Giai đoạn 5):** Tính bản đồ lỗi (`error map`), tự động cắt các vùng `top-k` patch lỗi lớn nhất, phân loại các dạng artifacts đặc trưng (`texture_smoothing`, `edge_blur_ringing`, `color_shift`) và tổng hợp bảng/báo cáo.

---

## 2. Môi trường & Dữ liệu

* **Phần cứng:** NVIDIA GeForce RTX 3050 Ti (**4 GB VRAM**).
* **Môi trường phần mềm:**
  * Conda environment: `jpeg-ai`
  * Python: `3.11`
  * PyTorch: `2.6.0+cu124` (CUDA enabled), `pytorch-msssim`, `pandas`, `numpy`, `matplotlib`
* **Dữ liệu:**
  * **Huấn luyện:** `150` ảnh từ tập **CLIC** (`data/train/`), cắt *patch* `256 x 256` (`4` *patch*/ảnh) với *micro-batching* (`batch_size = 1`), *gradient accumulation* (`8` bước), hỗ trợ lưu/khôi phục *checkpoint* (`best.pt`, `--resume`).
  * **Đánh giá:** Tập chuẩn **Kodak** (`data/kodak/`, `24` ảnh) và mốc đối chiếu truyền thống `jpeg_baseline` (`q75`).

---

## 3. Cấu trúc thư mục dự án

```text
JPEG-AI/
├── data/
│   ├── kodak/                  # 24 ảnh đánh giá Kodak
│   └── train/                  # 150 ảnh huấn luyện CLIC
├── src/
│   ├── datasets.py             # TrainPatchDataset và EvalImageDataset
│   ├── models.py               # scale_hyperprior, mean_scale_hyperprior, residual_hyperprior
│   ├── losses.py               # RateDistortionLoss (MSE và MS-SSIM)
│   ├── train.py                # Huấn luyện micro-batch, grad accumulation, checkpoint & --resume
│   ├── eval_rd.py              # Padding/unpad, tính bpp/PSNR/MS-SSIM/enc_ms/dec_ms, JPEG baseline
│   ├── analyze_artifacts.py    # Error map, top-k patch, phân loại artifacts & ảnh ghép so sánh
│   └── synthesize_report.py    # Tổng hợp bảng CSV và báo cáo nháp Giai đoạn 5 từ runs/
├── runs/
│   ├── summary_metrics.csv             # Log chi tiết các lần đánh giá trên Kodak
│   ├── rd_summary_mean.csv             # Bảng trung bình R-D
│   ├── final_synthesis_table.csv       # Bảng tổng hợp các cấu hình (Bước 5.2)
│   ├── report_draft_stage5.md          # Bản nháp tổng hợp R-D & artifacts (Bước 5.2)
│   ├── rd_curves_kodak.png             # Biểu đồ đường cong R-D toàn cảnh
│   ├── rd_curves_kodak_lic_zoom.png    # Biểu đồ phóng to vùng bitrate thấp của LIC
│   ├── artifacts_analysis/             # Phân tích MSE vs MS-SSIM (3 ảnh kodim01t - kodim03t)
│   ├── artifacts_analysis_arch/        # Phân tích Mean-Scale vs Residual (kodim01t - kodim02t)
│   ├── artifacts_analysis_4img/        # Phân tích mở rộng 4 ảnh (kodim01t - kodim04t)
│   └── <exp_name>/                     # Checkpoint (best.pt) và train_log.csv từng thí nghiệm
└── README.md