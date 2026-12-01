# JPEG-AI — Learned Image Compression (Pure PyTorch)

Dự án khảo sát nguyên lý nén ảnh dựa trên học sâu (**Learned Image Compression / Hyperprior**) và xây dựng pipeline thực nghiệm theo từng bước bằng **PyTorch thuần + `pytorch-msssim`** (không sử dụng thư viện `compressai` để tránh xung đột build C++), được tối ưu cho phần cứng GPU giới hạn (**NVIDIA GeForce RTX 3050 Ti Laptop GPU — 4 GB VRAM**).

---

## Tổng quan Giai đoạn 1 (Đã hoàn thành)

### Bước 1.1 — Môi trường & Khung thư mục
* **Môi trường:** Conda environment `jpeg-ai` chạy Python 3.11, `torch` `2.6.0+cu124` với CUDA hoạt động (`torch.cuda.is_available() == True`) trên **NVIDIA GeForce RTX 3050 Ti Laptop GPU**.
* **Thư viện chính:** `torch`, `torchvision`, `pytorch-msssim`, `numpy`, `pandas`, `pyyaml`, `matplotlib` (không cài `compressai`).
* **Cấu trúc thư mục dự án:**
  * `configs/` — cấu hình thí nghiệm (điều chỉnh `batch_size`, `grad_accum_steps`, `patch_size` phù hợp 4 GB VRAM).
  * `data/train/` — tập ảnh huấn luyện.
  * `data/kodak/` — tập ảnh đánh giá chuẩn.
  * `src/` — mã nguồn (`datasets.py`, `models.py`, `losses.py`, `train.py`, `eval_rd.py`, `analyze_artifacts.py`).
  * `runs/` — lưu checkpoint, log huấn luyện, bảng kết quả và ảnh phân tích.

### Bước 1.2 — Chuẩn bị dữ liệu & `src/datasets.py`
* **Tập huấn luyện (`data/train/`):** Lấy **150 ảnh đầu tiên** từ bộ **CLIC** (`clic2020_professional_train`) để vừa sức chạy thử nghiệm trên GPU 4 GB VRAM.
* **Tập đánh giá (`data/kodak/`):** Bộ **24 ảnh** Kodak lossless (`kodim01.png` – `kodim24.png`), giữ nguyên kích thước gốc và tách biệt hoàn toàn khỏi tập huấn luyện.
* **Module `src/datasets.py`:**
  * `TrainPatchDataset`: đọc ảnh từ `data/train/`, chuẩn hóa `float32` trong `[0.0, 1.0]`, tự động pad (mode `reflect`) nếu ảnh nhỏ hơn `patch_size`, cắt ngẫu nhiên patch `256x256` và hỗ trợ lật ngang ngẫu nhiên (`random_hflip`).
  * `EvalImageDataset`: đọc ảnh từ `data/kodak/`, giữ nguyên kích thước gốc và trả kèm tên file (cùng kích thước gốc).

---

## Kiểm tra lại Giai đoạn 1

Kiểm tra môi trường và GPU:

```powershell
$PY = "C:\Users\phucp\anaconda3\envs\jpeg-ai\python.exe"
& $PY -c "import torch, torchvision, pytorch_msssim, numpy, pandas, yaml, matplotlib; assert torch.cuda.is_available(), 'CUDA is False'; print('OK - CUDA:', torch.cuda.get_device_name(0), '| torch:', torch.__version__)"