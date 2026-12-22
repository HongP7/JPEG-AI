# Evidence — codec hiện đại, metric ngữ nghĩa, bitstream PCA (07/12/2026)

Tập test: 60 ảnh ORL của 6 danh tính test (`runs/pca_face/test_images`, 112×92, xám).
Basis PCA: fit trên 28 danh tính train của `data/faces`, k = 160 (semantic) hoặc theo
từng cấu hình (bitstream).

## Tệp

| Tệp | Nội dung |
| --- | --- |
| `codecs.csv` | JPEG/WebP/AVIF, quality 1–90, 60 ảnh × 10 mức (schema `src/eval_rd.py`) |
| `lic.csv` | LIC bitstream thật, 3 checkpoint × 60 ảnh; cột lambda trong file lịch sử sai do evaluator chưa đọc `config.loss.lmbda` |
| `lic_verified.csv` | Đánh giá lại cùng checkpoint, λ được đọc đúng từ config lồng nhau; 180 ảnh tổng |
| `semantic.csv` | cosine + rank-1 + PSNR của 33 điểm đo trên cùng basis PCA |
| `pca_bitstream.csv` | PCA range coder thật: payload/header/tổng bpp, điểm hoà vốn |
| `pad_overhead.csv` | bpp theo pixel gốc vs pixel đã mã hóa (112×92 → 128×128) |
| `model_stats.json` | kết quả cũ; trường `checkpoint_mib` thực chất là kích thước trọng số FP32 |
| `model_stats_verified.json` | trọng số FP32 và kích thước file checkpoint được báo riêng |

## Lệnh tái lập

```bash
for c in jpeg webp avif; do
  python -m src.eval_rd --eval-dir runs/pca_face/test_images --baseline $c \
    --qualities 1 2 3 5 10 20 30 50 70 90 --exp_name $c \
    --out_csv runs/faces_bench/codecs.csv --save-decoded-dir runs/faces_bench/decoded
done

for e in lic_faces_mse lic_faces_mse_008 lic_faces_mse_030; do
  python -m src.eval_rd --eval-dir runs/pca_face/test_images \
    --checkpoint runs/faces_train/runs/$e/checkpoints/best.pt --codec-mode bitstream \
    --exp_name $e --out_csv runs/faces_bench/lic.csv --save-decoded-dir runs/faces_bench/decoded
done

python -m src.semantic_eval --train-dir data/faces \
  --reference-dir runs/pca_face/test_images --k 160 \
  --metrics-csv runs/faces_bench/all_metrics.csv --out-csv runs/faces_bench/semantic.csv \
  $(for d in runs/faces_bench/decoded/*/; do echo "--decoded $(basename $d)=$d"; done)

python -m src.pca_codec --image-dir data/faces --k 5 10 20 160 --bits 2 4 8 \
  --out-csv runs/faces_bench/pca_bitstream.csv

python -m src.pad_overhead --csv runs/faces_bench/lic.csv \
  --eval-dir runs/pca_face/test_images --out-csv runs/faces_bench/pad_overhead.csv

python -m src.model_stats --checkpoint runs/faces_train/runs/lic_faces_mse/checkpoints/best.pt \
  --height 128 --width 128 --out-json runs/faces_bench/model_stats.json
```

`all_metrics.csv` = `codecs.csv` + phần thân của `lic.csv` (ghép bpp theo `exp_name`).

## Kết quả dùng trong báo cáo

1. **WebP/AVIF áp đảo JPEG**: WebP q1 = 0,264 bpp @27,95 dB; JPEG q1 = 0,664 bpp
   @22,59 dB — rẻ hơn 2,5×, đẹp hơn 5,4 dB.
2. **Rank-1 bão hoà**: mọi codec cổ điển đều 1,000 ngay tại điểm rẻ nhất; PCA cũng
   1,000 ở k=20. ORL không chứa thách thức nhận dạng → chỉ còn sàn bit để so.
3. **LIC pilot sụp**: 0,228 bpp, 13,5 dB, cosine −0,085, rank-1 0,167; ba λ cùng
   0,2283 bpp (latent gần hằng số). Pad 64-multiple làm +59 % diện tích nên bpp theo
   pixel mã hóa chỉ 0,144.
4. **Header PCA đặc biệt lớn ở cấu hình nhẹ**: chiếm khoảng 97.5% stream tại k=5,b=2
   và 94.5% tại k=20,b=4; tỷ lệ giảm còn khoảng 76.2% tại k=160,b=8. Đây chưa tính
   basis PCA dùng chung. Ước tính hòa vốn với WebP phụ thuộc giả định chia sẻ/khấu hao
   basis và header; xem các cột break-even trong `pca_bitstream.csv`.
5. **Độ phức tạp**: 52.443 tham số, 0,0136 + 0,0387 GMAC/ảnh 128×128 (3.192 MAC/pixel).
   Không dùng tỷ lệ so sánh với ELIC vì cấu hình/phần cứng và giao thức đo khác nhau.

## Hiệu chỉnh metadata λ

Checkpoint lưu λ tại `config.loss.lmbda`, trong khi evaluator cũ chỉ đọc `config.lmbda`
ở top-level. Vì vậy `lic.csv` ghi 0.01 cho cả ba checkpoint dù cấu hình huấn luyện là
0.02, 0.08 và 0.30. Đã sửa evaluator, thêm hồi quy test và tạo `lic_verified.csv` từ
đúng các checkpoint cũ; không huấn luyện lại và không thay đổi metric/bitstream, chỉ
khôi phục nhãn λ chính xác. Dùng file verified cho mọi phân tích theo λ.

## Hiệu chỉnh kích thước mô hình/checkpoint

Trong `model_stats.json`, trường lịch sử `checkpoint_mib` được tính từ
`số_tham_số × 4 byte`, tức kích thước trọng số FP32 (0,200 MiB), không phải kích
thước file `.pt`. Evaluator hiện ghi `model_weights_mib` và
`checkpoint_file_mib` riêng trong `model_stats_verified.json`. Với checkpoint λ=0.02
đã lưu, file training checkpoint là 663,639 byte (0,633 MiB); trọng số inference là
0,200 MiB. Không cộng cả trạng thái optimizer vào bitstream theo ảnh.
