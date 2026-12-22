# Dàn ý slide bảo vệ đồ án

**Thời lượng gợi ý:** 10–12 phút trình bày + hỏi đáp. Dàn ý này bám số liệu đã có;
không tuyên bố nguyên mẫu là JPEG AI conformance implementation. Ảnh/biểu đồ có thể
lấy từ `test_evidence/stage_m4/faces/` và các ảnh giải mã trong
`runs/faces_bench/decoded/`.

## Slide 1 — Tên đề tài

**Khảo sát nguyên lý JPEG AI thông qua Learned Image Compression**  
Autoencoder, Hyperprior và PCA trên tập ảnh mặt ORL

- Thành viên: Lê Minh Nhật (22127308), Nguyễn Hồng Phúc (22127333)
- GVHD: Lý Quốc Ngọc
- Phạm vi: khảo sát + cài đặt nguyên mẫu; chưa tuân thủ bitstream JPEG AI.

## Slide 2 — Động lực

- Dữ liệu ảnh tăng nhanh → cần giảm bit nhưng giữ chất lượng.
- Codec truyền thống như JPEG dùng biến đổi/lượng tử/mã entropy thiết kế thủ công.
- LIC học biến đổi và xác suất latent từ dữ liệu.
- JPEG AI là tiêu chuẩn học máy có codestream/decoder chuẩn; demo này chỉ khảo sát
  nguyên lý.

**Minh họa:** ảnh gốc → bitstream → ảnh tái tạo.

## Slide 3 — Phát biểu bài toán và framework tổng quát

**Input:** file ảnh \(x\). **Output:** bitstream \(b\).  
Ngược lại: `decode(b, model/metadata) -> x_hat`.

1. Chuẩn hóa dữ liệu
2. Biểu diễn
3. Lượng tử hóa
4. Mô hình xác suất
5. Mã hóa entropy
6. Giải mã/tái tạo
7. Đánh giá rate–distortion + độ phức tạp

**Ẩn số:** transform, latent, số bit, prior/context, side information, distortion và
trade-off rate–distortion.

## Slide 4 — Related works: tiến triển

| Mốc | Đóng góp theo công đoạn |
| --- | --- |
| JPEG | DCT + lượng tử + entropy coding chuẩn hóa |
| Ballé 2018 | Autoencoder + scale hyperprior cho \(p(y\mid z)\) |
| Minnen 2018 | Thêm autoregressive context, đổi chất lượng lấy giải mã tuần tự |
| Cheng 2020 | Gaussian mixture rời rạc + attention |
| ELIC 2022 | Nhóm kênh/context hướng hiệu quả |
| JPEG AI v1 2025 | Chuẩn hóa bitstream learned coding và chức năng hệ thống |

**Thông điệp:** giải pháp sau thường cải tiến mô hình entropy/transform nhưng khác
nhau về chi phí tính toán và hỗ trợ chuẩn.

## Slide 5 — Dữ liệu và thiết kế đánh giá

- ORL: 400 ảnh, 40 danh tính, 10 ảnh/người, 112×92 grayscale.
- Chia theo người: 28 train / 6 validation / 6 test; test có 60 ảnh.
- Ground truth huấn luyện nén là chính ảnh đầu vào; không có label compression.
- Label identity chỉ dùng split và rank-1.
- ORL nền đơn giản, ảnh gần chính diện → benchmark hạn chế.

**Minh họa:** sơ đồ 28/6/6 và ví dụ biến thể kính/biểu cảm.

## Slide 6 — PCA/eigenface: vector đặc trưng

\[
f=U_k(x-\mu),\qquad \hat{x}=\mu+U_k^T f
\]

- Fit mean/basis trên 280 ảnh train, không lấy test.
- Mỗi ảnh 112×92 → vector 10,304 chiều → đặc trưng k chiều.
- Lượng tử hệ số rồi mã hóa; basis là side information cần tính vào chi phí.
- PCA là phép thống kê tuyến tính, không phải mạng deep learning.

## Slide 7 — Autoencoder + Hyperprior

```text
x -> g_a -> y -> quantize -> y_hat -> g_s -> x_hat
             \-> h_a -> z -> quantize -> z_hat
                              h_s(z_hat) -> p(y|z)
```

- Mạng học analysis/synthesis transform và hyperprior.
- Prior \(p(z)\) factorized; Gaussian \(p(y\mid z)\).
- Loss \(L=R+\lambda D\), \(D=\mathrm{MSE}\) hoặc \(1-\mathrm{MS\text{-}SSIM}\).
- Huấn luyện dùng nhiễu lượng tử xấp xỉ; inference làm tròn và range-code.

## Slide 8 — Huấn luyện, kiểm thử, đánh giá

```text
Train: x -> model -> x_hat -> loss(x,x_hat, likelihoods) -> update
Test:  x -> encoder -> bitstream -> decoder + same checkpoint -> x_hat
```

- LIC: 238 train + 42 validation trong 28 identity; 64×64 patch, 12 epoch.
- λ được chạy: 0.02, 0.08, 0.30.
- Metric: actual bpp, estimated bpp, PSNR, MS-SSIM, cosine, rank-1,
  milliseconds, tham số/MACs.
- Rate–distortion loss không thay thế việc đo byte bitstream.

## Slide 9 — Kết quả codec trên cùng 60 ảnh

| Codec | bpp | PSNR | MS-SSIM |
| --- | ---: | ---: | ---: |
| JPEG q1 | 0.664 | 22.59 dB | 0.558 |
| WebP q1 | **0.264** | **27.95 dB** | **0.796** |
| AVIF q1 | 0.337 | 25.86 dB | 0.730 |
| LIC λ=0.02 | 0.228 | 13.43 dB | 0.324 |
| PCA k20/b4 | 0.154* | 20.06 dB | — |

`*` PCA stream chưa cộng basis 865,536 byte; không so bitrate PCA trần như chi phí đầy
đủ. WebP q1 dùng ít bit hơn JPEG q1 khoảng 60%, đồng thời PSNR cao hơn khoảng 5.36 dB.

**Hình:** `test_evidence/stage_m4/faces/rd_curve_psnr.png`.

## Slide 10 — Thí nghiệm ảnh tự nhiên DIV2K → Kodak

- Train 256/800 DIV2K (205/51, seed 42); λ=0.02/5 ep và exploratory λ=0.2/10 ep.
- Test 24 Kodak; JPEG/WebP/AVIF quét q10–q90. λ=0.2 có phản hồi từ Kodak, nên M6 không mù độc lập.

| Codec/cấu hình | Actual bpp | PSNR | MS-SSIM |
| --- | ---: | ---: | ---: |
| LIC λ=0.02, 5 ep | 0.0150 | 13.52 dB | 0.375 |
| LIC λ=0.2, 10 ep | 0.0121 | 13.53 dB | 0.376 |
| AVIF q10 | 0.1047 | 26.78 dB | 0.904 |
| WebP q10 | 0.2963 | 29.15 dB | 0.940 |
| JPEG q10 | 0.3266 | 26.67 dB | 0.894 |

**Hình:** `test_evidence/stage_m6/kodak_rd_curve_psnr.png`.

## Slide 11 — Diễn giải: tốt hơn ở điểm nào?

- WebP là điểm cân bằng tốt nhất trong các quality thấp đã trình bày.
- LIC tiết kiệm bitrate so với WebP một ít nhưng hình ảnh kém rõ rệt; rank-1 0.167.
- PCA tạo vector ngắn, nhưng basis và header quyết định tổng rate; cần khấu hao trên
  nhiều ảnh mới có ý nghĩa.
- ORL khiến rank-1 bão hòa ở codec cổ điển → không đủ chứng minh lợi ích semantic.
- Không tính BD-rate khi các đường không có miền chất lượng chung.

## Slide 12 — Độ phức tạp và hạn chế

- LIC: 52,443 tham số; encode 0.0136 GMAC, decode 0.0387 GMAC trên ảnh padded
  128×128; khoảng 7.86/3.98 ms encode/decode trong lần chạy CPU.
- Padding 112×92 → 128×128 làm tăng diện tích mã 59%.
- LIC estimated 0.00647 bpp nhưng actual bitstream 0.22826 bpp (~35×).
- Kodak M6: actual/estimated bpp là 0.0150/0.00915 (λ=0.02) và
  0.0121/0.00622 (λ=0.2); PSNR chỉ khoảng 13.5 dB.
- Một seed, subset 256 ảnh, mạng nông/ít epoch; thời gian CPU chưa warm-up và không
  so trực tiếp giữa các lượt.
- Không phải JPEG AI; không kiểm tra interoperability/conformance.

## Slide 13 — Kết luận và hướng phát triển

- Đã triển khai PCA/eigenface, LIC hyperprior và pipeline đánh giá nhiều codec.
- Trên giao thức ORL đã đo, WebP q1 tốt hơn JPEG q1; LIC chưa cạnh tranh về chất
  lượng; PCA cần tính basis.
- Kodak/DIV2K M6 cũng cho thấy nguyên mẫu LIC hiện tại chưa cạnh tranh về chất lượng.
- Mở rộng: nhiều ảnh/epoch/seed DIV2K, coder thực tế, SOTA checkpoint và test
  JPEG AI Verification Model.
- **Cảm ơn — câu hỏi?**

## Slide 14 — Phân công công việc

| Thành viên | Phần việc chính | Sản phẩm |
| --- | --- | --- |
| Lê Minh Nhật — 22127308 | Related works/chuẩn, ORL, PCA/eigenface, lượng tử và overhead basis | Chương 1–2, nhánh PCA Chương 3–4 |
| Nguyễn Hồng Phúc — 22127333 | Autoencoder–hyperprior, loss, huấn luyện LIC, entropy bitstream, codec và complexity | Nhánh LIC Chương 3–4 |
| Cùng thực hiện | Protocol, đối chiếu số liệu, kiểm thử, kết luận và trình bày | Chương 4–5, báo cáo và slides |

