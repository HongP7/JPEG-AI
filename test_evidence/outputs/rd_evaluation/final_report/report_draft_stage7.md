# Tổng hợp kết quả LIC và phân tích artifacts

## Phân biệt bitrate

`estimated_entropy` là bitrate ước lượng từ likelihood; `actual_*` là bitrate tính từ số byte đã mã hóa. Không so sánh hai loại rate như thể chúng cùng nguồn đo.

## Kết quả trung bình theo cấu hình

| exp_name | arch | loss_type | lambda_val | rate_source | bpp | estimated_bpp | actual_bpp | psnr | ms_ssim | inference_ms | enc_ms | dec_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evidence_pilot_mse | scale_hyperprior | mse | 0.01 | actual_entropy_bitstream | 0.1596 | 0.0561 | 0.1596 | 12.1421 | 0.4359 |  | 17.3627 | 2.5108 |
| evidence_pilot_msssim | scale_hyperprior | msssim | 0.01 | actual_entropy_bitstream | 0.1596 | 0.0561 | 0.1596 | 12.1424 | 0.4360 |  | 17.0743 | 3.0573 |
| jpeg_baseline_jpeg_q30_q30 | jpeg_baseline | jpeg_q30 | q30 | actual_jpeg_bytes | 1.1060 |  | 1.1060 | 29.7480 | 0.8818 |  | 0.4190 | 0.5370 |
| jpeg_baseline_jpeg_q50_q50 | jpeg_baseline | jpeg_q50 | q50 | actual_jpeg_bytes | 1.3483 |  | 1.3483 | 31.8607 | 0.9156 |  | 0.1797 | 0.4693 |
| jpeg_baseline_jpeg_q70_q70 | jpeg_baseline | jpeg_q70 | q70 | actual_jpeg_bytes | 1.8647 |  | 1.8647 | 36.4717 | 0.9715 |  | 0.1792 | 0.4758 |
| jpeg_baseline_jpeg_q90_q90 | jpeg_baseline | jpeg_q90 | q90 | actual_jpeg_bytes | 2.6470 |  | 2.6470 | 46.2756 | 0.9963 |  | 0.2191 | 0.5727 |
| evidence_pilot_mse | scale_hyperprior | mse | 0.01 | estimated_entropy | 0.0561 | 0.0561 |  | 12.1421 | 0.4359 | 10.3075 |  |  |
| evidence_pilot_msssim | scale_hyperprior | msssim | 0.01 | estimated_entropy | 0.0561 | 0.0561 |  | 12.1424 | 0.4360 | 11.4776 |  |  |

## Phân tích artifacts

### Nguồn: C:\Users\phucp\OneDrive\Tài liệu\GitHub\JPEG-AI\test_evidence\outputs\rd_evaluation\artifacts_analysis\artifact_analysis_report.txt

```text
[kodim01t.jpg] estimated_bpp_mse=0.05606303371853299 | estimated_bpp_msssim=0.05606303371853299 | mean_err_mse=0.1786 | mean_err_msssim=0.1786
  - kodim01t_top1_y22_x0.png: mean_err=0.1603, PSNR_MSE=14.00dB, PSNR_MSSSIM=14.00dB -> edge_blur_ringing (nhoe/rang cua bien)
[kodim02t.jpg] estimated_bpp_mse=0.05606303371853299 | estimated_bpp_msssim=0.05606303371853299 | mean_err_mse=0.2586 | mean_err_msssim=0.2586
  - kodim02t_top1_y22_x22.png: mean_err=0.2579, PSNR_MSE=10.91dB, PSNR_MSSSIM=10.91dB -> color_shift (sai lech mau sac)
[kodim03t.jpg] estimated_bpp_mse=0.05606303371853299 | estimated_bpp_msssim=0.05606303371853299 | mean_err_mse=0.2099 | mean_err_msssim=0.2099
  - kodim03t_top1_y22_x9.png: mean_err=0.2042, PSNR_MSE=12.52dB, PSNR_MSSSIM=12.52dB -> edge_blur_ringing (nhoe/rang cua bien)
```
