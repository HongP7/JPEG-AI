# M6 evidence — DIV2K to Kodak

## Data and protocol

- Downloaded the official DIV2K train-HR archive (`3,530,603,713` bytes) from the
  provider's source. `div2k_manifest.json` records the archive SHA-256
  (`9d0b9c463f6e35b6c62cc6a930ee2224f670b34c1df841a57670f9acf0f6c335`), each
  extracted PNG's SHA-256, the source URL, and the academic-use/no-redistribution
  notice. The 800 source images and archive remain local under ignored `data/`.
- The pilot uses the first 256 filenames for training/validation: 205 train, 51
  validation, disjoint by image, seed 42. The 24 Kodak images are evaluation data.
- Both models use scale hyperprior (16/16/8 channels), 128x128 patches, one
  patch/image, batch 4 and MSE. `lambda=0.02` runs 5 epochs; an exploratory
  `lambda=0.2` run uses 10 epochs. Checkpoints are selected by validation PSNR.
- JPEG, WebP and AVIF are evaluated on the same 24 Kodak images at quality
  10, 20, ..., 90. LIC uses the actual experimental entropy-coded bitstream.

## Results

Means are across the 24 Kodak images. Rates are actual file/bitstream bytes per
original pixel; do not treat the non-overlapping rate ranges as a matched-rate
codec comparison.

| Codec / setting | Actual bpp | Estimated bpp | PSNR (dB) | MS-SSIM |
| --- | ---: | ---: | ---: | ---: |
| LIC, lambda=0.02, 5 epochs | 0.015042 | 0.009150 | 13.5155 | 0.374889 |
| LIC, lambda=0.2, 10 epochs | 0.012109 | 0.006215 | 13.5273 | 0.375979 |
| AVIF q10 | 0.104667 | — | 26.7768 | 0.904485 |
| WebP q10 | 0.296336 | — | 29.1512 | 0.939643 |
| JPEG q10 | 0.326589 | — | 26.6718 | 0.894242 |

The LIC points are far below the tested classical-codec range in rate and also
substantially worse in reconstruction quality. The higher lambda trial did not
produce a meaningful quality gain in this short run. After seeing the first Kodak
pilot, lambda=0.2 was tried; therefore Kodak served as development feedback and
these results are exploratory, not a blind holdout claim or SOTA comparison.

The model has 52,443 parameters, 0.200 MiB of FP32 weights, and a 0.633 MiB
training checkpoint. At 128x128, encoder/decoder cost is 0.0136/0.0387 GMAC.
Observed average times on the larger Kodak inputs varied between runs and are
not a controlled speed benchmark.

## Reproduction and files

- `kodak_rd.csv`: per-image metrics for all three baseline sweeps and both LIC runs.
- `kodak_means.csv`: mean metrics by codec/quality.
- `kodak_rd_curve_psnr.png`, `kodak_rd_curve_ms_ssim.png`: plots from actual bpp.
- `model_stats*.json`: model size and MAC measurements.
- `config_*.yaml`, `environment.yaml`, `data_split_256.json`,
  `training_*.csv`: resolved training configs, environment, split and epoch logs.
- `div2k_manifest.json`: dataset provenance and per-file hashes.

Run `python tools/summarize_kodak_rd.py` after the evaluation CSV is complete to
recreate the mean table and figures. Training data and checkpoints are deliberately
not included in Git; DIV2K source-image rights remain with their respective owners.
