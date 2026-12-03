# results/exports

Nơi duy nhất chứa các gói export kết quả OPERA.

| file | nội dung |
|---|---|
| `opera_full_2026-11-24.zip` | **Bản chính, mới nhất.** Forecasting 798 run (399 cặp vanilla/OPERA, có severity sweep 20 điều kiện) + classification 240 run. Đã bao trùm `tong_ket_2_tuan_2026-11-18` và `classification_native_2026-11-19`. |
| `archive_superseded_2026-10-31_to_2026-11-19.zip` | Chỉ chứa các file trong 5 gói cũ **không** có bản giống hệt (theo CRC) trong bản chính, giữ nguyên thư mục gốc của từng gói. |

Các gói cũ đã gộp vào archive (chỉ giữ phần không trùng):

| gói cũ | số file giữ lại | gồm |
|---|---|---|
| `opera_noaa_cgmacros_2026-10-31` | 68 | results.json/train.log NOAA+CGMacros bản trước khi chạy lại, benchmark CSV, SUMMARY.md, slurm logs |
| `opera_native_results_2026-11-11` | 32 | TONG_HOP.md, summary CSV, hình severity, TOM_TAT_SEVERITY.md, script, nan_debug |
| `tong_ket_15_11` | 312 | results.json/config/train.log bản cũ (trước khi chạy lại), TONG_KET.md, BANG_SO_LIEU.md, summary CSV, code |
| `tong_ket_2_tuan_2026-11-18` | 3 | README, per_run.csv, excluded_runs.csv bản cũ |
| `classification_native_2026-11-19` | 4 | README, 3 slurm log bản cũ |

Mọi file còn lại của các gói cũ đều có bản giống hệt trong `opera_full_2026-11-24.zip`.
