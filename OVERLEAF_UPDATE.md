# Cập nhật bảng chi tiết lên Overleaf

*Cập nhật 2026-12-04. Bản PDF mới nhất: `paper/OPERA_build_2026-12-04_22_pages.pdf`.*

Lần cập nhật này thêm vào phụ lục:
- **2 bảng sai số theo từng điều kiện** (một bảng MSE, một bảng MAE) cho 3 backbone chính GRU-D, GraFITi, t-PatchGNN, theo kiểu Table D.3 trong `bảng và kết quả mẫu/`. 8 backbone còn lại đã có bản tóm tắt trong Table `severity_grid`.
- **2 bảng chi phí tính toán**, theo kiểu Table E.1 nhưng đã bỏ cột FLOPs.

Số liệu được sinh tự động từ `results/sweep` và `results/raw` bằng `python scripts/make_detail_tables.py`.

**Đổi hướng claim (2026-12-04):** bài giờ viết rằng drop càng nhiều thì OPERA thắng càng nhiều, không claim bền hơn nói chung. Upload đè 8 file trong `paper/overleaf_fix/sections/`: `abstract`, `01_introduction`, `04_method`, `05_setup`, `06_results`, `07_discussion`, `08_conclusion`, `A1_appendix`. Bản trước khi đổi ở `archive/old_paper/sections_before_reframe_2026-12-04/`.

---

## 0. Sửa lỗi compile timeout (build thử 2026-12-03 bằng Tectonic)

Project trên Overleaf đã khác bản `paper/` trên máy: có `06_results.tex`, `07_discussion.tex`, `08_conclusion.tex`, và dùng `[sigconf]` chứ không phải `nonacm`. Các file sửa trong **`paper/overleaf_fix/`** được làm dựa trên bản Overleaf:

| File upload đè | Thay đổi |
|---|---|
| `sigconf.tex` | Sửa lỗi `Option clash for package xcolor`. Thay `\usepackage[table]{xcolor}` (dòng 55) bằng `\PassOptionsToPackage{table}{xcolor}` đặt ngay trước `\documentclass`. |
| `sections/A1_appendix.tex` | Bật lại `\input{tables/detail_accuracy}` và `\input{tables/detail_cost}`. |
| `figures/` (5 file: `fig3_irregular`, `fig4_regular`, `fig5_classification`, `figA1_by_dataset`, `figA2_classification`), `sections/05_setup.tex` | Hình đường cong kiểu 2.3/2.4 của `analysis/03_tong_ket.ipynb` (`scripts/plot_paper_curves.py`); Table 1 chia theo task. |
| `sections/01_introduction.tex`, `02_related_work.tex`, `07_discussion.tex` | Sửa tham chiếu và trích dẫn hỏng. |
| `tables/severity_grid.tex` | Một bảng, hai loại backbone đặt cạnh nhau. Phải upload cùng `sections/A1_appendix.tex`. |
| `tables/severity_grid_cls.tex` | **Mới:** bảng tổng hợp classification, chia theo loại backbone (`scripts/make_classification_grid.py`). Phải upload cùng `sections/A1_appendix.tex`. |
| `sections/06_results.tex` | Bảng thân bài cập nhật theo đợt chạy mới (sinh bằng `scripts/update_main_tables.py`). |
| `tables/detail_accuracy.tex`, `tables/detail_cost.tex` | Không đổi, upload lại cho chắc. |
| `tables/detail_irregular.tex`, `tables/detail_regular.tex` | **Mới nhất:** Table 13–16 (bảng chi phí Table 17 đã bỏ, thay bằng đoạn văn ở mục 6.7 trong `sections/06_results.tex`). Thay cho `detail_accuracy.tex` và `detail_classification.tex` (xóa hai file này trên Overleaf). Phải upload cùng `sections/A1_appendix.tex`. Các mục bên dưới mô tả bảng cũ. |

Kết quả build trên máy (XeTeX):
- Khi chưa có bảng chi tiết: 17,5 giây, 18 trang.
- Khi có đủ 4 bảng (2 bảng sai số và 2 bảng chi phí): 17,4 giây, 22 trang, không có lỗi.

Các bảng mới không làm compile chậm đi đáng kể. Bản PDF build thử: `archive/old_paper/builds/OPERA_build_2026-12-03_tectonic.pdf`.

## 1. Các bước trên Overleaf

| # | Việc cần làm | File trên máy | Vị trí trên Overleaf |
|---|---|---|---|
| 1 | **Upload file mới** | `paper/tables/detail_accuracy.tex` | `tables/detail_accuracy.tex` |
| 2 | **Upload file mới** | `paper/tables/detail_cost.tex` | `tables/detail_cost.tex` |
| 3 | **Dán thêm** khối LaTeX ở mục 2 vào **cuối** file | `paper/sections/A1_appendix.tex` | `sections/A1_appendix.tex` |
| 4 | Recompile (pdfLaTeX, main document = `sigconf.tex`) | | |

Lưu ý:
- Hai file bảng phải nằm trong thư mục `tables/`, **cùng chỗ với `severity_grid.tex`**. Nếu đặt chỗ khác, `\input` sẽ không tìm thấy.
- Không cần thêm package nào. `\resizebox` dùng `graphicx`, còn `\toprule`/`\cmidrule` dùng `booktabs`, và `acmart` đã nạp sẵn cả hai.
- Nếu Overleaf đang dùng bản `A1_appendix.tex` mới nhất (bản 27/11 có `\input{tables/severity_grid}` ở cuối), chỉ cần dán thêm khối ở mục 2. Nếu không chắc, hãy dán đè **toàn bộ** nội dung `paper/sections/A1_appendix.tex`.

---

## 2. Khối LaTeX dán vào cuối `sections/A1_appendix.tex`

Dán ngay **sau** dòng `\input{tables/severity_grid}`:

```latex
\subsection{Per-condition errors}
\label{app:sev-detail}
Tables~\ref{tab:detail-mse} and~\ref{tab:detail-mae} give the raw test MSE and MAE behind
Figure~\ref{fig:curve} for its three backbones (GRU-D, GraFITi, t-PatchGNN): mean $\pm$ standard deviation over the
five paired seeds, for the clean process and for representative points of each severity ladder (random dropout
$0.1$, $0.3$, $0.5$, $0.7$; stride $2$ and $3$; variable dropout $0.3$ and $0.5$; and the composed process). The
other backbones are summarised in Table~\ref{tab:severity-grid}.

\clearpage
\input{tables/detail_accuracy}
\clearpage

\subsection{Computational cost}
\label{app:sev-cost}
Tables~\ref{tab:detail-cost-1} and~\ref{tab:detail-cost-2} report, for every cell, the clean MSE of both arms
together with parameter count, training time per epoch, inference latency and peak GPU memory. OPERA changes only
the training procedure, so the deployed model has the same parameters as the vanilla one; its training cost comes
from the additional observation views processed in each step.

\input{tables/detail_cost}
\clearpage
```

`\clearpage` là cần thiết. Có 4 bảng `[p]`, mỗi bảng chiếm nguyên một trang; nếu thiếu `\clearpage`, LaTeX dễ báo lỗi *Too many unprocessed floats*.

---

## 3. Nội dung các bảng

### 3.1 `detail_accuracy.tex`: sai số theo điều kiện (label `tab:detail-mse`, `tab:detail-mae`)

- **2 bảng:** một bảng MSE và một bảng MAE, mỗi bảng vừa một trang.
- **Hàng:** Setting (tên, horizon, hệ số lũy thừa 10) → Backbone (GRU-D, GraFITi, t-PatchGNN) → Vanilla / OPERA. Tổng cộng 8 setting × 3 backbone × 2 = 48 hàng.
- **Cột:**

  | Clean | Random dropout | Stride | Variable dropout | Composed |
  |---|---|---|---|---|
  | -- | 0.1, 0.3, 0.5\*, 0.7\* | 2, 3\* | 0.3\*, 0.5\* | stride 3 + group dropout 0.3\* |

  `*` = điều kiện nằm ngoài tập dùng để train OPERA (random dropout > 0.4, stride > 2, variable dropout > 0.2).
- **Ô:** `mean ± std` qua 5 seed paired. Giá trị tốt hơn trong cặp Vanilla/OPERA được **in đậm**.
- Cả 3 backbone đều có đủ 8 setting. Số liệu của tất cả 11 backbone vẫn nằm trong `results/aggregated/detail_accuracy.csv`.

### 3.2 `detail_cost.tex`: chi phí (label `tab:detail-cost-1`, `tab:detail-cost-2`)

- **Hàng:** Setting × Backbone, tổng cộng 74 ô, chia thành 2 bảng:
  - phần 1: Activity ×2, PhysioNet ×2
  - phần 2: USHCN, CGMacros, NOAA ISD, VitalDB
- **Cột:** MSE clean (Vanilla | OPERA), Params, Training time (s/epoch), Inference (ms/series), Peak GPU memory (MB). Mỗi cột chi phí đều chia Vanilla | OPERA.
- Params chỉ có một cột vì OPERA không đổi model triển khai, nên số tham số hai bên bằng nhau ở mọi ô.

---

## 4. Kiểm tra sau khi compile

- [ ] Các bảng accuracy nằm vừa khổ trang. Bảng có lệnh tự thu nhỏ khi rộng hơn `\textwidth`. Nếu sau khi thu nhỏ chữ quá nhỏ, có thể bớt cột (sửa `COLUMNS` trong script) hoặc bỏ MAE.
- [ ] Bảng chi phí phần 1 và phần 2, mỗi bảng vừa một trang.
- [ ] Các tham chiếu `tab:detail-mse`, `tab:detail-mae` và `tab:detail-cost-1/2` không hiện `??`. Nếu có, compile thêm một lần.

## 5. Vấn đề cần cân nhắc trước khi nộp

- **Thời gian train bị nhiễu.** Ở vài ô OPERA train nhanh hơn Vanilla, điều này vô lý vì OPERA phải chạy forward nhiều lần hơn. Ví dụ GRU-D trên PhysioNet 12→36: Vanilla 54 s/epoch, OPERA 25 s/epoch. Nhiều khả năng lúc đo GPU đang bị dùng chung. Nên đo lại thời gian trên một máy rảnh, hoặc ghi chú trong caption.
- **MSE clean của OPERA kém hơn Vanilla ở một số backbone dạng lưới đều.** Rõ nhất trên NOAA ISD: DLinear 8.57 → 12.2, TMix 8.56 → 11.75 (×10⁻⁴). Bảng chi phí hiển thị trực tiếp các số này.

## 6. Khi có kết quả mới

```bash
python scripts/make_detail_tables.py   # ghi lại paper/tables/detail_*.tex và results/aggregated/detail_*.csv
```

Sau đó chỉ cần upload đè 2 file `tables/detail_*.tex` lên Overleaf. `A1_appendix.tex` không phải sửa lại.
