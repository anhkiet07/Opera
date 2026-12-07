# Cập nhật bảng chi tiết lên Overleaf

*Cập nhật 2026-12-04. Bản PDF mới nhất: `paper/OPERA_build_2026-12-04_22_pages.pdf`.*

Lần cập nhật này thêm vào phụ lục:
- **2 bảng sai số theo từng điều kiện** (một bảng MSE, một bảng MAE) cho 3 backbone chính GRU-D, GraFITi, t-PatchGNN, theo kiểu Table D.3 trong `bảng và kết quả mẫu/`. 8 backbone còn lại đã có bản tóm tắt trong Table `severity_grid`.
- **2 bảng chi phí tính toán**, theo kiểu Table E.1 nhưng đã bỏ cột FLOPs.

Số liệu được sinh tự động từ `results/sweep` và `results/raw` bằng `python scripts/make_detail_tables.py`.

**Đổi hướng claim (2026-12-04):** bài giờ viết rằng drop càng nhiều thì OPERA thắng càng nhiều, không claim bền hơn nói chung. Upload đè 8 file trong `paper/overleaf_fix/sections/`: `abstract`, `01_introduction`, `04_method`, `05_setup`, `06_results`, `07_discussion`, `08_conclusion`, `A1_appendix`. Bản trước khi đổi ở `archive/old_paper/sections_before_reframe_2026-12-04/`.

## A. Việc cần thêm vào paper (lập 2026-12-07)

*Theo bản `paper/OPERA_build_2026-12-03_21_pages.pdf`. Phần này chỉ liệt kê **việc cần thêm**, chưa sửa gì trong `paper/`. Mô tả từng phần của bài nằm ở [`PAPER_OVERVIEW.md`](PAPER_OVERVIEW.md). Làm từng phần một, xong thì đánh dấu `[x]`.*

> **Lưu ý:** các mục 0–5 bên dưới viết cho bản 22 trang (04/12). Ngày 07/12 `paper/` đã được lùi về bản 21 trang, nên `paper/overleaf_fix/` không còn khớp với phần "Đổi hướng claim" ở đầu file này.

### A.0 Quyết định cần có trước

Các mục dưới phụ thuộc vào những quyết định này.

- [ ] **Khung của bài:** "robustness / giảm độ nhạy" (bản 21 trang hiện tại) hay "OPERA dành cho dữ liệu bị drop" (bản 22 trang, ở `archive/old_paper/builds/`). Số liệu ủng hộ khung "drop".
- [ ] **OPERA++ (hard mining):** giữ hay bỏ. Nếu giữ phải thêm một mục ở §4. Nếu bỏ phải xóa ở §3.3, §6.6, §8.
- [ ] **Bản gốc để viết:** `paper/` trong repo hay bản Overleaf trong zip. Zip mới (15:34, 07/12) cũ hơn `paper/` và có `\ref{sec}` bị cụt ở mục 1.
- [ ] **Abstract:** có nêu số cụ thể (31/74, 65/74, 74/74) không, có thêm câu nhận hạn chế không.

### A.1 Việc của bạn thêm

*(Chỗ để bạn ghi những gì bạn muốn thêm. Điền vào đây, tôi sẽ xếp vào đúng mục bên dưới.)*

-

### A.2 Cần thêm theo từng phần

#### Abstract (`abstract.tex`)
- [ ] Câu kết nêu kết quả, thay `[PLACEHOLDER.]`. Có bản nháp tiếng Anh, chờ duyệt.

#### 1. Introduction (`01_introduction.tex`)
- [ ] Đóng góp thứ ba (Empirical study), thay `[PLACEHOLDER.]`. Nên đặt claim chính ở đây.
- [ ] Sửa kèm: caption Figure 1 thiếu "patient" ("one PhysioNet" thành "one PhysioNet patient").

#### 4. Method (`04_method.tex`)
- [ ] Danh sách kiểu drop dùng khi train ($P_{mix}$), lấy từ bảng ở 3.2 của overview.
- [ ] Nói classification distill bằng loss nào (theo code: MSE trên logits).
- [ ] Mô tả OPERA++, nếu giữ.
- [ ] Sửa kèm: Algorithm 1 cộng distillation loss qua các view, code lấy trung bình.

#### 5. Experiments (`05_setup.tex`), 6 TODO
- [ ] Tên các model irregular chuyên dụng.
- [ ] Số dataset `N` và số loại cảm biến `k`.
- [ ] Trích dẫn CGMacros.
- [ ] Bảng 4 điều kiện test và mức nặng (density 0.7, stride 3, variable 0.5, kết hợp stride 3 + variable-group 0.3), kèm mức nặng nhất khi train.
- [ ] Danh sách các nhánh thí nghiệm (arm list).

#### 6. Results (`06_results.tex`), 16 TODO
- [ ] **6.1:** bảng chính, câu tổng hợp kết quả, đoạn diễn giải. Thêm kết quả trên dữ liệu gốc cho PhysioNet, Activity và TMix vào Table 6–7.
- [ ] **6.1:** đoạn bàn về shift thật (Table 7: P19 bệnh viện khác, eICU), nói rõ chênh lệch nằm trong độ lệch chuẩn.
- [ ] **6.2 và 6.3:** bảng ablation 5 seed (vanilla, chỉ augmentation, OPERA đầy đủ). **Cần chạy thí nghiệm**, hiện mới có 1 seed.
- [ ] **6.4:** bảng kiểu drop chưa gặp. Cần tách "mức nặng hơn của kiểu đã train" khỏi "kiểu hoàn toàn mới".
- [ ] **6.5:** câu đếm số ô thắng theo mức dropout (31/74 → 65 → 74/74), sinh bằng `scripts/count_wins.py`.
- [ ] **6.6:** so sánh OPERA và OPERA++ cùng candidate pool, nếu giữ.
- [ ] **6.7:** đưa bảng chi phí (đang ở phụ lục) hoặc một câu tóm tắt lên thân bài, và câu khẳng định teacher chỉ dùng lúc train.

#### 7. Discussion (`07_discussion.tex`)
- [ ] Đoạn "khi nào nên dùng OPERA" (chỉ có trong bản 22 trang).
- [ ] Nhắc kết quả shift thật ở Table 7.

#### Phụ lục A (`A1_appendix.tex`), 6 TODO
- [ ] Trích dẫn cho CGMacros, Warpformer, CRU, DLinear, SegRNN.
- [ ] Mô tả tiền xử lý, chọn mẫu, chia tập và chuẩn hóa cho CGMacros, NOAA ISD, VitalDB.
- [ ] Sửa kèm A.3: bỏ điều kiện dùng kết quả OPERA khi chọn 3 backbone. Danh sách chọn ra không đổi.

### A.3 Thí nghiệm cần chạy thêm

Các mục không phải viết mà phải có số liệu mới.

- [ ] Ablation 5 seed: vanilla, chỉ augmentation, OPERA đầy đủ (6.2, 6.3).
- [ ] Đối chứng matched-density (cùng mật độ, khác cấu trúc), kể cả `local_mask:0.5` đang thiếu trong mọi kết quả (3.2, theo `BENCHMARK_PROTOCOL.md`).
- [ ] Kiểu drop chưa gặp thật sự, không đi kèm stride 3 (6.4).
- [ ] Độ giàu của view teacher (1x, 2x, 4x, dense) và chất lượng teacher, theo `THEORY_DRAFT.md` mục 6.
- [ ] Số patch ở history cố định, để tách ảnh hưởng của history khỏi `npatch`.

### A.4 Thứ tự đề xuất

1. Mục A.0, bốn quyết định.
2. Abstract.
3. Introduction.
4. Các mục còn lại theo thứ tự §4 → §5 → §6 → §7 → phụ lục.
5. Thí nghiệm ở A.3 chạy song song, vì §6.2–6.4 chờ chúng.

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
