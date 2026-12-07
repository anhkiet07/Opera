# Cập nhật lên Overleaf

*So sánh `paper/` trên máy với file zip Overleaf `paper/OPERA__Robust_Representation_Learning_for_Irregular_Time_Series_under_Observation_Process_Shift.zip` (kéo về 2026-12-07 15:34). Chỉ liệt kê những gì **khác** giữa hai bên. Chưa build lại: bản PDF tương ứng với nguồn trên máy là `paper/OPERA_build_2026-12-03_21_pages.pdf`.*

**Lấy file từ `paper/`, không lấy từ `paper/overleaf_fix/`.** Trong `overleaf_fix/`, bốn file `sigconf.tex`, `sections/04_method.tex`, `sections/08_conclusion.tex`, `sections/abstract.tex` khác với bản trong `paper/` và không còn dùng.

## 1. File đã thay đổi: upload đè (9 file)

| File | Thay đổi so với bản trong zip |
|---|---|
| `sigconf.tex` | Chuyển `\PassOptionsToPackage{table}{xcolor}` lên trước `\documentclass`, bỏ `\usepackage[table]{xcolor}` ở dưới. Ghi chú trong file nói đây là để tránh xung đột option của `xcolor`. Chưa kiểm tra bằng cách build. |
| `sections/01_introduction.tex` | Sửa `\ref{sec}` bị cụt (3 chỗ) thành `sec_family`, `sec_method`. Sửa khóa trích dẫn `rubin1976inference` → `rubin1976missing` và `ma2021learning` → `li2020missing`. Hai khóa mới có trong `refs.bib`, hai khóa cũ thì không. |
| `sections/02_related_work.tex` | Sửa một tham chiếu: `sec:related-distill` → `sec_distill`. |
| `sections/05_setup.tex` | Viết lại phần Severity benchmark: thêm 3 dataset classification (P12, P19, PAM), và đưa cả 5 backbone regular-grid lẫn 6 backbone irregular vào phần mô tả. Bảng `tab:sevsettings` đổi từ bảng 8 setting forecasting thành bảng theo task. Sửa các `\ref` sang `sec_family`, `sec_reobs`. |
| `sections/06_results.tex` | 16 chỗ: cập nhật số trong các bảng kết quả 6.1 (Table 2–9, các dòng có `\pm`, `\textbf` và dòng `mean`), và ở mục 6.5 "The gap grows with the severity of the shift" thay một hình (`fig3_severity_curve.pdf`) bằng ba hình `fig3_irregular.pdf`, `fig4_regular.pdf`, `fig5_classification.pdf`, thêm nhãn `fig:curve-regular`, `fig:curve-cls` và hai đoạn văn về backbone regular-grid và classification. |
| `sections/07_discussion.tex` | Đoạn Limitations: bỏ câu "Every number here is single-seed and preliminary" (dẫn `tab:components`, `tab:posd`, `tab:unseen`), thay bằng "các bảng là trung bình 5 seed ghép cặp". |
| `sections/A1_appendix.tex` | Thêm hai hình theo dataset (`figA1_by_dataset`, nhãn `fig:by-dataset`; `figA2_classification`, nhãn `fig:cls-by-dataset`), thêm bảng `severity_grid_cls`, thêm hai bảng sai số `detail_irregular` và `detail_regular`. Thay hình `figA1_severity_grid` và `detail_accuracy`. Đoạn chi phí dẫn `tab:cost`. Vài tham chiếu đổi từ `fig:curve` về `tab:severity`. |
| `tables/detail_cost.tex` | Bảng chi phí viết lại: một bảng `tab:cost` gồm hai nửa cạnh nhau (PhysioNet 12→36 h và P12) cho 8 backbone, thay cho `tab:detail-cost-1` và `tab:detail-cost-2`. |
| `tables/severity_grid.tex` | Bảng toàn bộ ô forecasting, nhóm theo loại backbone. |

## 2. File mới: thêm vào (13 file)

`tables/` (3 file):
- `detail_irregular.tex`
- `detail_regular.tex`
- `severity_grid_cls.tex`

`figures/` (5 file PDF, dùng trong LaTeX):
- `fig3_irregular.pdf`
- `fig4_regular.pdf`
- `fig5_classification.pdf`
- `figA1_by_dataset.pdf`
- `figA2_classification.pdf`

Bản `.png` cùng tên cũng có trong `paper/figures/` nhưng LaTeX không dùng, không cần upload.

## 3. File giống hệt: không cần upload

`abstract.tex`, `sections/03_problem.tex`, `sections/04_method.tex`, `sections/08_conclusion.tex`, `refs.bib`, `figures/fig1_framework.pdf`, `figures/fig2_observation_shift.pdf`.

## 4. File chỉ có trên Overleaf: không còn dùng, có thể xóa

Nguồn trên máy không tham chiếu các file này nữa:
- `tables/detail_accuracy.tex`
- `figures/fig3_robustness_curve.pdf`
- `figures/fig3_severity_curve.pdf`
- `figures/fig4_unseen_generalization.pdf`
- `figures/fig5_ablation.pdf`
- `figures/figA1_severity_grid.pdf`

Để lại cũng không gây lỗi.

## 5. Các bước

1. Trên Overleaf, mở project, bấm **Upload**.
2. Kéo thả 9 file ở mục 1 và 13 file ở mục 2, giữ đúng thư mục (`sections/`, `tables/`, `figures/`). File trùng tên thì chọn **Replace**.
3. Recompile `sigconf.tex` như bình thường.
4. Kiểm tra sau khi compile:
   - Không còn cảnh báo `Reference ... undefined` hay `Citation ... undefined`. Hai khóa trích dẫn và các nhãn `sec_*` ở mục 1 là chỗ đã sửa.
   - Phụ lục có đủ `severity_grid`, `severity_grid_cls`, `detail_irregular`, `detail_regular`, `detail_cost`.
   - Số trang gần với bản 21 trang trên máy. Nếu compile bị timeout, hai file nặng nhất là `06_results.tex` và `tables/detail_regular.tex`.
5. Nếu `xcolor` báo `option clash`, kiểm tra lại thay đổi ở `sigconf.tex`.
