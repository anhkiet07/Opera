# Paper OPERA

Đây là bản hiện hành: bản xuất từ Overleaf ngày 2026-12-03 cộng các sửa đổi trong `overleaf_fix/`.

- `sigconf.tex`, `sections/`, `tables/`, `figures/`, `refs.bib`: mã nguồn đầy đủ, compile `sigconf.tex`.
- `overleaf_fix/`: chỉ các file khác với bản Overleaf ngày 2026-12-03, để upload đè. Xem `../OVERLEAF_UPDATE.md`.
- `OPERA_build_2026-12-04_22_pages.pdf`: bản PDF mới nhất.

| Sinh lại | Lệnh (chạy ở thư mục gốc) |
|---|---|
| Hình 3–7 | `python scripts/plot_paper_curves.py` |
| Bảng chi tiết, chi phí, classification | `python scripts/make_detail_tables.py` |
| `tables/severity_grid.tex` | `python scripts/make_appendix_severity.py` |
| `tables/severity_grid_cls.tex` | `python scripts/make_classification_grid.py` |
| Bảng thân bài | `python scripts/update_main_tables.py IN.tex OUT.tex` |

Sau khi sinh lại, copy file tương ứng sang `overleaf_fix/`. Bản cũ nằm ở `../archive/old_paper/`.
