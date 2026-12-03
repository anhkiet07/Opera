# OPERA: tổng quan paper đang viết

*Cập nhật 2026-11-30. Nguồn: `paper/sections/*.tex`, `results/benchmark_summary.csv`, `results/analysis_summary.txt`.
Đây là file tổng hợp duy nhất; các file kế hoạch/kiểm kê cũ (REPORTING_PLAN, STEP1_DATA_INVENTORY, OVERLEAF_UPDATE,
EXPERIMENT_SUMMARY) đã được gộp vào mục 5–6 và xoá.*
*Hình nằm ở `figures/overview/` (PNG từ `paper/figures/*.pdf`, cùng 2 biểu đồ tổng hợp sinh bằng
`python scripts/plot_overview.py`). Mở bằng Markdown preview (VS Code: `Ctrl+Shift+V`) để xem hình.*

**Tên làm việc:** OPERA, *Observation-Process Robust Representation Learning for Irregular Time Series*
**Định dạng:** ACM `sigconf` (`paper/sigconf.tex`), gồm 9 section và 1 appendix.

---

## 1. Paper nói về cái gì

Một chuỗi thời gian lấy mẫu không đều là kết quả của **hai** quá trình:

```
X (động lực thật)  --S (quá trình quan sát)-->  O (dữ liệu nhận được)  --f_θ-->  Y
```

`S` quyết định **khi nào** đo và đo **biến nào**. Hầu hết các phương pháp cho dữ liệu không đều (GRU-D, mTAND,
t-PatchGNN, QuITE, …) chỉ được huấn luyện và đánh giá dưới **một** `S` duy nhất, tức `S` mà benchmark tình cờ
mã hoá. Trong thực tế `S` thay đổi rất thường xuyên: bệnh viện khác thì lịch xét nghiệm khác, trạm thời tiết đổi
chính sách lấy mẫu, firmware của thiết bị đeo được cập nhật.

Paper gọi hiện tượng này là **observation-process shift**: `P(S)` thay đổi trong khi `P(X)` vẫn tương đương. Paper
đóng góp ba điều:

1. **Đo hiện tượng.** Đưa ra giao thức *re-observation*: chỉ quan sát lại *history* của tập test bằng một `S`
   khác nhưng hợp lệ, và giữ nguyên target. Kết quả cho thấy độ suy giảm trải từ vài % đến hơn một bậc độ lớn, và
   **không** do mật độ quan sát quyết định.
2. **Phương pháp.** Privileged Observation Self-Distillation (POSD) kết hợp với augmentation, gọi chung là **OPERA**.
3. **Biến thể OPERA++** thêm hard observation-process mining từ một pool khắc nghiệt hơn pool huấn luyện.

![Hình 2 của paper: cùng một history được quan sát qua 5 quá trình khác nhau](../../figures/overview/fig2_observation_shift.png)
*Hình 2 (paper): huyết áp tâm thu của một ca ICU PhysioNet qua 5 quá trình quan sát. Điểm đặc là quan sát đưa vào
mô hình, điểm rỗng là quan sát bị giữ lại. History thật không đổi, chỉ cách quan sát thay đổi.*

---

## 2. Abstract (diễn giải, theo `paper/sections/abstract.tex`)

> Chuỗi thời gian không đều không phải là tín hiệu mà là bản ghi của một quy trình đo. Các phương pháp gần như chỉ
> được đánh giá dưới quá trình quan sát của benchmark mà chúng được huấn luyện. Khi quan sát lại history của tập
> test qua các quá trình khác nhưng hợp lệ (target giữ nguyên), hiệu năng giảm từ **2% đến hơn một bậc độ lớn**
> trên 7 setting. Ở cùng mật độ, error vẫn chênh tới **3.8×** tuỳ vào *cái gì* bị bỏ đi. Paper đề xuất
> **privileged observation self-distillation**: teacher thấy một quan sát giàu hơn của *cùng* history, và cung cấp
> target ở mức task cho student. Kết hợp với observation-process augmentation thành **OPERA**; OPERA++ thêm mining.
> Augmentation đóng góp phần lớn độ bền (PhysioNet +107% → +14%, Activity +1793% → +25%) mà không mất độ chính xác
> in-distribution. Distillation thêm một lợi ích bổ sung khi task bị giới hạn bởi thông tin (USHCN cải thiện trên
> mọi điều kiện; P19 AUROC 82.1 → 85.6). Lúc inference chỉ cần student và một quan sát thưa.

⚠️ Abstract hiện vẫn ghi *"All numbers are single-seed and preliminary"* và có `\todo{finalise with five seeds}`.

---

## 3. Methodology

![Hình 1 của paper: khung OPERA](../../figures/overview/fig1_framework.png)
*Hình 1 (paper): student chỉ thấy view thưa; teacher thấy view giàu của cùng history và cung cấp target
(đường đứt). Mining thay một số view bằng view khó nhất. Khi deploy chỉ còn student.*

### 3.1 Bài toán (Section 3)
- Đầu vào là `O = {(t_k, x(t_k), m_k)}`, với mask `m_k ∈ {0,1}^N`. Quá trình quan sát `S` chỉ được phép **xoá**
  quan sát (`m ⊙ κ`), không bao giờ impute. Nhờ vậy mọi view đều là một sub-sample hợp lệ của cùng một bản ghi, và
  target vẫn được định nghĩa rõ.
- Quá trình quan sát có **3 chiều**, được hiện thực bằng 9 primitive:

| chiều | primitive |
|---|---|
| **density** (bao nhiêu) | RandomDropout(p), DensityControlledSampling(ρ) |
| **timing** (khi nào) | TemporalStride(k), BurstMissingness, LongGapMissingness, LocalTemporalMask |
| **variables** (biến nào) | VariableDropout(p), VariableGroupDropout(p), … |

### 3.2 POSD, phần cốt lõi (Section 4)
- **Teacher** `f_θT` thấy quan sát giàu `O_r = S_r(X)` (trong thí nghiệm là bản ghi gốc), sau đó bị **đóng băng**.
- **Student** `f_θ` thấy quan sát thưa `O_s = S_s(X)` của **cùng** history.
- `L_distill = ‖Ŷ_S − sg[Ŷ_T]‖²_Ω`, trong đó Ω chỉ lấy các entry có supervision.
- **Bất biến chống rò rỉ:** teacher và student chỉ khác nhau ở cách quan sát history; cùng prediction times và cùng
  supervision. Điều này được kiểm tra bằng assert cho mọi batch và có test riêng.
- Teacher chính là run **vanilla** của cùng (setting, backbone, seed), nên không tốn thêm lần train nào.

### 3.3 Observation-process augmentation
- Mỗi trajectory được quan sát qua `V = 2` quá trình lấy từ `P_mix`, và loss task là trung bình trên các view.
- `P_mix` cố ý để nhẹ: random dropout {0.1, 0.25, 0.4}, stride 2, burst {0.2, 0.3}, variable dropout 0.2, local mask 0.3.
- **Không** có loss consistency/representation-matching. Lý do là nó dễ gây collapse, và chỉ được giữ lại như một
  ablation.

### 3.4 Objective
```
L = L_task (trung bình V view) + λ_d · L_distill        λ_d = 1, V = 2, teacher frozen
```
Kiến trúc, số tham số và đường inference không thay đổi.

### 3.5 OPERA++ (mining)
- Rút K = 4 ứng viên từ pool 𝒫, lọc theo ràng buộc hợp lệ, chấm điểm dưới `no_grad`, rồi thay `⌈αV⌉` view bằng
  những ứng viên khó nhất (α = 0.5 sau 5 epoch warm-up).
- Điểm mấu chốt: **𝒫 phải khắc nghiệt hơn `P_mix`**. Nếu 𝒫 = `P_mix` thì mining chỉ là augmentation tốn gấp K lần,
  nên trường hợp này chỉ được báo cáo như một control.

### 3.6 Đánh giá (Section 5)
- **Đánh giá chính:** clean cùng 4 shift nằm ngoài pool huấn luyện:
  - density = dropout 0.7
  - timing = stride 3
  - variables = variable dropout 0.5
  - composed = stride 3 + variable-group dropout 0.3, là family chưa từng thấy khi train
- **Complete sweep:** 15 điều kiện shift, dùng cho phân tích matched-density và seen/unseen.
- **Metric:** masked MSE cho forecasting; AUROC/AUPRC cho phân loại nhị phân; accuracy/F1 cho PAM.
  Độ suy giảm được tính là `Δ₄ = mean((err_shift − err_clean) / err_clean)`, với `err = 1 − AUROC` khi phân loại.
- **Protocol:** chọn checkpoint chỉ theo clean validation. Seed của re-observation tách riêng, nên mọi arm được chấm
  trên input giống hệt nhau từng byte.

### 3.7 Dữ liệu và backbone
| benchmark | setting | backbone |
|---|---|---|
| **Main** (7 setting) | PhysioNet 24→24h, Activity, USHCN 1mo/12mo (forecast); P12, P19, PAM (classify) | iTransformer, PatchTST, TMix qua embedding QuITE |
| **Severity** (8 setting, forecast) | Activity 1000/2000 ms, PhysioNet 12/36h, USHCN 6mo, CGMacros, NOAA ISD, VitalDB | GRU-D, GraFITi, t-PatchGNN (natively irregular), 5 seed ghép cặp; appendix thêm 8 backbone (74 cell) |
| **Native shift** (chỉ có trong CSV) | P19 hospital A→B, eICU demo | iTransformer, PatchTST, TMix |

---

## 4. Kết quả tổng hợp đã chạy

### 4.1 Kết quả trong paper (main benchmark, phần lớn vẫn **single-seed**)

| setting | metric | vanilla clean | vanilla Δ | OPERA clean | OPERA Δ |
|---|---|---|---|---|---|
| Activity | MSE | 0.00263 | **+1793%** | 0.00286 | +25.2% |
| PhysioNet | MSE | 0.00549 | +107.1% | 0.00559 | +13.1% |
| PAM | acc | 88.01 | +79.6% | 87.27 | +44.8% |
| P12 | AUROC | 83.53 | +11.4% | 83.30 | +7.2% |
| P19 | AUROC | 82.13 | +9.9% | **85.59** | +8.4% |
| USHCN-12mo | MSE | 0.52020 | +3.7% | 0.51686 | +2.6% |
| USHCN-1mo | MSE | 0.53787 | +1.9% | 0.52107 | +1.5% |

Các phát hiện chính:
- **Mật độ không giải thích được độ suy giảm.** Ở cùng khoảng 50% quan sát bị xoá, error chênh 2.9× (PhysioNet,
  Activity) và 3.8× (PAM).
- **Loại mất mát gây hại phụ thuộc modality.** Dữ liệu lâm sàng bị ảnh hưởng nặng nhất khi mất biến; dữ liệu cảm
  biến cơ thể (Activity) bị ảnh hưởng nặng nhất khi giảm tần số lấy mẫu (stride).
- **Augmentation tạo ra phần lớn độ bền.** Trên PhysioNet, Δ giảm từ +107% xuống +14%, trong khi clean MSE gần như
  giữ nguyên (0.00549 → 0.00553). Cả 15 điều kiện shift đều được cải thiện.
- **Distillation cải thiện độ chính xác, không cải thiện độ bền.** Trên USHCN-1mo, clean MSE giảm 3.6% và mean
  shift giảm 3.2%, nhưng Δ không giảm. Trên PhysioNet thì không có tác dụng.
- **Mining chỉ có ích khi pool khắc nghiệt hơn pool huấn luyện.** Khi 𝒫 = `P_mix`, mining tương đương augmentation
  nhưng tốn gấp 2.7 lần thời gian. Với pool khắc nghiệt hơn, worst-case trên PhysioNet tốt nhất (0.00721), nhưng chỉ
  hơn OPERA 0.00006 MSE ở 1 seed.
- **Generalisation sang family chưa thấy.** Khoảng cách unseen − seen giảm từ 0.00285 xuống 0.00049 MSE khi có
  augmentation.

![Hình 4 của paper: seen vs unseen](../../figures/overview/fig4_unseen_generalization.png)
*Hình 4 (paper, PhysioNet, 1 seed): khoảng cách giữa family đã thấy và chưa thấy gần như biến mất khi có augmentation.*

![Hình 5 của paper: ablation](../../figures/overview/fig5_ablation.png)
*Hình 5 (paper, PhysioNet, 1 seed): độ suy giảm giảm khoảng một bậc trong khi clean error gần như giữ nguyên.*

### 4.2 Severity benchmark (**5 seed ghép cặp**, đã có trong Section 6.3)
Gộp 24 cell (setting × backbone), error so với clean của vanilla:

| điều kiện | vanilla | OPERA | OPERA giảm so với vanilla (min–max theo setting) |
|---|---|---|---|
| random dropout 0.7 | 1.57× | 1.25× | 12–26% |
| stride 3 | 1.18× | 1.11× | 3–8% |
| variable dropout 0.5 | **4.46×** | 1.83× | 13–**86%** (NOAA ISD 85.7%, VitalDB 80.4%) |

- Trên clean, hai arm chênh nhau trong khoảng −1.7% đến +1.6%.
- Phần OPERA khôi phục được **tăng theo mức độ shift**.
- Trên cả 74 cell của appendix, mức giảm trung bình trên các điều kiện unseen đều dương. Những cell mà OPERA làm
  giảm clean đều thuộc backbone regular-grid.

![Hình 3 của paper: error theo severity](../../paper/figures/fig3_severity_curve.png)
*Hình 3 (paper): hàng trên là error so với clean của vanilla (gộp 24 cell); hàng dưới là mức OPERA giảm so với
vanilla theo từng setting. Vùng tô là severity có trong training mixture.*

<details><summary>Hình phụ lục A1a/A1b: từng backbone</summary>

![A1a: backbone irregular](../../paper/figures/figA1a_severity_irregular.png)

![A1b: backbone regular-grid](../../paper/figures/figA1b_severity_regular.png)

</details>

### 4.3 Toàn bộ grid 5 seed trong `results/benchmark_summary.csv` (**chưa đưa vào paper**)
Bảng dưới là trung bình qua các backbone của từng setting, trên 4 điều kiện đánh giá chính (density, timing,
variables, composed). Cột "giảm" là mức OPERA giảm error so với vanilla ở cùng điều kiện. Cột "clean" là clean error
của OPERA so với vanilla, trong đó dương nghĩa là OPERA tệ hơn.

![Độ suy giảm vanilla so với OPERA theo setting](../../figures/overview/degradation_dumbbell.png)

![Mức giảm error dưới shift và cái giá trên clean](../../figures/overview/gain_vs_clean_cost.png)

Số liệu chi tiết của hai hình trên:

| setting | #bb | vanilla Δ | OPERA Δ | clean | giảm | OPERA thắng |
|---|---|---|---|---|---|---|
| noaa_isd_6h | 7 | +5002% | +667% | **+15.4%** | 65.9% | 7/7 |
| activity_1000ms | 7 | +1855% | +89% | +3.1% | 69.1% | 7/7 |
| activity_2000ms | 9 | +938% | +53% | +1.7% | 60.4% | 9/9 |
| vitaldb_15min | 7 | +879% | +95% | +0.2% | 51.4% | 7/7 |
| cgmacros_60min | 9 | +447% | +105% | +3.1% | 40.2% | 9/9 |
| activity_3000ms | 11 | +415% | +50% | +0.5% | 55.0% | 11/11 |
| physionet_12h | 9 | +262% | +96% | +2.5% | 33.5% | 9/9 |
| physionet_24h | 7 | +198% | +90% | +2.4% | 28.6% | 7/7 |
| PAM | 6 | +126% | +87% | −4.8% | 18.2% | 6/6 |
| physionet_36h | 10 | +121% | +58% | +1.4% | 22.6% | 10/10 |
| P19 | 6 | +33% | +21% | +3.2% | 5.7% | 5/6 |
| P12 | 6 | +18% | +14% | −4.9% | 7.9% | 6/6 |
| ushcn_6mo | 11 | +16% | +9% | +0.1% | 4.8% | 11/11 |
| ushcn_1mo | 7 | +13% | +10% | −1.6% | 4.6% | 7/7 |
| P19_hospB *(native shift)* | 3 | +11% | +5% | −0.2% | 4.8% | 2/3 |
| ushcn_12mo | 7 | +10% | +6% | +4.8% | **−1.3%** | 4/7 |
| eicu_demo *(native shift)* | 3 | +7% | +10% | +4.7% | **−8.1%** | 1/3 |

*Các con số là trung bình thô qua backbone, nên có thể bị kéo lệch bởi backbone yếu hoặc backbone bị collapse.
Một số cell mới có 3–4 seed.*

Kiểm định ghép cặp (`results/analysis_summary.txt`, 810 cell, backbone QuITE):
- Shifted error giảm có ý nghĩa: forecasting med −38.7% (130/135 run), classification med −7.0% (54/75), p < 0.001.
- **Clean cost tập trung ở classification.** Khi bỏ TMix, OPERA làm clean error *tăng* med +4.1% (34/50, p = 0.016).
  Forecasting thì clean error lại *giảm* med −2.3%.
- OPERA++ **theo nghĩa conditioning trên r = g(S)** (scalar/full) không khác biệt có ý nghĩa so với OPERA.

---

## 5. Việc còn tồn đọng / điểm cần chú ý

1. **Paper chưa phản ánh grid 5 seed.** Abstract, Table `tab:main`, `tab:components`, `tab:posd` và `tab:unseen`
   vẫn là số single-seed (`\prelim`). Section 5 vẫn mô tả 3 backbone, trong khi CSV đã có 11 backbone và 17 setting.
2. **Tên OPERA++ đang bị dùng cho hai thứ khác nhau.** Trong paper, OPERA++ là *harsh-pool mining*. Trong code và
   phân tích (commit `8f41383`), OPERA++ là *conditioning encoder trên r = g(S)*. Cần thống nhất trước khi nộp.
3. **Kết quả âm hoặc yếu cần được nêu trong limitations:**
   - eICU demo (native shift): OPERA tệ hơn vanilla.
   - USHCN-12mo: mức giảm −1.3%.
   - NOAA ISD: clean cost +15.4% (trung bình thô, có thể do backbone yếu).
   - Clean cost trên classification.
4. **Một số `\todo` chưa xử lý:** cite CGMacros, "five paired seeds" trong Section 5, abstract.
5. **Native-shift settings** (P19 hospital B, eICU) đã chạy nhưng chưa xuất hiện trong paper. Đây là bằng chứng có
   thể trả lời limitation "shift tổng hợp chứ không phải shift thật".
6. **Còn nhiều thay đổi chưa commit** (khoảng 1,250 file, phần lớn trong `results/raw`), cùng với severity sweep,
   `token_backbones.py` và hình fig3/figA1 mới.
7. **Đường cong severity chưa tách POSD khỏi augmentation.** Hình 3 chỉ so vanilla với OPERA đầy đủ. Có hai cách
   xử lý: (a) thêm đường augmentation-only vào hình, hoặc (b) nói rõ rằng hình chứng minh OPERA như một tổng thể,
   còn việc tách đóng góp của từng cơ chế nằm ở bảng ablation.

---

## 6. Trạng thái dữ liệu và Overleaf

**Hai bộ thí nghiệm:**
- **Bộ A** (setting trong bảng chính: physionet_24h, activity_3000ms, ushcn_1mo/12mo, P12, P19, PAM)
  - `results.json` đủ 5 seed, nhưng **phần lớn checkpoint `model.pt` đã bị xoá**. iTransformer, PatchTST và TMix
    chỉ còn checkpoint của 1 seed.
  - Hệ quả: muốn chạy severity sweep cho bộ A thì phải train lại. Hiện bộ A chỉ có 4 điều kiện protocol
    (rd 0.7, stride 3, vd 0.5, composed).
  - Classification chưa có đường cong severity nào.
- **Bộ B** (severity benchmark: activity h1000/h2000, cgmacros, noaa_isd, physionet h12/h36, ushcn_6mo, vitaldb)
  - Đủ thang severity: 20 điều kiện trong `results/sweep/`, khớp với replay ở mức `TOL = 1e-4`.
  - Còn vài lỗ hổng:
    - physionet_h36 × iTransformer mới có 2 seed, vì 3 run OPERA bị ngắt ngày 2026-11-21.
    - SegRNN mới có 3 seed ở 4 dataset.
    - VitalDB thiếu iTransformer, PatchTST và TMix.
    - CRU mới chạy ở 2 dataset.
  - Ở 5 cặp, error ở stride 4 thấp hơn stride 3, nên paper chỉ báo trục stride từ 1 đến 3.
- **Tiêu chí chọn backbone cho hình chính** (đặt trước, không dựa vào gain) nằm ở Appendix `app:sev-selection`:
  - baseline clean trong ×1.3 so với backbone tốt nhất
  - OPERA làm clean tăng không quá +5%
  - vanilla không sụp (dưới +5000%)

  Ba backbone đạt cả ba tiêu chí là GRU-D, GraFITi và t-PatchGNN.

**Overleaf:**
- Hướng dẫn copy–paste cũ (viết lúc 10:06 ngày 27/11) đã bị xoá. Lúc 10:44 cùng ngày `A1_appendix.tex` lại được
  sửa: hình phụ lục được tách thành `figA1a_severity_irregular.pdf` và `figA1b_severity_regular.pdf`.
- Nếu Overleaf đã được dán theo bản hướng dẫn cũ, cần:
  - dán lại toàn bộ `paper/sections/A1_appendix.tex`
  - upload `figA1a` và `figA1b`
  - xoá `figA1_severity_grid.pdf` và `fig3_robustness_curve.pdf` trên Overleaf
- Các `\todo` còn lại:
  - cite CGMacros, Warpformer, CRU, DLinear và SegRNN
  - mô tả preprocessing, splits và normalisation cho CGMacros, NOAA ISD và VitalDB (trong appendix)
