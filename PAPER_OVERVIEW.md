# OPERA: đi qua từng phần của bài

*Theo bản `paper/OPERA_build_2026-12-03_21_pages.pdf` (commit `1c8cf1d`). Số liệu lấy từ các bảng trong bài, trừ chỗ ghi nguồn khác. Bản 22 trang ngày 04/12 (commit `23bac98`, khung "drop") đã được lùi lại; PDF của nó nằm ở `archive/old_paper/builds/OPERA_build_2026-12-04_22_pages.pdf`.*

File này đi theo đúng thứ tự của bài. Mỗi đoạn được tóm tắt nội dung, kèm claim chính nếu có. Cuối mỗi phần là những chỗ cần sửa.

| Phần | Nội dung | Tình trạng |
|---|---|---|
| [Abstract](#abstract) | Tóm tắt | Câu kết còn placeholder |
| [1. Introduction](#1-introduction) | Vấn đề, ý tưởng, đóng góp | Gần xong, còn 1 placeholder |
| [2. Related Work](#2-related-work) | Khác gì các bài trước | Gần xong |
| [3. Observation-Process Shift](#3-observation-process-shift) | Định nghĩa bài toán | Gần xong, có lỗi nhỏ |
| [4. The OPERA Framework](#4-the-opera-framework) | Phương pháp | Gần xong, thiếu OPERA++ |
| [5. Experiments](#5-experiments) | Thiết lập thí nghiệm | Còn 6 TODO |
| [6. Results](#6-results) | Kết quả | Còn 16 TODO, 4 mục chưa có kết quả |
| [7. Discussion](#7-discussion-and-limitations) | Diễn giải, hạn chế | Dùng số của bản nháp cũ, có chỗ mâu thuẫn với bảng |
| [8. Conclusion](#8-conclusion) | Kết luận | Cần cập nhật |
| [Phụ lục A](#phụ-lục-a) | Chi tiết, toàn bộ kết quả, bảng chi phí | Thiếu trích dẫn, phần tiền xử lý |
| [Tổng hợp claim](#tổng-hợp-claim) | Claim nào đã đủ bằng chứng | |
| [Việc cần làm](#việc-cần-làm) | Xếp theo ưu tiên | |

**Claim trong bản 21 trang:** OPERA "giảm độ nhạy với observation-process shift" và "giữ hiệu năng tương đương trên dữ liệu gốc" (mục 6.1).

**Số liệu thực tế** (chạy `python scripts/count_wins.py`) cho thấy một câu chuyện khác, và là câu chuyện bản 22 trang đã viết: OPERA không hơn vanilla trên dữ liệu gốc, thường còn thua ở forecasting, nhưng drop càng nhiều thì OPERA thắng càng nhiều. **Bản 21 trang chưa nói điều này ở đâu cả**; bảng dưới chỉ có trong code và trong bản đã lùi:

| Random dropout | Clean | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Forecasting: số ô OPERA thắng (trên 74) | 31 | 65 | 66 | 70 | 71 | 72 | 73 | **74** |
| Classification: số ô OPERA thắng (trên 24) | 18 | 19 | 19 | 20 | 20 | 21 | 22 | **23** |
| Forecasting irregular: MSE thấp hơn vanilla | 0.8% | 4.8% | 8.5% | 11.7% | 14.3% | 17.4% | 21.1% | **24.9%** |
| Forecasting regular-grid: MSE thấp hơn vanilla | **−6.5%** | 61.5% | 71.4% | 76.3% | 79.2% | 81.1% | 81.7% | 80.4% |

Số âm là OPERA thua. Ở regular-grid, mức thắng tăng nhanh rồi chững lại quanh 80% từ dropout 0.5.

**Từ dùng trong file này**

| Từ | Nghĩa |
|---|---|
| Vanilla | Backbone train bình thường, không có OPERA |
| Clean | Test trên dữ liệu gốc, không xóa thêm gì |
| Shift | Test trên dữ liệu đã bị xóa bớt, target giữ nguyên |
| Ô | Một cặp dataset (kèm horizon) × backbone |
| Irregular | Backbone thiết kế riêng cho dữ liệu đo không đều: GRU-D, GraFITi, t-PatchGNN, mTAND, Warpformer, CRU |
| Regular-grid | Backbone thông thường, đọc dữ liệu qua embedding QuITE: iTransformer, PatchTST, TMix, DLinear, SegRNN |

---

## Abstract

Dữ liệu irregular time series phản ánh cả hệ thống lẫn cách hệ thống được đo, nhưng model hầu như chỉ được đánh giá trên đúng cách đo của benchmark dùng để train, nên độ bền khi cách đo đổi gần như chưa được đo. Bài giới thiệu OPERA, một cách train cho robustness với observation-process shift: cho model học trên nhiều cách đo khác nhau, và dùng một teacher thấy bản ghi giàu hơn của cùng history để dạy student. Kiến trúc, số tham số và inference giữ nguyên, teacher bị bỏ sau khi train. Câu kết, chỗ lẽ ra nêu kết quả, vẫn là `[PLACEHOLDER.]`.

**Claim:** hai cơ chế chỉ tác động vào cách đo, không đụng tới model. Abstract chưa có con số nào và chưa nêu claim về kết quả.

**Cần sửa:** thay placeholder cuối bằng kết quả. Nếu chọn khung "drop" của bản 22 trang thì có sẵn câu: OPERA thua vanilla ở 43/74 ô forecasting trên dữ liệu gốc, nhưng thắng 65 ô ở dropout 0.1 và cả 74 ô ở 0.7.

---

## 1. Introduction

### Đoạn 1: dữ liệu đến từ hai quá trình

Cơ thể bệnh nhân thay đổi liên tục, nhưng dữ liệu chỉ có khi bác sĩ yêu cầu xét nghiệm. Vì vậy dữ liệu luôn là kết quả của hai thứ: diễn biến thật và cách đo. Cả bài xây trên sự tách đôi này.

### Đoạn 2: các model hiện có

Đã có nhiều loại model cho dữ liệu đo không đều, nhưng tất cả thường được train và test trên cùng một cách đo. Chúng có thể quen với kiểu thiếu dữ liệu lúc train mà vẫn kém đi khi cách đo thay đổi lúc deploy.

### Đoạn 3: observation-process shift

Lý thuyết missing data thường giả định cơ chế thiếu dữ liệu không đổi. Bài xét trường hợp cơ chế đó thay đổi, còn diễn biến thật và target giữ nguyên, ví dụ khi bệnh viện đổi lịch đo. Cách chia train/test thông thường không phát hiện được vấn đề này, vì cả hai tập có cùng cách đo.

**Claim:** đây là một loại distribution shift riêng và đang bị bỏ qua.

### Đoạn 4 và Figure 1: thiệt hại phụ thuộc vào *cái gì* bị mất

Bài lấy cùng một bệnh nhân, xóa bớt dữ liệu theo nhiều kiểu, giữ nguyên target, rồi so lỗi. Lỗi tăng nhiều hay ít tùy vào phần nào bị mất, không chỉ mất bao nhiêu.

![Figure 1](figures/overview/pdf_figure_1.png)

| | Cách đo | MSE của channel huyết áp |
|---|---|---:|
| (a) | Bản ghi gốc, 45 điểm đo | 0.0048 |
| (b) | Xóa ngẫu nhiên 70% | 0.0194 |
| (c) | Giữ 1 trong mỗi 3 điểm, còn 15 điểm | 0.0135 |
| (d) | Bỏ một nửa số biến, gồm cả channel này | **0.0368** |
| (e) | Như (c), cộng thêm bỏ các nhóm biến khác | 0.0250 |

(c) và (e) đều còn đúng 15 điểm ở channel này, nhưng lỗi ở (e) cao gấp 1.85 lần. Lý do là (e) còn mất dữ liệu ở các channel khác, vốn giúp dự đoán channel này.

**Claim:** không thể mô tả mức thiệt hại chỉ bằng "thiếu bao nhiêu phần trăm".

**Bằng chứng:** mới là một channel của một bệnh nhân. Bài còn viết rằng các cách đo xóa *cùng một lượng dữ liệu* cho lỗi rất khác nhau, nhưng chưa có thí nghiệm nào giữ lượng dữ liệu bằng nhau để so.

### Đoạn 5: ý tưởng của OPERA

Bài hỏi: nếu cách đo có thể đổi lúc deploy, có làm model robust được bằng cách cho nó thấy nhiều cách đo khác nhau lúc train không? OPERA trả lời bằng hai cơ chế, giải thích như hai pha. Pha 1 (augmentation) tạo ra nhiều bản bị drop của mỗi history. Nhưng học thẳng từ dữ liệu bị thưa sang nhãn cứng dễ bị overfit vào tương quan giả trong kiểu thiếu dữ liệu, nên pha 2 (distillation) đóng vai regularizer: teacher thấy bản đầy đủ, student thấy các bản thưa, student học khớp dự đoán của teacher ngoài nhãn thật. Teacher "lọc tín hiệu", truyền cái gì thật sự dự đoán được. Bản đầy đủ và teacher chỉ dùng lúc train.

**Claim:** hai cơ chế bổ sung cho nhau, và student học được biểu diễn "bền hơn" vì không còn nhớ nhiễu của dữ liệu thưa. Bài chưa có ablation cho cả hai ([xem 6.2 và 6.3](#62-và-63-từng-thành-phần-đóng-góp-gì-trống)). Mục tiêu được phát biểu là *robustness* nói chung, không giới hạn ở trường hợp dữ liệu bị drop.

### Đoạn 6: đóng góp

Bài nêu ba đóng góp: định nghĩa observation-process shift kèm cách đánh giá, phương pháp OPERA, và một nghiên cứu thực nghiệm. **Đóng góp thứ ba chỉ là `[PLACEHOLDER.]`**, và đóng góp thứ nhất hứa đánh giá cả trên kiểu drop chưa gặp, nhưng mục 6.4 đang trống.

**Cần sửa ở Introduction:**
- Điền đóng góp thứ ba. Đây là chỗ nên đặt claim chính, ví dụ số ô thắng theo mức dropout.
- Đoạn 5 gọi hai cơ chế là "Phase 1" và "Phase 2", nghe như train hai giai đoạn. Thực tế student học cả hai cùng lúc bằng một loss.
- Câu "student học biểu diễn bền hơn" và "teacher lọc tương quan giả" chưa có bằng chứng.
- Caption Figure 1 thiếu chữ: "one PhysioNet" cần thành "one PhysioNet patient".

---

## 2. Related Work

### 2.1 Model cho irregular time series

Các model hiện có khác nhau ở cách biểu diễn dữ liệu đo không đều: nội suy, ODE, attention, graph, biến thành ảnh, hoặc query embedding. Điểm chung là train và test trên cùng một cách đo. OPERA không thêm encoder mới mà thay đổi dữ liệu model thấy khi train, nên dùng được với mọi encoder này.

### 2.2 Đánh giá khi thiếu dữ liệu

Các bài trước kiểm tra độ bền bằng cách ẩn một số sensor hoặc tăng tỷ lệ thiếu, và chỉ làm lúc test. Một số code công khai còn chỉ gán giá trị về 0 mà giữ nguyên mask, nên model tưởng biến đó vẫn được đo. Bài này xóa hẳn dữ liệu, chia cách đo thành ba chiều (mật độ, thời điểm, biến) và dùng cả lúc train. Đây là lập luận mạnh nhất của Related Work, nên cần chuẩn bị ví dụ code cụ thể phòng khi reviewer hỏi.

### 2.3 Distribution shift và robust training

Việc có đo hay không cũng mang thông tin, và model tận dụng thông tin này sẽ dễ hỏng khi cách đo đổi. Domain adaptation xử lý được một phần nhưng cần dữ liệu ở nơi deploy, còn OPERA thì không. Bài gần nhất là ATENet, che thời điểm ngẫu nhiên và ép representation giống nhau. OPERA dùng các cách đo có thể xảy ra thật và chỉ ràng buộc prediction.

### 2.4 Distillation và thông tin đặc quyền

Distillation thường dùng teacher lớn hơn hoặc có thêm feature. Teacher của OPERA có cùng kiến trúc với student, chỉ được thấy nhiều dữ liệu hơn của cùng một history, nên không cần thêm nhãn, sensor hay dataset. Các phương pháp như Mean Teacher hay FixMatch cũng dùng hai bản dữ liệu khác nhau, nhưng để tận dụng dữ liệu không nhãn, không phải để chống thay đổi cách đo.

**Cần sửa ở Related Work:**
- 2.3 nhắc "Opera++" lần đầu mà chưa giải thích nó là gì.
- 2.1 thiếu dấu cách trước "Graph-based". 2.2 trích dẫn Raindrop hai lần trong một câu.
- Tên viết lẫn lộn giữa "Opera" và "OPERA". Nên thống nhất trong toàn bài.

---

## 3. Observation-Process Shift

### 3.1 Định nghĩa bài toán

Model không bao giờ thấy trực tiếp diễn biến thật, chỉ thấy phần được đo. Giữa train và deploy, diễn biến thật hoặc cách đo đều có thể thay đổi. Bài giữ diễn biến thật cố định và chỉ xét trường hợp cách đo thay đổi.

```text
X (diễn biến thật) --S (cách đo)--> O (dữ liệu thu được) --model--> Ŷ (dự đoán)
```

**Claim:** train và test lấy từ cùng một cách đo thì không thể phát hiện loại shift này.

### 3.2 Ba chiều của cách đo

Cách đo có ba chiều: **mật độ** (giữ bao nhiêu), **thời điểm** (giữ lúc nào) và **biến** (còn biến nào). Mỗi chiều có vài kiểu drop. Mọi kiểu drop chỉ xóa dữ liệu, không thêm và không điền giá trị giả.

Cột train và test là mức dùng trong thí nghiệm, theo `src/observation/generator.py` và `scripts/severity_sweep.py`. Bài hiện không có bảng này.

| Chiều | Kiểu drop | Xóa như thế nào | Train | Test |
|---|---|---|---|---|
| Mật độ | RandomDropout | Từng điểm đo, ngẫu nhiên | 0.1, 0.25, 0.4 | 0.1–0.7 |
| | DensityControlledSampling | Giữ đúng một tỷ lệ ở mỗi biến | – | – |
| Thời điểm | TemporalStride | Giữ 1 trong mỗi $k$ điểm | 2 | 2, 3, 4 |
| | BurstMissingness | Vài khoảng thời gian, trên mọi biến | 0.2, 0.3 | – |
| | LongGapMissingness | Một khoảng dài, trên mọi biến | – | – |
| | LocalTemporalMask | Một đoạn riêng ở mỗi biến | 0.3 | – |
| Biến | VariableDropout | Cả biến | 0.2 | 0.2–0.5 |
| | VariableGroupDropout | Cả nhóm biến liền kề | – | 0.1–0.5, luôn đi cùng stride 3 |

Ví dụ và hình của từng kiểu nằm ở [bản overview cũ](archive/old_paper/PAPER_OVERVIEW_2026-11-30.md#3-các-kiểu-drop-dữ-liệu).

**Claim 1:** một con số "tỷ lệ thiếu" không đủ để mô tả cách đo.

**Claim 2 (đoạn "Non-separability"):** không thể xét từng biến riêng lẻ. Hai cách đo giữ nguyên dữ liệu của biến A vẫn có thể cho lỗi khác nhau ở A, nếu chúng xóa khác nhau ở các biến khác. Bằng chứng là (c) và (e) trong Figure 1.

### 3.3 Cách đánh giá

Lấy history của tập test, xóa bớt theo một kiểu drop, và giữ nguyên thời điểm cần dự đoán và target. Mọi model nhận đúng cùng một bản dữ liệu đã xóa.

**Claim:** vì target không đổi, lỗi tăng thêm là do cách đo, không phải do bài toán khác đi.

Phần sau đặt giới hạn để OPERA++ không xóa gần hết dữ liệu: giữ ít nhất 15% mật độ và 30% số biến, khoảng trống dài nhất 60% history, và ít nhất 4 điểm đo mỗi sample.

**Cần sửa ở mục 3:**
- Bài ghi "nine primitives" nhưng chỉ liệt kê 8. Mục 7 lặp lại lỗi này.
- DensityControlledSampling và LongGapMissingness được giới thiệu nhưng không có trong kết quả nào.
- Vector mô tả $r\in\mathbb{R}^8$ ở cuối 3.3 không được dùng ở đâu trong bài.
- Công thức giới hạn chỉ ghi 2 điều kiện, trong khi phần chữ nêu 4.
- 3.1 lặp từ: "deployment deployment systems".

---

## 4. The OPERA Framework

![Figure 2](figures/overview/pdf_figure_2.png)

**Cách train, tóm tắt:**
1. Train teacher trên dữ liệu đầy đủ, rồi đóng băng. Teacher chính là checkpoint vanilla, nên không phải train thêm.
2. Với mỗi history, tạo 2 bản bị drop theo các kiểu ở cột "Train" của bảng 3.2.
3. Student dự đoán từ từng bản bị drop. Teacher dự đoán từ bản đầy đủ.
4. Student học từ cả nhãn thật lẫn dự đoán của teacher.
5. Khi deploy, bỏ teacher và chỉ dùng student.

### Đoạn mở đầu

OPERA chỉ can thiệp vào cách đo, không sửa model. Distillation là "theoretical core", còn augmentation là phần hỗ trợ.

**Nhận xét:** số sơ bộ trên PhysioNet cho thấy điều ngược lại, gần như toàn bộ cải thiện đến từ augmentation. Nên chờ ablation rồi mới quyết định phần nào là chính.

### 4.1 Hai cách nhìn cùng một history

Khi deploy, model chỉ có dữ liệu thưa. Khi train, ta còn có bản đầy đủ của cùng history đó.

**Claim:** bản đầy đủ là thông tin đặc quyền, chỉ có lúc train, và dùng được để dạy student.

### 4.2 Distillation

Teacher được train trên dữ liệu đầy đủ rồi đóng băng. Student chỉ thấy dữ liệu thưa và phải dự đoán gần với teacher, ở những điểm có nhãn thật. Hai bên có cùng kiến trúc và cùng history, teacher chỉ hơn ở chỗ thấy nhiều dữ liệu hơn. Teacher không thấy tương lai hay nhãn mà student không có, nên không có leakage. Khi deploy thì bỏ teacher.

**Claim:** điểm mới là nguồn của tín hiệu dạy: cùng một history, đo theo cách khác. Bài cũng claim rằng teacher lọc bớt tương quan giả trong dữ liệu thưa, nhưng **chưa có bằng chứng**.

### 4.3 Augmentation

Mỗi history được xóa theo $V$ kiểu khác nhau, và model phải dự đoán đúng trên mọi bản. Nhãn giữ nguyên.

**Claim:** chỉ cần prediction đúng, không ép representation giống nhau, vì ép như vậy dễ làm representation sụp về một điểm. Đây là lý do thiết kế; bài không có thí nghiệm so sánh.

### 4.4 Loss đầy đủ

$$\mathcal{L}=\mathcal{L}_{task}+\lambda_d\,\mathcal{L}_{distill},\qquad \lambda_d=1,\; V=2$$

**Ví dụ (tự tạo)** với $Y=[1.0,\,2.0]$ và dự đoán của teacher $[1.1,\,1.8]$:

| | Dự đoán của student | So với nhãn thật | So với teacher |
|---|---|---:|---:|
| Bản drop 1 | $[0.8,\,2.4]$ | 0.100 | 0.225 |
| Bản drop 2 | $[1.3,\,1.5]$ | 0.170 | 0.065 |
| **Trung bình** | | **0.135** | **0.145** |

Tổng loss là $0.135+0.145=0.280$.

**Cần sửa ở mục 4:**
- **OPERA++ không được mô tả ở đây**, dù mục 3, 5, 6 và 8 đều nhắc tới nó hoặc hard mining. Nếu giữ OPERA++, phải thêm một mục. Nếu bỏ, phải xóa ở các mục kia.
- Bài không liệt kê các kiểu drop dùng khi train ($P_{mix}$). Có thể lấy từ bảng ở 3.2.
- Algorithm 1 **cộng** distillation loss qua các bản drop, còn code lấy **trung bình**. Sửa Algorithm 1 theo code.
- Câu "$\lambda_d=0$, $V=1$ trở về cách train thông thường" chưa đúng. Khi đó model vẫn học trên dữ liệu bị drop, vì $P_{mix}$ không có bản gốc.
- Bài chưa nói classification dùng loss nào để distill. Theo code là MSE trên logits.

---

## 5. Experiments

### Đoạn mở đầu và hai trục

Claim của bài là về cách đo, nên phải đúng trên nhiều kiến trúc và nhiều task. Vì vậy bài chạy cả backbone regular-grid lẫn irregular, trên cả forecasting lẫn classification, với cùng một cách đánh giá. Nếu OPERA giúp ở mọi trường hợp thì tác dụng không đến từ một kiến trúc hay một task cụ thể.

### 5.1 Severity benchmark

Tăng dần mức drop để xem lỗi tăng thế nào, thay vì chỉ test ở một mức. Table 1 liệt kê dataset:

| Task | Dataset |
|---|---|
| Forecasting (8 setting) | Activity ×2, PhysioNet ×2, USHCN, CGMacros (đường huyết), NOAA ISD (thời tiết), VitalDB (phẫu thuật) |
| Classification (3 dataset) | P12 (tử vong), P19 (sepsis), PAM (hoạt động) |

**Claim:** Table 10 lấy trung bình GRU-D, GraFITi và t-PatchGNN. Ba backbone này được chọn theo chất lượng baseline, không theo mức OPERA cải thiện. ([A.3 cho thấy câu này chưa chính xác](#a3-cách-chọn-3-backbone-cho-table-10).)

### 5.2 Cách test

Mọi model được test trên đúng cùng dữ liệu đã xóa. Teacher là checkpoint vanilla của chính ô đó. Bốn điều kiện test còn để TODO; đây là giá trị theo code:

| Chiều | Điều kiện test | Mức nặng nhất khi train |
|---|---|---|
| Mật độ | Random dropout 0.7 | 0.4 |
| Thời điểm | Stride 3 | 2 |
| Biến | Variable dropout 0.5 | 0.2 |
| Kết hợp | Stride 3 + variable-group dropout 0.3 | Không có kiểu drop nhóm biến |

**Claim:** cả bốn điều kiện đều nặng hơn lúc train, nên không điều kiện nào được train trước.

### 5.3 Metric

Forecasting dùng MSE và MAE; P12 và P19 dùng AUROC và AUPRC; PAM dùng accuracy và macro F1. Bài thêm $\Delta$, cho biết lỗi tăng bao nhiêu so với chính model đó trên dữ liệu gốc. Bài cũng cảnh báo rằng $\Delta$ có thể đẹp chỉ vì model vốn đã kém, nên phải đọc kèm lỗi tuyệt đối.

**Cần sửa ở mục 5:**
- 6 TODO: tên model irregular, số dataset, số loại dữ liệu, 4 điều kiện test, danh sách các cách train, và trích dẫn CGMacros.
- 5.1 ghi stride $\{2,3\}$, trong khi kết quả dùng tới stride 4.
- 5.1 nói nửa đầu mỗi thang drop nằm trong mức train. Với variable dropout thì không đúng: chỉ mức 0.2 trong bốn mức nằm trong mức train.
- Phần mở đầu nói chạy 3 backbone regular-grid, còn 5.1 nói 5. Cần nói rõ phần nào dùng bao nhiêu.

---

## 6. Results

| Mục | Claim trong tiêu đề | Tình trạng |
|---|---|---|
| 6.1 | OPERA giảm độ nhạy với shift (tiêu đề trong bài) | Có 8 bảng, nhưng phần chữ chỉ có 1 đoạn chung chung và 3 TODO |
| 6.2 | Từng thành phần đóng góp gì | Trống |
| 6.3 | Teacher giúp thêm ngoài augmentation | Trống |
| 6.4 | Tổng quát sang kiểu drop chưa gặp | Trống |
| 6.5 | Khoảng cách tăng theo mức drop | **Viết xong**, nhưng claim và phần mở đầu chưa có số ô thắng |
| 6.6 | OPERA++ (hard mining) | Trống |
| 6.7 | Robustness không cần thêm tính toán lúc inference | Trống ở thân bài; bảng chi phí nằm ở phụ lục |
| 6.8 | Tổng kết | Trống, không bắt buộc |

### 6.1 OPERA giảm độ nhạy với shift

Phần chữ chỉ có một đoạn "Main result": *OPERA consistently reduces the performance degradation caused by observation-process shift while maintaining comparable performance under the original observation process*. Vế sau **không khớp với bảng**: trên dữ liệu gốc OPERA chỉ có MSE thấp hơn ở 3/12 ô forecasting (Table 6, 8), còn ở classification thắng 12/15 ô với khoảng cách nhỏ. Table 2–5 là kết quả khi shift, trung bình trên 4 điều kiện, và cho thấy OPERA thắng nhiều nhất ở Activity, ít nhất ở USHCN. Table 6–9 là kết quả trên dữ liệu gốc.

**Table 2: forecasting, regular-grid, khi shift.** MSE giảm bao nhiêu khi dùng OPERA. Tốt hơn ở 26/27 ô:

| Dataset | Horizon | iTransformer | PatchTST | TimeMixer |
|---|---|---:|---:|---:|
| PhysioNet | 12→36 h | 41% | 32% | 35% |
| | 24→24 h | 65% | 31% | 38% |
| | 36→12 h | 71% | 42% | 46% |
| Activity | 1000→3000 ms | 80% | 80% | 81% |
| | 2000→2000 ms | 91% | 90% | 92% |
| | 3000→1000 ms | 93% | 87% | 94% |
| USHCN | 24→1 tháng | 5% | 4% | 7% |
| | 24→6 tháng | 1% | 2% | 4% |
| | 24→12 tháng | 3% | 3% | **−14%** |

**Table 3: classification, regular-grid, khi shift.** Vanilla → OPERA, cao hơn là tốt hơn. Tốt hơn ở 8/9 ô:

| Dataset | Metric | iTransformer | PatchTST | TimeMixer |
|---|---|---|---|---|
| P12 | AUROC | 81.18 → 82.42 | 81.92 → 83.39 | 81.49 → 81.85 |
| P19 | AUROC | 82.24 → 83.21 | 81.65 → 82.86 | **78.72 → 74.01** |
| PAM | accuracy | 64.68 → 77.14 | 72.50 → 75.22 | 71.74 → 73.16 |

**Table 4 (forecasting) và Table 5 (classification): irregular, khi shift.** Tốt hơn ở 4/6 và 9/9 ô:

| Bảng | Dataset | Metric | GRU-D | mTAND | Warpformer |
|---|---|---|---|---|---|
| 4 | Activity | MSE ×10⁻² | 1.946 → 0.443 | 1.239 → 0.422 | 1.342 → 0.905 |
| 4 | USHCN 24→12 tháng | MSE ×10⁻² | **65.3 → 68.0** | 65.8 → 64.6 | **70.6 → 71.0** |
| 5 | P12 | AUROC | 80.14 → 82.46 | 83.67 → 84.77 | 75.44 → 76.92 |
| 5 | P19 | AUROC | 81.90 → 84.71 | 75.37 → 77.97 | 79.94 → 84.05 |
| 5 | PAM | accuracy | 70.39 → 78.41 | 74.96 → 81.36 | 55.10 → 65.25 |

Chữ đậm là chỗ OPERA kém hơn. OPERA giúp nhiều nhất ở Activity và ít nhất ở USHCN.

**Table 6–9: trên dữ liệu gốc**

| Bảng | Nội dung | OPERA tốt hơn (metric chính) | Ghi chú |
|---|---|---|---|
| 6 | USHCN, regular-grid | 2/6 | Chênh lệch nhỏ, tối đa 2.5% |
| 7, phần trên | Classification, regular-grid | 4/6 | Kém hơn ở PAM, dưới 1 điểm |
| 8 | Forecasting, irregular | 1/6 | GRU-D trên USHCN kém hơn 6% |
| 9 | Classification, irregular | 8/9 | |

**Table 7, phần dưới: shift thật.** Đây là dữ liệu từ bệnh viện hoặc vùng khác, không phải drop nhân tạo. Con số là chênh lệch AUROC (điểm) khi dùng OPERA:

| | iTransformer | PatchTST |
|---|---:|---:|
| P19, bệnh viện khác | +0.22 | −0.48 |
| eICU, vùng khác | +1.26 | −1.97 |

Mọi chênh lệch đều nhỏ hơn độ lệch chuẩn, nên **chưa thấy OPERA giúp gì với shift thật**. Phần chữ chưa nhắc tới kết quả này.

**Cần sửa ở 6.1:**
- **3 TODO còn lại:** bảng chính, "report the central result" và "interpretation". Hai cái sau là chỗ để nêu con số tổng hợp, và phần diễn giải đang yêu cầu nhấn mạnh rằng OPERA đổi độ nhạy chứ không cải thiện dữ liệu gốc, nên cần chọn khung trước.
- Câu "maintaining comparable performance" cần sửa hoặc bỏ, vì regular-grid thua 6.5% trên dữ liệu gốc (xem A.5).
- **Thiếu kết quả trên dữ liệu gốc cho Table 2:** Table 6 chỉ có USHCN, không có PhysioNet và Activity. Table 6 và 7 cũng không có TimeMixer, đúng là backbone có hai ô kém hơn khi shift.
- **Backbone không khớp giữa các bảng:** Table 4–5 dùng GRU-D, mTAND, Warpformer. Table 10 dùng GRU-D, GraFITi, t-PatchGNN, và A.3 nói mTAND với Warpformer không đạt tiêu chuẩn. Reviewer có thể hỏi vì sao.
- Caption Table 6 ghi là backbone irregular, nhưng bảng là regular-grid. Caption còn lặp câu "All values ×10⁻²" và hứa có ± std nhưng bảng không có.
- Caption Table 7 nhắc tới các hàng "mean Δ" không có trong bảng.
- `TimeMixer` ở Table 2–3 và `TMix` ở các bảng khác là một model. Nên thống nhất là TMix, theo code.
- Table 4 và 8 không ghi horizon của Activity.

### 6.2 và 6.3 Từng thành phần đóng góp gì (trống)

Tiêu đề 6.3 vẫn claim rằng teacher giúp thêm ngoài augmentation. Bên dưới cả hai mục chỉ có TODO.

Bản nháp 27/11 có số sơ bộ, **mỗi cấu hình 1 seed**. Nguồn là `archive/old_paper/local_draft_2026-11-27/` và `results/aggregated/tables_physionet.md`:

| MSE | PhysioNet, clean | PhysioNet, shift | USHCN 1 tháng, clean | USHCN 1 tháng, shift |
|---|---:|---:|---:|---:|
| Vanilla | 0.0055 | 0.0114 | 0.5379 | 0.5481 |
| + augmentation | 0.0055 | **0.0063** | 0.5329 | 0.5438 |
| + augmentation + teacher | 0.0057 | 0.0064 | **0.5135** | **0.5266** |

- **PhysioNet:** gần như toàn bộ cải thiện đến từ augmentation. Teacher không giúp thêm.
- **USHCN:** augmentation gần như không giúp. Teacher giảm lỗi khoảng 3%, cả trên clean lẫn shift.

Nếu thêm seed mà vẫn đúng, câu claim nên là: *augmentation giúp model bền hơn; teacher giúp model chính xác hơn khi dữ liệu thưa không đủ để dự đoán.*

### 6.4 Tổng quát sang kiểu drop chưa gặp (trống)

**Tiêu đề đang claim:** OPERA tổng quát ra ngoài các cách đo đã train. Cần phân biệt hai việc:
- **Mức nặng hơn của kiểu đã train** (ví dụ train stride 2, test stride 3): đã có ở 6.5.
- **Kiểu hoàn toàn mới:** hiện chỉ có variable-group dropout, và luôn đi cùng stride 3.

Bản nháp cũ có bảng "unseen" trên PhysioNet (1 seed), nhưng **không nên chép lại nguyên văn**. Nó gọi 9 điều kiện là "kiểu chưa từng gặp", trong khi nhiều điều kiện chỉ là mức nặng hơn của kiểu đã train.

### 6.5 Khoảng cách tăng theo mức drop

Đây là mục mạnh nhất của bài. Bài chia thành ba đoạn: Claim, Evidence, Interpretation.

**Claim (theo bài):** drop càng nhiều thì vanilla mất càng nhiều, và OPERA lấy lại một phần càng lớn của phần mất đó; điều này đúng cả ở mức nặng hơn lúc train, và với backbone irregular thì gần như không tốn gì trên dữ liệu gốc.

**Ghi chú:** bản 21 trang **không có** câu đếm số ô thắng theo mức dropout (31/74 → 65 → … → 74/74) mà bản 22 trang dùng làm bằng chứng đầu tiên. Số đó nằm ở bảng đầu file này và sinh được bằng `scripts/count_wins.py`. Bằng chứng trong bản này là các hình pooled và Table 10.

**Evidence, Figure 3–5: lỗi tăng bao nhiêu so với vanilla trên dữ liệu gốc**

| Hình | Task và backbone | Điều kiện | Vanilla | OPERA |
|---|---|---|---:|---:|
| 3 | Forecasting, irregular | Random dropout 0.7 | +54% | **+16%** |
| | | Stride 4 | +16% | **+8%** |
| | | Variable dropout 0.5 | +239% | **+62%** |
| 4 | Forecasting, regular-grid | Random dropout 0.7 | +868% | **+90%** |
| | | Stride 4 | +717% | **+24%** |
| | | Variable dropout 0.5 | +766% | **+288%** |
| 5 | Classification, irregular | Random dropout 0.7 | +57% | **+21%** |
| | | Variable dropout 0.5 | +94% | **+54%** |
| 5 | Classification, regular-grid | Random dropout 0.7 | +38% | **+27%** |
| | | Variable dropout 0.5 | +91% | **+77%** |

![Figure 3: forecasting, backbone irregular](paper/figures/fig3_irregular.png)

**Evidence, Table 10: OPERA giảm MSE bao nhiêu so với vanilla** (trung bình GRU-D, GraFITi, t-PatchGNN). Cột clean là MSE của OPERA so với vanilla, số âm là OPERA tốt hơn:

| Setting | Clean | Random dropout 0.7 | Stride 3 | Variable dropout 0.5 |
|---|---:|---:|---:|---:|
| Activity 1000→3000 ms | −1.4% | 26.0% | 7.2% | 46.7% |
| Activity 2000→2000 ms | −0.8% | 19.2% | 5.4% | 65.7% |
| PhysioNet 12→36 h | −1.7% | 14.9% | 6.2% | 16.4% |
| PhysioNet 36→12 h | −1.2% | 12.4% | 3.9% | 41.5% |
| USHCN 24→6 tháng | +1.0% | 13.3% | 7.9% | 12.8% |
| CGMacros | +0.3% | 17.8% | 5.6% | 32.5% |
| NOAA ISD | +1.6% | 24.6% | 5.1% | **85.7%** |
| VitalDB | −1.0% | 23.4% | 3.2% | **80.4%** |

**Interpretation:**
- Chỗ nào vanilla thiệt hại nhiều thì OPERA giúp nhiều: rõ nhất khi **mất cả biến**, ít nhất khi chỉ **đo thưa hơn**.
- Bằng chứng về tổng quát hóa nằm ở các mức nặng hơn lúc train (phần không tô xám trong hình).
- Claim chỉ áp dụng cho việc *mất* dữ liệu, không áp dụng cho nhiễu đo, nhãn sai, hay thiếu dữ liệu phụ thuộc vào chính giá trị bị thiếu.

**Bài cũng nêu điểm yếu:**
- Regular-grid kém hơn 6.5% trên dữ liệu gốc, ở cả forecasting lẫn classification.
- Trên P19, OPERA với regular-grid luôn thua vanilla vì một seed của TMix gần như đoán ngẫu nhiên.
- Lỗi của Warpformer có OPERA lại *giảm* khi bị drop ngẫu nhiên, và bài chưa giải thích được.

### 6.6 OPERA++ (trống)

Tên này đang chỉ hai thứ khác nhau. Trong bài, OPERA++ là *hard mining*: chủ động tìm kiểu drop khó để train. Trong kết quả, `opera++` là đưa vector mô tả $r$ vào model. Theo `results/analysis_summary.txt` (đợt chạy cũ hơn), so với OPERA:

| Bản | Lỗi khi shift | Lỗi trên dữ liệu gốc |
|---|---|---|
| Hard mining | Giảm 1.3% (trung vị), tốt hơn ở 57/84 cặp | Tăng 0.8% |
| Dùng vector $r$ | Không khác biệt có ý nghĩa (p = 0.18) | Không khác biệt có ý nghĩa (p = 0.24) |

### 6.7 Chi phí (thân bài trống)

Mục này chỉ có hai TODO: bảng chi phí, và một câu khẳng định teacher cùng bản đầy đủ chỉ dùng lúc train. Bảng chi phí đã có ở cuối phụ lục (mục "Computational cost", Table 17), trên PhysioNet 12→36 h và P12, cho 8 backbone:

- **Inference và tham số:** giống hệt vanilla, vì chỉ train khác.
- **Thời gian train mỗi epoch:** 1.2–2.2 lần trên PhysioNet (GRU-D 8.8→18.5 s, Warpformer 4.1→5.0 s) và 2.3–2.6 lần trên P12.
- **Bộ nhớ GPU:** tăng tối đa 1.9 lần (GraFITi PhysioNet 3,467→6,387 MB).

**Claim:** không cần teacher hay bản đầy đủ lúc inference. **Đủ bằng chứng**, nhưng thân bài chưa viết gì, và tiêu đề đang nói "robustness does not require...".

**Cần sửa:** đưa bảng chi phí hoặc một câu tóm tắt lên thân bài, xóa 2 TODO.

### 6.8 Tổng kết (trống)

Không bắt buộc. Có thể bỏ, vì Conclusion đã làm việc này.

---

## 7. Discussion and Limitations

### Đoạn 1: hai cơ chế, hai việc khác nhau

Augmentation làm model bớt nhạy với shift, và được nói là không mất gì trên dữ liệu gốc. Distillation tăng độ chính xác tuyệt đối, cả clean lẫn shift, ở những task bị giới hạn bởi thông tin, và không đổi tỷ lệ suy giảm tương đối. Bài tách riêng hai việc để claim chính vẫn kiểm chứng được, và không claim cấu hình đầy đủ luôn là tốt nhất: trên PhysioNet, lỗi shift tốt nhất đến từ augmentation cộng pool mining khắc nghiệt hơn; trên USHCN 1 tháng, clean và shift trung bình tốt nhất đến từ augmentation cộng distillation, không mining.

**Nhận xét:** đoạn này khớp số sơ bộ 1 seed, nhưng bài chưa có bảng nào để kiểm tra. Ý "augmentation không mất gì trên dữ liệu gốc" **mâu thuẫn với bảng**: 16 ô regular-grid mất hơn 5% (A.5), và Table 6 cho thấy OPERA thắng trên dữ liệu gốc ở 2/6 ô.

### Đoạn 2: cách đọc $\Delta$

$\Delta$ chia cho điểm clean của chính model, nên một model kém đều ở mọi điều kiện nhìn như bền. Ví dụ USHCN 1 tháng: tỷ lệ của baseline là +1.9%, gần với +1.5% của cấu hình đầy đủ, nhưng lỗi của baseline cao hơn ở mọi điều kiện, và lỗi clean của nó (0.53787) còn cao hơn lỗi *khi shift* của cấu hình đầy đủ (0.52871). Lỗi thứ hai là chọn metric: ở P12, cross-entropy giảm khi shift nhẹ trong khi AUROC và AUPRC giảm, nên bài tính degradation phân loại trên 1−AUROC. P12 thành ca bình thường (+11.4% baseline, +7.2% với phương pháp).

**Nhận xét:** các số này lấy từ bản nháp cũ, không có trong bảng nào của bài.

### Đoạn 3: hạn chế

Các bảng là trung bình 5 seed, chênh lệch nhỏ hơn độ lệch chuẩn thì chưa nên tin. Các kiểu drop là mô phỏng trên dữ liệu thật, yếu hơn một shift thật giữa hai môi trường thu thập. Chỉ ghép tối đa hai kiểu, và các kiểu "chưa gặp" lấy từ cùng bộ nine-primitive với pool train. Hai backbone gắn với hai task chứ không bắt chéo. USHCN không được chuẩn hóa min-max theo pipeline gốc, nên lỗi ở đơn vị thô, không so được độ lớn với các setting khác. Teacher luôn thấy bản gốc đầy đủ, bài chưa đổi độ giàu của view teacher.

**Cần sửa ở mục 7:**
- "Hai backbone, mỗi backbone gắn một task" đã cũ: bài có 11 backbone, 8 trong số đó chạy cả hai task.
- "Nine-primitive" thực ra chỉ có 8 kiểu.
- Không nhắc kết quả shift thật ở Table 7 (P19 bệnh viện khác, eICU).
- Không có đoạn "khi nào nên dùng OPERA". Đoạn đó chỉ có trong bản 22 trang.

---

## 8. Conclusion

Dữ liệu irregular là sản phẩm của diễn biến thật và cách đo, và cách đo có thể đổi độc lập với diễn biến thật. Bài nêu cách đánh giá có kiểm soát, rồi thấy mức suy giảm từ vài phần trăm đến hơn một bậc độ lớn trên 7 task setting, mà mật độ dữ liệu một mình không giải thích được. Phương pháp dùng một bất đối xứng: lúc train, và chỉ lúc train, cùng một history có thể được quan sát giàu hơn lúc deploy. Distillation biến bản giàu đó thành target cho student, và tăng độ chính xác tuyệt đối khi view thưa chưa đủ để xác định target. Augmentation cung cấp các view và là phần làm giảm độ nhạy với shift. Hard mining giúp lỗi tệ nhất, nhưng chỉ khi pool ứng viên khắc nghiệt hơn hỗn hợp mà augmentation đã dùng, nên được trình bày như phần mở rộng có điều kiện. Cả ba không đổi gì lúc deploy: chỉ cần một quan sát thưa và student. Câu hỏi mở: lợi ích đổi thế nào theo độ chênh giữa view teacher và student, và shift thật giữa hai môi trường thu thập có giống mô phỏng không.

**Cần sửa:**
- Vai trò từng thành phần được viết như đã chứng minh, trong khi 6.2, 6.3 và 6.6 đang trống.
- "Seven task settings" đã cũ.
- Câu hỏi mở cuối cùng đã có kết quả ban đầu ở Table 7.
- Kết luận nói augmentation "làm giảm độ nhạy" nhưng không có câu nào cho biết OPERA thua vanilla trên dữ liệu gốc ở forecasting.

---

## Phụ lục A

### A.1 Dataset

Lý do chọn CGMacros, NOAA ISD và VitalDB: trong thực tế, cùng một đại lượng được đo theo nhiều lịch rất khác nhau. Ví dụ, CGMacros có hai máy đo đường huyết, một máy đo mỗi 5 phút và một máy mỗi 15 phút.

**Claim:** thay đổi cách đo là chuyện có thật khi deploy, không chỉ là mô phỏng.

### A.2 Backbone

11 backbone. Sáu backbone irregular được cài đặt lại và dùng chung hyperparameter.

**Claim:** không so được lỗi tuyệt đối với bài gốc; chỉ so vanilla với OPERA trong cùng backbone.

### A.3 Cách chọn 3 backbone cho Table 10

Backbone phải đạt cả bốn điều kiện ở mọi setting:
1. Đủ 5 seed.
2. Vanilla không kém quá 1.3 lần so với backbone tốt nhất.
3. OPERA không kém vanilla hơn 5% trên dữ liệu gốc.
4. Vanilla không sụp khi shift.

**Claim:** chọn chỉ theo baseline, không theo kết quả của OPERA.

**Nhận xét:** điều kiện 3 *có* dùng kết quả của OPERA, nên claim chưa chính xác và reviewer có thể bắt lỗi. Cách sửa dễ nhất là **bỏ điều kiện 3**: danh sách được chọn vẫn là đúng 3 backbone cũ.

### A.4 Các ô bị loại

5 ô bị loại vì không đủ 5 seed. Còn lại 74 ô forecasting.

### A.5 Toàn bộ kết quả (Table 11–12, Figure 6–7)

**Claim:** OPERA giảm MSE trung bình khi shift ở cả 74 ô forecasting. Với classification, OPERA tốt hơn ở 23/24 ô.

Bài tự đánh dấu ba loại ô mà con số cải thiện có thể gây hiểu nhầm:

| Ký hiệu | Nghĩa | Số ô |
|---|---|---:|
| C | OPERA kém hơn trên 5% trên dữ liệu gốc | 16, đều là regular-grid |
| W | Vanilla vốn đã yếu | 19 |
| X | Vanilla sụp hẳn khi shift | 4, đều ở NOAA ISD |

**Kết quả theo từng backbone, forecasting** (tính từ `results/aggregated/severity_grid.csv`). Mức giảm MSE là trung bình trên 7 điều kiện nặng hơn lúc train. Cột clean dương nghĩa là OPERA kém hơn:

| Loại | Backbone | Số setting | MSE giảm | Thay đổi trên clean |
|---|---|---:|---:|---:|
| Irregular | GRU-D | 8 | 33% | 0.0% |
| | GraFITi | 8 | 25% | −0.8% |
| | t-PatchGNN | 8 | 24% | −0.4% |
| | mTAND | 8 | 23% | −0.7% |
| | Warpformer | 8 | 25% | −2.6% |
| | CRU | 2 | 26% | +2.2% |
| Regular-grid | iTransformer | 6 | 63% | +4.3% |
| | DLinear | 8 | 59% | **+11.1%** |
| | TMix | 7 | 56% | **+9.4%** |
| | PatchTST | 7 | 49% | +4.4% |
| | SegRNN | 4 | 47% | +2.2% |

Regular-grid được cải thiện nhiều hơn, một phần vì vanilla của chúng kém hẳn khi dữ liệu bị mất.

### A.6 Kết quả từng điều kiện (Table 13–16)

Số gốc của 3 backbone irregular (Table 13–14) và 3 backbone regular-grid (Table 15–16).

**Claim:** OPERA tốt hơn ở 172/176 ô shift của forecasting và 62/72 ô của classification. Trong 10 ô classification kém hơn, 8 ô là TMix.

**Cần sửa ở phụ lục:** thêm trích dẫn cho CGMacros, Warpformer, CRU, DLinear, SegRNN, và viết phần tiền xử lý cho CGMacros, NOAA ISD, VitalDB.

---

### A.7 Chi phí tính toán

Table 17 (bảng cuối phụ lục): số tham số, thời gian inference, thời gian train mỗi epoch và bộ nhớ GPU đỉnh, cho 8 backbone, trên PhysioNet 12→36 h và P12. OPERA chỉ đổi cách train nên model deploy có cùng số tham số. Chi phí train đến từ các view bổ sung mỗi bước. Số liệu nêu ở [6.7](#67-chi-phí-thân-bài-trống).

---

## Tổng hợp claim

| # | Claim | Viết ở mục | Bằng chứng hiện có | Đủ chưa? |
|---|---|---|---|---|
| 1 | Cách đo thay đổi làm model kém đi nhiều | 1, 3 | Table 2–5, Table 10, Figure 3–5 | **Đủ** |
| 2 | Mất *cái gì* quan trọng, không chỉ mất *bao nhiêu* | 1, 3.2 | Figure 1: một channel của một bệnh nhân | Một phần |
| 3 | OPERA thắng vanilla khi dữ liệu bị drop | 6.1 | Tốt hơn ở 26/27 ô (Table 2) và 8/9 ô (Table 3) | **Đủ**, nhưng 6.1 chưa viết thành chữ |
| 4 | Drop càng nhiều, OPERA thắng càng nhiều | 6.5 (chỉ dạng "khoảng cách tăng"), không có ở Abstract, 1, 7, 8 | Số ô forecasting thắng: 31 (clean) → 65 (0.1) → 74 (0.7); Figure 3–7, Table 10 | Số liệu **đủ**, bài **chưa viết** claim này |
| 5 | Trên dữ liệu gốc, OPERA không hơn vanilla ở forecasting | A.5 (cột clean cost) | Irregular ngang nhau; regular-grid thua 30/32 ô | Số liệu **đủ**, nhưng 6.1 và 7 viết ngược lại ("comparable", "không mất gì") |
| 6 | Hai thành phần của OPERA đều có đóng góp | 1, 4, 6.2, 6.3, 7, 8 | Số sơ bộ 1 seed, chưa có trong bài | **Chưa đủ** |
| 7 | OPERA tổng quát sang kiểu mất dữ liệu chưa từng gặp | 1, 6.4 | Chủ yếu là mức *nặng hơn* của các kiểu đã train | Một phần |
| 8 | OPERA++ tốt hơn nữa | 6.6, 8 | Kết quả ngoài bài cho thấy gần như không hơn OPERA | **Chưa đủ** |
| 9 | Không tốn thêm gì khi inference | 4, A.7 | Cùng kiến trúc, cùng số tham số; Table 17 | **Đủ**, thân bài chưa viết (6.7) |

---

## Việc cần làm

1. **Chọn khung cho bài trước khi sửa gì khác:** "robustness / giảm độ nhạy" (bản 21 trang hiện tại) hay "OPERA dành cho dữ liệu bị drop" (bản 22 trang, đã lùi). Số liệu ủng hộ khung thứ hai, vì claim 4 và 5 đúng còn câu "comparable on clean" thì sai. Chọn xong thì phải sửa đồng bộ Abstract, Introduction, 6.1, 6.5, 7, 8.
2. **Chạy ablation với 5 seed:** vanilla, chỉ augmentation, và OPERA đầy đủ. Claim 6 phụ thuộc vào nó. Nếu không chạy, phải bỏ 6.2–6.3 và viết lại các đoạn liên quan ở mục 1, 4, 7, 8.
3. **Quyết định giữ hay bỏ OPERA++.** Tôi nghiêng về **bỏ**: nó gần như không hơn OPERA, tên đang chỉ hai thứ khác nhau (hard mining trong bài, vector mô tả $r$ trong kết quả), và mục 4 chưa mô tả nó.
4. **Điền các placeholder:** Abstract, đóng góp thứ ba ở Introduction, và 6 TODO ở mục 5, 16 TODO ở mục 6, 6 TODO ở phụ lục.
5. **Xem lại tên bài.** "Robust Representation Learning" không còn khớp với số liệu nếu chọn khung "drop".
6. **Bổ sung kết quả trên dữ liệu gốc cho Table 2**, và giải thích vì sao Table 4–5 dùng backbone khác Table 10.
7. **Bỏ điều kiện dùng kết quả OPERA** khi chọn 3 backbone (A.3). Danh sách được chọn không đổi.
8. **Bàn về shift thật ở Table 7**, trước khi reviewer hỏi.
9. **Viết mục 6.4, hoặc thu hẹp claim** thành "tổng quát sang mức drop nặng hơn".
10. **Đưa bảng chi phí lên thân bài** (6.7) hoặc viết một câu tóm tắt, rồi xóa 2 TODO.
11. **Sửa các lỗi nhỏ** ở cuối từng phần: $P_{mix}$, 4 điều kiện test, Algorithm 1, caption, trích dẫn.
