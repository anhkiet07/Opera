# OPERA: đi qua từng phần của bài

*Theo bản `paper/OPERA_build_2026-12-04_22_pages.pdf`. Số liệu lấy từ các bảng trong bài, trừ chỗ ghi nguồn khác.*

File này đi theo đúng thứ tự của bài. Mỗi đoạn được tóm tắt nội dung, kèm claim chính nếu có. Cuối mỗi phần là những chỗ cần sửa.

| Phần | Nội dung | Tình trạng |
|---|---|---|
| [Abstract](#abstract) | Tóm tắt | Xong |
| [1. Introduction](#1-introduction) | Vấn đề, ý tưởng, đóng góp | Gần xong |
| [2. Related Work](#2-related-work) | Khác gì các bài trước | Gần xong |
| [3. Observation-Process Shift](#3-observation-process-shift) | Định nghĩa bài toán | Gần xong, có lỗi nhỏ |
| [4. The OPERA Framework](#4-the-opera-framework) | Phương pháp | Gần xong, thiếu OPERA++ |
| [5. Experiments](#5-experiments) | Thiết lập thí nghiệm | Còn 6 TODO |
| [6. Results](#6-results) | Kết quả | Còn 12 TODO, 4 mục chưa có kết quả |
| [7. Discussion](#7-discussion-and-limitations) | Diễn giải, hạn chế | Dùng số của bản nháp cũ |
| [8. Conclusion](#8-conclusion) | Kết luận | Cần cập nhật |
| [Phụ lục A](#phụ-lục-a) | Chi tiết và toàn bộ kết quả | Thiếu trích dẫn, phần tiền xử lý |
| [Tổng hợp claim](#tổng-hợp-claim) | Claim nào đã đủ bằng chứng | |
| [Việc cần làm](#việc-cần-làm) | Xếp theo ưu tiên | |

**Claim chính của bài:** OPERA được làm ra cho trường hợp dữ liệu bị drop. Trên dữ liệu gốc, OPERA không hơn vanilla, và thường còn thua ở forecasting. Nhưng drop càng nhiều thì OPERA thắng càng nhiều:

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

Dữ liệu irregular time series phụ thuộc vào cả hệ thống lẫn cách hệ thống được đo, nhưng ít ai kiểm tra model mất gì khi dữ liệu có lúc train lại thiếu lúc deploy. Bài giới thiệu OPERA, một cách train dành cho đúng trường hợp đó. OPERA cho model học trên nhiều cách đo khác nhau, và dùng một teacher thấy nhiều dữ liệu hơn để dạy student. Kiến trúc và inference giữ nguyên.

**Claim:** OPERA không nhằm thắng trên dữ liệu đầy đủ, nơi nó thua ở 43/74 ô forecasting. Lợi thế xuất hiện khi dữ liệu bị drop và tăng dần: thắng 65 ô ở dropout 0.1 và cả 74 ô ở 0.7.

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

OPERA được thiết kế cho trường hợp dữ liệu bị drop khi deploy. Mục tiêu không phải thắng trên dữ liệu đầy đủ, mà là có lợi thế tăng dần khi dữ liệu mất nhiều hơn. Model được học trên nhiều cách đo khác nhau, và một teacher thấy dữ liệu đầy đủ sẽ dạy student cái gì thật sự dự đoán được.

**Claim:** hai cơ chế bổ sung cho nhau. Bài chưa có ablation cho claim này ([xem 6.2 và 6.3](#62-và-63-từng-thành-phần-đóng-góp-gì-trống)).

### Đoạn 6: đóng góp

Bài nêu ba đóng góp: định nghĩa observation-process shift kèm cách đánh giá, phương pháp OPERA, và kết quả cho thấy drop càng nhiều thì OPERA thắng càng nhiều. Đóng góp thứ nhất hứa đánh giá cả trên kiểu drop chưa gặp, nhưng mục 6.4 đang trống.

**Cần sửa ở Introduction:**
- Đoạn 5 gọi hai cơ chế là "Phase 1" và "Phase 2", nghe như train hai giai đoạn. Thực tế student học cả hai cùng lúc bằng một loss.
- Sửa vai trò của teacher ở đoạn 5 sau khi có ablation.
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
| 6.1 | OPERA thắng khi dữ liệu bị drop | Có 8 bảng và phần chữ, còn 1 TODO |
| 6.2 | Từng thành phần đóng góp gì | Trống |
| 6.3 | Teacher giúp thêm ngoài augmentation | Trống |
| 6.4 | Tổng quát sang kiểu drop chưa gặp | Trống |
| 6.5 | Drop càng nhiều, lợi thế của OPERA càng lớn | **Viết xong** |
| 6.6 | OPERA++ (hard mining) | Trống |
| 6.7 | Không tốn thêm khi inference | **Viết xong** |
| 6.8 | Tổng kết | Trống, không bắt buộc |

### 6.1 OPERA thắng khi dữ liệu bị drop

OPERA thắng ở hầu hết các ô khi dữ liệu bị drop, nhiều nhất ở Activity và ít nhất ở USHCN. Trên dữ liệu gốc, OPERA chỉ thắng 3/12 ô forecasting, còn classification thắng 12/15 ô nhưng với khoảng cách nhỏ hơn. Table 2–5 là kết quả khi shift, trung bình trên 4 điều kiện. Table 6–9 là kết quả trên dữ liệu gốc.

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

### 6.5 Drop càng nhiều, lợi thế của OPERA càng lớn

Đây là mục mạnh nhất của bài. Bài chia thành ba đoạn: Claim, Evidence, Interpretation.

**Claim:** ở forecasting, OPERA không phải model tốt hơn trên dữ liệu đầy đủ. Lợi thế xuất hiện khi dữ liệu bị drop và tăng dần, kể cả ở các mức nặng hơn lúc train. Bằng chứng trực tiếp nhất là số ô thắng theo mức dropout, trong bảng ở đầu file này.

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

### 6.7 Chi phí

**Claim:** OPERA không tốn thêm gì khi inference. Khi train, mỗi epoch lâu hơn 1.2–2.2 lần trên PhysioNet và 2.3–2.6 lần trên P12. Bộ nhớ GPU tăng tối đa 1.9 lần.

### 6.8 Tổng kết (trống)

Không bắt buộc. Có thể bỏ, vì Conclusion đã làm việc này.

---

## 7. Discussion and Limitations

### Đoạn 1: khi nào nên dùng OPERA

OPERA dành cho nơi deploy có dữ liệu bị thiếu. Nếu dữ liệu lúc deploy đầy đủ như lúc train thì nên dùng vanilla, nhất là với backbone regular-grid.

### Đoạn 2: hai cơ chế, hai việc khác nhau

Augmentation chuẩn bị cho model gặp dữ liệu bị drop, còn teacher tăng độ chính xác nói chung.

**Nhận xét:** đoạn này khớp với số sơ bộ 1 seed, nhưng bài chưa có bảng nào để kiểm tra.

### Đoạn 3: cách đọc $\Delta$

$\Delta$ có thể đánh lừa, vì một model kém đều ở mọi điều kiện vẫn có $\Delta$ nhỏ. Bài lấy USHCN 1 tháng và P12 làm ví dụ.

**Nhận xét:** ý đúng, nhưng các số này lấy từ bản nháp cũ, không có trong bảng nào của bài.

### Đoạn 4: hạn chế

Các kiểu drop là nhân tạo, chưa phải thay đổi cách đo thật, và chỉ kết hợp tối đa hai kiểu. Bài chưa thử thay đổi lượng dữ liệu teacher được thấy. Chênh lệch nhỏ hơn độ lệch chuẩn thì chưa nên tin.

**Cần sửa ở mục 7:**
- Bài viết rằng chỉ có hai backbone, mỗi backbone gắn với một task. Điều này đã cũ: bài có 11 backbone, 8 trong số đó chạy cả hai task.
- Cần nhắc tới kết quả shift thật ở Table 7.

---

## 8. Conclusion

Bài nhắc lại rằng cách đo có thể thay đổi độc lập với diễn biến thật, và điều đó làm model kém đi từ vài phần trăm đến hơn 10 lần. OPERA tận dụng việc lúc train có dữ liệu đầy đủ hơn lúc deploy: teacher tăng độ chính xác, augmentation chuẩn bị cho dữ liệu bị drop, còn hard mining chỉ giúp khi kiểu drop đủ khó. Trên dữ liệu đầy đủ OPERA thua ở hơn nửa số ô forecasting, nhưng drop càng nhiều thì thắng càng nhiều, đến khi thắng ở mọi ô. Câu hỏi mở là teacher nên thấy nhiều hơn student bao nhiêu, và thay đổi cách đo thật có giống mô phỏng không.

**Cần sửa:**
- Vai trò từng thành phần được viết như đã chứng minh, trong khi 6.2, 6.3 và 6.6 đang trống.
- "Seven task settings" đã cũ.
- Câu hỏi mở cuối cùng đã có kết quả ban đầu ở Table 7.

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

## Tổng hợp claim

| # | Claim | Viết ở mục | Bằng chứng hiện có | Đủ chưa? |
|---|---|---|---|---|
| 1 | Cách đo thay đổi làm model kém đi nhiều | 1, 3 | Table 2–5, Table 10, Figure 3–5 | **Đủ** |
| 2 | Mất *cái gì* quan trọng, không chỉ mất *bao nhiêu* | 1, 3.2 | Figure 1: một channel của một bệnh nhân | Một phần |
| 3 | OPERA thắng vanilla khi dữ liệu bị drop | 6.1 | Tốt hơn ở 26/27 ô (Table 2) và 8/9 ô (Table 3) | **Đủ** |
| 4 | **Claim chính:** drop càng nhiều, OPERA thắng càng nhiều | Abstract, 1, 6.5, 7, 8 | Số ô forecasting thắng: 31 (clean) → 65 (0.1) → 74 (0.7); Figure 3–7, Table 10 | **Đủ** |
| 5 | Trên dữ liệu gốc, OPERA không hơn vanilla ở forecasting | Abstract, 1, 6.1, 6.5, 7, 8 | Irregular ngang nhau; regular-grid thua 30/32 ô | **Đủ** |
| 6 | Hai thành phần của OPERA đều có đóng góp | 1, 4, 6.2, 6.3, 7, 8 | Số sơ bộ 1 seed, chưa có trong bài | **Chưa đủ** |
| 7 | OPERA tổng quát sang kiểu mất dữ liệu chưa từng gặp | 1, 6.4 | Chủ yếu là mức *nặng hơn* của các kiểu đã train | Một phần |
| 8 | OPERA++ tốt hơn nữa | 6.6, 8 | Kết quả ngoài bài cho thấy gần như không hơn OPERA | **Chưa đủ** |
| 9 | Không tốn thêm gì khi inference | 4, 6.7 | Cùng kiến trúc, cùng số tham số | **Đủ** |

---

## Việc cần làm

1. **Chạy ablation với 5 seed:** vanilla, chỉ augmentation, và OPERA đầy đủ. Claim 6 phụ thuộc vào nó. Nếu không chạy, phải bỏ 6.2–6.3 và viết lại các đoạn liên quan ở mục 1, 4, 7, 8.
2. **Quyết định giữ hay bỏ OPERA++.** Tôi nghiêng về **bỏ**: nó gần như không hơn OPERA, tên đang chỉ hai thứ khác nhau, và mục 4 chưa mô tả nó.
3. **Xem lại tên bài.** "Robust Representation Learning" không còn khớp với claim mới.
4. **Bổ sung kết quả trên dữ liệu gốc cho Table 2**, và giải thích vì sao Table 4–5 dùng backbone khác Table 10.
5. **Bỏ điều kiện dùng kết quả OPERA** khi chọn 3 backbone (A.3). Danh sách được chọn không đổi.
6. **Bàn về shift thật ở Table 7**, trước khi reviewer hỏi.
7. **Viết mục 6.4, hoặc thu hẹp claim** thành "tổng quát sang mức drop nặng hơn".
8. **Sửa các lỗi nhỏ** ở cuối từng phần: $P_{mix}$, 4 điều kiện test, Algorithm 1, caption, trích dẫn.
