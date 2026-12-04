# OPERA: tổng quan paper

**Paper:** *OPERA: Robust Representation Learning for Irregular Time Series under Observation-Process Shift*

Nội dung và số liệu lấy từ bản PDF build ngày 27/11/2026 trong `paper/`. Những chi tiết chỉ có trong code được ghi là **(theo code)**. Code hiện tại có thể khác bản đã chạy ra số trong PDF. Hình về các kiểu drop dùng dữ liệu giả lập, không phải kết quả thí nghiệm.

1. [Abstract](#1-abstract)
2. [Bài toán](#2-bài-toán)
3. [Các kiểu drop dữ liệu](#3-các-kiểu-drop-dữ-liệu)
4. [Framework OPERA](#4-framework-opera)
5. [Tổng quan kết quả](#5-tổng-quan-kết-quả)

---

## 1. Abstract

**Bản dịch từ PDF:**

> Một irregular time series không chỉ phản ánh dynamics của hệ thống mà còn phản ánh cách hệ thống được quan sát. **Observation process** quyết định thời điểm ghi và những biến nào được ghi. Tuy vậy, các model cho irregular time series hầu như chỉ được đánh giá dưới observation process của benchmark dùng để train. Vì thế, độ bền khi process này thay đổi gần như chưa được đo.
>
> Chúng tôi giới thiệu **OPERA**, một training framework giúp model bền hơn trước **observation-process shift**. OPERA kết hợp hai cơ chế:
> - **Observation-process augmentation** cho model gặp nhiều observation processes khi train.
> - **Privileged observation self-distillation**: teacher nhận một observation đầy đủ hơn của cùng history, rồi cung cấp supervision ở mức task cho student. Student chỉ được dùng loại observation có khi deploy.
>
> Cả hai cơ chế chỉ tác động lên observation process. Architecture, số parameters và inference path không đổi. Teacher và rich observation được bỏ đi sau khi train.
>
> `[PLACEHOLDER.]`

Câu cuối về kết quả vẫn là placeholder trong PDF.

**Ý chính:** cùng một bệnh nhân, nhưng bệnh viện đổi lịch đo thì model có thể dự đoán kém đi. OPERA cho model học từ nhiều cách đo, kèm hướng dẫn từ một teacher thấy nhiều dữ liệu hơn.

---

## 2. Bài toán

```text
X (diễn biến thật) --S (cách quan sát)--> O (dữ liệu thu được) --f_θ--> Ŷ (dự đoán)
```

Dữ liệu model nhận được gồm thời điểm đo, giá trị và mask:

$$\mathcal{O}=\{(t_k,x(t_k),m_k)\}_{k=1}^{K},\qquad m_k\in\{0,1\}^{N}$$

Trong đó, $K$ là số thời điểm và $N$ là số biến. $m_{k,i}=1$ nếu biến $i$ được đo tại $t_k$, ngược lại bằng 0.

**Observation-process shift** là khi cách quan sát thay đổi giữa train và deploy, còn diễn biến thật $P(X)$ được giữ cố định:

$$P_{train}(\mathcal{S})\neq P_{test}(\mathcal{S})$$

**Ví dụ trong paper:** Figure 1 là một channel huyết áp của PhysioNet. Điểm đặc được đưa vào model, điểm rỗng bị giữ lại.

![Figure 1 của paper](../../figures/overview/pdf_figure_1.png)

| | Cách quan sát | MSE của channel này |
|---|---|---:|
| (a) | Bản ghi gốc | 0.0048 |
| (b) | Drop ngẫu nhiên với $p=0.7$ | 0.0194 |
| (c) | Giữ 1 trong mỗi 3 observations | 0.0135 |
| (d) | Bỏ một nửa số biến, gồm cả channel này | **0.0368** |
| (e) | (c) + bỏ thêm các nhóm biến | 0.0250 |

Ở (c) và (e), channel này đều còn đúng **15** observations. Nhưng ở (e), error cao hơn **1.85 lần** vì dữ liệu ở các channel khác cũng bị xóa. Vì vậy, chỉ đếm số observations của một channel là chưa đủ.

---

## 3. Các kiểu drop dữ liệu

### 3.1. Cơ chế chung

Mọi kiểu drop đều nhân mask gốc $m$ với **keep mask** $\kappa$ (1 = giữ, 0 = xóa):

$$m_{new}=m\odot\kappa,\qquad \kappa\in\{0,1\}^{K\times N}$$

| Mask gốc $m$ | $\kappa$ | Mask mới | Ý nghĩa |
|:---:|:---:|:---:|---|
| 1 | 1 | 1 | Có dữ liệu và được giữ |
| 1 | 0 | **0** | Có dữ liệu nhưng bị drop |
| 0 | 0 hoặc 1 | 0 | Vốn đã thiếu nên vẫn thiếu |

- **Chỉ xóa, không thêm:** $m_{new}\leq m$. Giá trị bị xóa không được impute.
- **Chỉ thay đổi history:** thời điểm cần dự đoán và target giữ nguyên.
- **Drop từ bản ghi gốc:** bản ghi này có thể đã thiếu dữ liệu, và không phải toàn bộ diễn biến thật $X$.

### 3.2. Tóm tắt

| Chiều | Kiểu drop | Xóa như thế nào? | Ví dụ thực tế |
|---|---|---|---|
| **Density**: giữ bao nhiêu | RandomDropout$(p)$ | Xóa từng observation với xác suất $p$ | Mất gói tin rải rác |
| | DensityControlledSampling$(\rho)$ | Giữ tỷ lệ $\rho$ ở mỗi biến | Giới hạn băng thông |
| **Timing**: giữ lúc nào | TemporalStride$(k)$ | Giữ 1 trong mỗi $k$ observations của từng biến | Giảm tần suất đo |
| | BurstMissingness$(p)$ | Xóa các khoảng thời gian liên tục, trên mọi biến | Mất mạng từng đợt |
| | LongGapMissingness$(p)$ | Xóa một khoảng dài, trên mọi biến | Thiết bị hết pin |
| | LocalTemporalMask$(p)$ | Xóa một đoạn riêng ở mỗi biến | Từng cảm biến bị tuột |
| **Variable availability**: còn biến nào | VariableDropout$(p)$ | Xóa toàn bộ từng biến với xác suất $p$ | Không có một loại xét nghiệm |
| | VariableGroupDropout$(p)$ | Xóa cả nhóm biến liền kề | Hỏng monitor đa kênh |

> Paper ghi "nine primitives" nhưng chỉ nêu tên **8**. Bảng này liệt kê đủ 8 kiểu đó.

**Ký hiệu trong các ví dụ:** `1` là được giữ, `x` là bị drop, `0` là vốn đã thiếu.

**Màu trong hình:** xanh là được giữ, cam (×) là bị drop, xám là vốn đã thiếu. Mọi hình dùng chung một mask gốc gồm 6 biến, 24 thời điểm và **99 observations**. Tham số trong hình chỉ để minh họa.

### 3.3. Density

#### RandomDropout$(p)$

Với mỗi observation, lấy ngẫu nhiên $u\in[0,1)$. Nếu $u<p$ thì xóa. Số observations còn lại thay đổi theo mỗi lần lấy ngẫu nhiên.

```text
p = 0.4, u = 0.9  0.2  -  0.5  0.1
Trước:       1    1    0   1    1
Sau:         1    x    0   1    x
```

![RandomDropout: 99 → 56](../../figures/overview/drop_RandomDropout.png)

#### DensityControlledSampling$(\rho)$

Ở mỗi biến có $n_i$ observations, chọn ngẫu nhiên $\lceil\rho n_i\rceil$ observations để giữ (cách làm tròn theo code). Ở đây $\rho$ là tỷ lệ **giữ**, còn $p$ ở RandomDropout là xác suất **xóa**.

```text
rho = 0.5, n = 5 → giữ 3
Trước:  1 1 0 1 1 1
Sau:    1 x 0 1 x 1
```

**Khác RandomDropout:** số lượng giữ lại ở mỗi biến là cố định, chỉ vị trí là ngẫu nhiên.

![DensityControlledSampling: 99 → 50](../../figures/overview/drop_DensityControlledSampling.png)

### 3.4. Timing

#### TemporalStride$(k)$

Đánh số các observations **thực có** của từng biến, rồi giữ observation đầu tiên, thứ $k+1$, thứ $2k+1$, … (bắt đầu từ observation đầu tiên theo code). Kiểu này không có yếu tố ngẫu nhiên.

```text
k = 3
Trước:   1 0 1 1 0 1 1
Thứ tự:  1 - 2 3 - 4 5    → giữ số 1 và 4
Sau:     1 0 x x 0 1 x
```

Đây **không** phải là giữ mỗi timestamp thứ $k$, vì các ô vốn đã thiếu không được đếm.

![TemporalStride: 99 → 35](../../figures/overview/drop_TemporalStride.png)

#### BurstMissingness$(p)$

Chọn một số khoảng thời gian, rồi xóa mọi observations trong các khoảng đó, **trên tất cả biến**. $p$ là tổng tỷ lệ **thời gian** cần xóa, không phải tỷ lệ observations. Theo code, mặc định có 2 khoảng, có thể chồng lên nhau. Độ dài mỗi khoảng là $p$ nhân với khoảng thời gian có dữ liệu, rồi chia cho số khoảng.

```text
p = 0.4, 2 khoảng: [1,3] và [6,8]
Thời gian:  0 1 2 3 4 5 6 7 8 10
Trước:      1 1 1 1 1 1 1 1 1 1
Sau:        1 x x x 1 1 x x x 1
```

![BurstMissingness: 99 → 66](../../figures/overview/drop_BurstMissingness.png)

#### LongGapMissingness$(p)$

Giống BurstMissingness, nhưng dồn phần bị xóa vào **một khoảng dài**.

```text
p = 0.4, khoảng [3,7]
Thời gian:  0 1 2 3 4 5 6 7 8 10
Trước:      1 1 1 1 1 1 1 1 1 1
Sau:        1 1 1 x x x x x 1 1
```

![LongGapMissingness: 99 → 58](../../figures/overview/drop_LongGapMissingness.png)

#### LocalTemporalMask$(p)$

Ở **mỗi biến**, chọn ngẫu nhiên một đoạn liên tiếp, dài khoảng $p\cdot n_i$ observations, rồi xóa. Vị trí của đoạn được chọn riêng cho từng biến. Theo code, "liên tiếp" tính theo thứ tự observations thực có.

```text
p = 0.4, n = 5 → xóa 2 observations liên tiếp (số 2 và 3)
Trước:   1 1 0 1 1 1
Thứ tự:  1 2 - 3 4 5
Sau:     1 x 0 x 1 1
```

**Khác burst và long gap:** hai kiểu kia xóa cùng khoảng thời gian trên mọi biến. Ở kiểu này, khi một biến bị mất một đoạn, các biến khác có thể vẫn còn dữ liệu.

![LocalTemporalMask: 99 → 61](../../figures/overview/drop_LocalTemporalMask.png)

### 3.5. Variable availability

#### VariableDropout$(p)$

Với mỗi biến, lấy ngẫu nhiên một lần. Với xác suất $p$, biến đó bị xóa trên **toàn bộ** history. $p=0.5$ nghĩa là *trung bình* mất một nửa số biến, không phải lúc nào cũng đúng một nửa. Theo code, luôn giữ ít nhất một biến.

```text
      Trước       Sau
V1:   1 1 1 1     1 1 1 1
V2:   1 0 1 1     x 0 x x    ← cả biến bị drop
V3:   0 1 1 0     0 1 1 0
```

![VariableDropout: 99 → 39](../../figures/overview/drop_VariableDropout.png)

Lần lấy ngẫu nhiên trong hình xóa V1–V3, là ba trong số bốn biến có nhiều observations nhất, nên chỉ còn 39/99.

#### VariableGroupDropout$(p)$

Chia các biến thành những nhóm **liền kề theo thứ tự cột**. Mỗi nhóm bị xóa cùng nhau với xác suất $p$. Theo code, mặc định có tối đa 4 nhóm và luôn giữ ít nhất một nhóm. Hình dùng 3 nhóm.

```text
Nhóm:  (V1,V2)  (V3,V4)  (V5,V6)
Kết quả: giữ      giữ      drop    → V5 và V6 cùng bị xóa
```

**Khác VariableDropout:** các biến trong một nhóm bị mất cùng lúc. Vì nhóm phụ thuộc vào thứ tự cột, chúng chỉ giống thực tế nếu các cột liền kề thuộc cùng thiết bị hoặc panel.

![VariableGroupDropout: 99 → 78](../../figures/overview/drop_VariableGroupDropout.png)

### 3.6. Kết hợp các kiểu drop

| Cách kết hợp | Ký hiệu | Cơ chế |
|---|:---:|---|
| **Sequential composition** | `a+b` | Chạy `a`, rồi chạy `b` trên kết quả của `a`. Dữ liệu thường thưa hơn |
| **Mixture** | `a\|b` | Chọn ngẫu nhiên **một** trong hai kiểu |

Ví dụ `TemporalStride + VariableGroupDropout`: trước tiên giảm tần suất đo, sau đó xóa cả nhóm biến. Trong hình, số observations giảm **99 → 35 → 27**.

![Composition: 99 → 35 → 27](../../figures/overview/drop_Composition.png)

---

## 4. Framework OPERA

OPERA là **cách train**, không phải một backbone mới. Có thể dùng nó với các backbone như GRU-D, t-PatchGNN hay iTransformer (qua embedding QuITE).

![Figure 2 của paper: framework](../../figures/overview/pdf_figure_2.png)

### 4.1. Data flow

```text
                          ┌─ bản ghi gốc (rich view) ──► Teacher (frozen) ──► Ŷ_T ───┐
history của một sample ───┤                                                          ├─► L_distill
                          ├─ drop kiểu S₁ (view 1) ───┐                              │
                          └─ drop kiểu S₂ (view 2) ───┴► Student (chung θ) ─► Ŷ_S,v ─┤
                                                                                     └─► L_task ◄── Y

Tổng loss = L_task + λ_d · L_distill   → chỉ cập nhật student
```

Với mỗi view, student tạo một prediction $\hat Y_{S,v}$. Prediction này được so với cả $Y$ và $\hat Y_T$.

1. **Train teacher** trên bản ghi gốc, rồi đóng băng. Teacher là baseline (vanilla) checkpoint của cùng cell, nên không phải train thêm nếu đã có checkpoint đó.
2. **Tạo $V=2$ sparse views** bằng các kiểu drop lấy từ training mixture $P_{mix}$.
3. **Teacher** dự đoán từ bản ghi gốc. **Student** dự đoán từ từng sparse view. Hai model có cùng architecture.
4. **Tính loss**, rồi chỉ cập nhật student.
5. **Khi deploy:** bỏ teacher. Student chỉ cần một sparse observation.

### 4.2. Cơ chế 1: Observation-process augmentation

Student học cùng một target $Y$ từ nhiều cách quan sát khác nhau. Mục tiêu là giảm phụ thuộc vào một kiểu missingness. Task loss là trung bình qua các views:

$$\mathcal{L}_{task}=\frac1V\sum_{v=1}^{V}\ell\big(f_\theta(\mathcal{O}_v),Y\big),\qquad \mathcal{O}_v=\mathcal{S}_v(X),\ \mathcal{S}_v\sim P_{mix}$$

Paper viết $\mathcal{S}_v(X)$, nhưng khi chạy, các kiểu drop được áp dụng lên **bản ghi gốc**. Loss $\ell$ là masked MSE cho forecasting và cross-entropy cho classification.

PDF chưa liệt kê đầy đủ $P_{mix}$. **Cấu hình mặc định theo code:**

| Chiều | Kiểu drop khi train |
|---|---|
| Density | RandomDropout: 0.1, 0.25, 0.4 |
| Timing | TemporalStride: 2; BurstMissingness: 0.2, 0.3; LocalTemporalMask: 0.3 |
| Variable availability | VariableDropout: 0.2 |

### 4.3. Cơ chế 2: Privileged observation self-distillation (POSD)

- **Teacher** thấy bản ghi gốc. **Student** chỉ thấy bản đã bị drop.
- Phần dữ liệu teacher thấy thêm là **privileged information**: có khi train, không có khi deploy.
- Student học theo **prediction** của teacher, không bị ép có latent representation giống teacher.
- Teacher chỉ thấy thêm history. Nó **không thấy tương lai** hay label mà student không được dùng.

$$\mathcal{L}_{distill}=\left\|\hat Y_S-\mathrm{sg}[\hat Y_T]\right\|_{\Omega}^{2}$$

Ở đây, $\mathrm{sg}$ nghĩa là không truyền gradient về teacher, còn $\Omega$ chỉ giữ các vị trí có ground truth.

### 4.4. Loss tổng

$$\mathcal{L}=\mathcal{L}_{task}+\lambda_d\,\mathcal{L}_{distill},\qquad \lambda_d=1,\ V=2$$

**Ví dụ (tự tạo)** với 2 giá trị cần dự đoán, $Y=[1.0,\,2.0]$ và $\hat Y_T=[1.1,\,1.8]$:

| | Prediction | Task loss (so với $Y$) | Distill loss (so với $\hat Y_T$) |
|---|---|---:|---:|
| View 1 | $[0.8,\,2.4]$ | 0.100 | 0.225 |
| View 2 | $[1.3,\,1.5]$ | 0.170 | 0.065 |
| **Trung bình** | | **0.135** | **0.145** |

Nếu lấy trung bình qua các views, tổng loss là $0.135+0.145=\mathbf{0.280}$.

> **Cần thống nhất:** Algorithm 1 **cộng** distillation loss qua các views, còn code lấy **trung bình**. Nếu cộng, ví dụ trên cho tổng loss $0.135+0.290=0.425$. Với $V=2$, trọng số distillation lệch 2 lần.

### 4.5. OPERA++

OPERA++ tìm các kiểu drop khó đối với model để train. Các ràng buộc sau ngăn nó chọn cách drop xóa gần hết dữ liệu:
- giữ ít nhất 15% mật độ observations so với bản tham chiếu;
- ít nhất 30% số biến còn dữ liệu;
- khoảng trống dài nhất không quá 60% history;
- mỗi sample còn ít nhất 4 observations.

PDF **chưa có** thuật toán đầy đủ và kết quả của OPERA++.

---

## 5. Tổng quan kết quả

### 5.1. Cách đánh giá

Drop dữ liệu trong history của tập test, giữ nguyên target, rồi so **vanilla** (train thông thường) với **OPERA**. Hai bên nhận cùng input đã bị drop. **Clean** nghĩa là dùng bản ghi gốc, không drop thêm.

### 5.2. Error khi tăng mức drop

Kết quả gộp từ 8 settings × 3 backbones (GRU-D, GraFITi, t-PatchGNN), với 5 paired seeds. Các số cho biết error gấp bao nhiêu lần **clean error của vanilla**; càng thấp càng tốt. Bảng chỉ ghi mức drop mạnh nhất của mỗi loại trong Figure 3. Cả ba mức đều mạnh hơn mức dùng khi train.

| Kiểu drop khi test | Vanilla | OPERA |
|---|---:|---:|
| RandomDropout 0.7 | 1.57× | **1.25×** |
| TemporalStride 3 | 1.18× | **1.11×** |
| VariableDropout 0.5 | 4.46× | **1.83×** |

Trong ba mức này, **VariableDropout làm vanilla kém đi nhiều nhất**, và đây cũng là nơi OPERA cải thiện nhiều nhất.

![Figure 3 của paper: error theo mức drop](../../figures/overview/pdf_figure_3.png)

*Hàng trên: error theo mức drop (cam là vanilla, xanh là OPERA; thấp hơn là tốt hơn). Hàng dưới: phần trăm MSE mà OPERA giảm so với vanilla, theo từng setting (cao hơn là tốt hơn). Vùng xám là các mức drop paper xếp vào training mixture.*

### 5.3. Các kết quả khác

Các số dưới đây so giá trị trung bình, chưa phải kiểm định thống kê.

| Nhóm kết quả | Tóm tắt |
|---|---|
| **Toàn bộ severity benchmark** | Mức giảm MSE trung bình ở 7 điều kiện drop mạnh hơn khi train là dương trong **74/74** tổ hợp setting–backbone |
| **Forecasting** (QuITE, trung bình 4 điều kiện shift) | MSE thấp hơn ở **26/27** cặp. Mức giảm: Activity 78–94%, PhysioNet 30–71%, USHCN 2–7%, trừ trường hợp kém hơn bên dưới |
| **Classification** (QuITE, trung bình 4 điều kiện shift) | Metric chính cao hơn ở **8/9** cặp. Ví dụ, iTransformer trên PAM: accuracy 67.82 → **77.54** |

### 5.4. Những điểm cần lưu ý

- **Không phải lúc nào cũng tốt hơn.** Ví dụ, TimeMixer + OPERA kém hơn vanilla trên USHCN 24→12 tháng (MSE 0.659 → 0.752) và P19 (AUROC 75.65 → 68.49; kết quả dao động rất mạnh giữa các seeds).
- **Có thể giảm hiệu năng trên dữ liệu clean.** Trong severity benchmark, clean MSE tăng hơn 5% ở **16/74** tổ hợp. Cả 16 đều dùng regular-grid backbones, như DLinear và TMix.
- **Mức cải thiện rất lớn có thể do vanilla quá kém.** Ví dụ, iTransformer trên NOAA ISD giảm 97.8% MSE, nhưng error trung bình của vanilla khi drop tăng tới 16,514% so với clean.
- **Chưa biết mỗi cơ chế đóng góp bao nhiêu.** PDF chưa có ablation để tách augmentation và POSD. Các bảng kết quả cho kiểu drop chưa từng gặp khi train (unseen family) và chi phí tính toán cũng chưa có.

**Kết luận ngắn:** OPERA giảm error trong phần lớn các thí nghiệm với dữ liệu bị drop, rõ nhất khi mất cả biến. Cần thêm ablation để biết mức cải thiện đến từ cơ chế nào.
