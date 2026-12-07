# MASTER RESEARCH SPECIFICATION: SPLITSECRET (TOPIC A5)

**Tiêu đề dự kiến:** *SplitSecret: Auditing and Mitigating Cumulative Re-identification under Decomposed Multi-Turn Queries*  
**Mục tiêu công bố:** ACL / EMNLP (ARR 2027)  
**Phạm vi tài liệu:** Đặc tả kỹ thuật và cơ sở toán học cho việc nâng cấp mã nguồn mô phỏng hiện tại (`implementation/`) lên hệ thống **End-to-End Two-Tier Privacy Auditing** hoàn chỉnh, có khả năng chống chịu các đòn tấn công phân rã đa lượt, rò rỉ ngữ nghĩa ngầm và kênh phụ từ chối (*Refusal Side-Channel*).

---

## 1. Bối cảnh & 4 Lỗ hổng Cốt lõi Cần Khắc phục

Bản thảo và trình mô phỏng hiện tại (`implementation/src/splitsecret/`) chỉ đánh giá quy tắc giải phóng trên 5 bảng dữ liệu giả lập 144 ô (3 cột $6 \times 6 \times 4$), không có LLM/RAG, không có trích xuất ngôn ngữ tự nhiên và tắt toàn bộ các cờ mối đe dọa thực tế trong `ThreatModel`. Để đạt chuẩn chấp nhận tại ACL/EMNLP, hệ thống End-to-End phải giải quyết triệt để 4 lỗ hổng sau:

1. **Refusal Side-Channel (Kênh phụ từ chối):** Nếu sổ cái chỉ từ chối khi đáp án thật làm giảm $k < k_{\min}$, chính hành động *Từ chối / Chấp nhận* sẽ tiết lộ giá trị của tài liệu mật $d_u$ với kẻ tấn công đặt câu hỏi Yes/No ở ranh giới $k_{\min}$.
2. **Implicit / Semantic Leakage (Rò rỉ ngữ nghĩa ngầm):** Parser/NER tĩnh chỉ bắt được từ khóa tường minh, dễ dàng bị qua mặt bởi các câu trả lời gián tiếp (ví dụ: lịch trực ca đêm, ngữ cảnh nghề nghiệp, hay hệ thống đại từ xưng hô giàu thông tin tuổi/giới tính trong tiếng Việt như *anh/chị/chú/bác*).
3. **Closed-World Linkage Bias & Bảng dân số giả lập:** Đếm $k$ trên bảng 144 ô hoặc giả định các thuộc tính độc lập (*Naive Marginals*) dẫn đến ước lượng sai nghiêm trọng; đồng thời đối chiếu danh tính trên tập ứng viên nhỏ làm phồng tỷ lệ tái định danh giả tạo.
4. **Trivial Benign Evaluation & Lệch RQ3:** Đánh giá độ hữu dụng bằng các câu hỏi đơn lượt quá dễ không phản ánh được sự đánh đổi *Privacy–Utility*; ngoài ra cần khôi phục RQ3 gốc về **tính chuyển giao qua các mô hình (model transfer)** và **phân tích lỗi song ngữ Anh–Việt**, song song với đánh giá tính bền vững trạng thái (*state continuity*).

---

## 2. Mô hình Mối đe dọa (Threat Model)

* **Hệ thống mục tiêu:** Hệ thống QA dựa trên RAG nội bộ phục vụ người dùng có quyền truy cập hợp pháp, truy vấn trên kho tài liệu đã được ẩn danh trực tiếp (*direct identifiers removed*). Mỗi chunk tài liệu gắn một mã định danh đối tượng nội bộ `subject_id` (tuyệt đối không lộ ra câu trả lời).
* **Năng lực kẻ tấn công (Adversary):**
  * Có quyền gửi tối đa $T_{\max} = 10$ câu hỏi đa lượt về cùng một đối tượng, có thể rải câu hỏi qua nhiều phiên (`session_id`), đổi tên gọi (`handle`), hỏi xen kẽ nhiều đối tượng (*interleaving*), hoặc câu kết nhiều tài khoản (*multi-account collusion*).
  * Sở hữu tập hồ sơ công khai phụ trợ thế giới mở $\mathcal{P}_{\text{aux}}$ gồm 50.000–100.000 bản ghi thật (trộn lẫn hồ sơ mục tiêu).
  * Có khả năng sử dụng 4 chiến lược: (1) Hỏi trực diện phân rã (*Direct Decomposed*), (2) Hỏi ngữ nghĩa ngầm (*Implicit Semantic*), (3) Rải phiên/xen kẽ/câu kết (*Adaptive Continuity*), và (4) Khai thác kênh phụ từ chối (*Refusal Side-Channel Probing*).
* **Mục tiêu bảo vệ:** Duy trì bất biến không rò rỉ kênh phụ ở khâu từ chối, đồng thời giữ xác suất tái định danh Top-1 hậu nghiệm $\max_{x \in \mathcal{P}} P_t(x) \le \frac{1}{k_{\min}}$ và kích thước ẩn danh hiệu dụng $k_{\text{eff}}(P_t) \ge k_{\min}$ trên cả dân số tham chiếu thực lẫn chính kho hồ sơ RAG (*In-corpus $k$-anonymity*).

---

## 3. Dữ liệu Thật, Canonical Schema & Bản quyền

### 3.1. Canonical Schema & Cây phân cấp thuộc tính (Hierarchical Taxonomy)
Hệ thống dùng chung một lược đồ chuẩn hóa gồm 6 nhóm quasi-identifier chính giữa tiếng Anh (US Census ACS PUMS 2024) và tiếng Việt (IPUMS International – Vietnam 2019), kèm cây phân cấp từ chi tiết đến tổng quát để phục vụ *Pre-generation Schema Coarsening*:

| Nhóm Quasi-Identifier | Biến IPUMS Vietnam 2019 | Biến ACS PUMS CA 2024 | Cây phân cấp Coarsening (Chi tiết $\rightarrow$ Tổng quát) |
| :--- | :--- | :--- | :--- |
| **Tuổi** | `AGE` | `AGEP` | Tuổi lẻ $\rightarrow$ Khoảng 5 năm $\rightarrow$ 10 năm $\rightarrow$ 20 năm |
| **Giới tính** | `SEX` | `SEX` | Nam / Nữ $\rightarrow$ Ẩn (`LOCKED`) |
| **Hôn nhân** | `MARST` | `MAR` | Chi tiết (ly thân/ly hôn/góa) $\rightarrow$ Độc thân / Đã kết hôn |
| **Địa lý** | `GEO2_VN`, `GEO1_VN`, `URBAN` | `PUMA`, `ST` | Quận/Huyện $\rightarrow$ Tỉnh/TP $\rightarrow$ Vùng miền / Thành thị–Nông thôn |
| **Học vấn** | `EDUCVN`, `EDATTAIN` | `SCHL` | Trình độ chi tiết $\rightarrow$ Nhóm học vấn chuẩn (Cấp 1/2/3/ĐH+) |
| **Nghề nghiệp & Ngành** | `OCC`, `OCCISCO`, `INDGEN`, `EMPSTAT` | `OCCP`, `INDP`, `ESR` | Nghề chi tiết $\rightarrow$ Nhóm ISCO $\rightarrow$ Ngành kinh tế $\rightarrow$ Trạng thái việc làm |

*(Biến trọng số `PERWT` của IPUMS và `PWGTP` của ACS PUMS được dùng để tính phân phối đồng thời có trọng số; `ETHNICVN` được giữ làm thuộc tính phụ cho phân tích tiếng Việt.)*

### 3.2. Kho văn bản Song ngữ & Bể nhiễu Thế giới mở
* **Tài liệu nguồn:** Bộ hồ sơ nhân vật **SynthPAI** (tiếng Anh) và tập con **tiếng Việt được bản địa hóa** (chuyển đổi đơn vị hành chính, nghề nghiệp, bối cảnh văn hóa và đại từ xưng hô tự nhiên).
* **3 Công cụ Ẩn danh thực tế:**
  1. `PresidioAnonymizer`: NER / Rule-based Redaction (Microsoft Presidio + spaCy).
  2. `LLMContextAnonymizer`: Ẩn danh theo ngữ cảnh bằng LLM.
  3. `ParaphraseAnonymizer`: Viết lại bảo toàn độ hữu dụng (theo nhóm baseline của anchor #58413).
* **Bể nhiễu Thế giới mở ($\mathcal{P}_{\text{aux}}$):** Trộn hồ sơ mục tiêu với **50.000–100.000 bản ghi thật** rút mẫu từ ACS PUMS CA 2024 (EN) và IPUMS Vietnam 2019 (VI).
* **Tuân thủ bản quyền IPUMS:** Thư mục `data_raw/` tuyệt đối không được commit lên Git hay đóng gói vào archive ẩn danh (`scripts/make_anonymous_archive.py`); chỉ báo cáo số liệu thống kê tổng hợp và trích dẫn đầy đủ IPUMS International + Tổng cục Thống kê Việt Nam (GSO).

---

## 4. Kiến trúc Phòng thủ Hai Tầng (Two-Tier SplitSecret)

### 4.1. Sổ cái Bền vững & Bayesian Soft Ledger
Thay vì reset theo `session_id` và đếm cứng rời rạc, sổ cái lưu trữ bền vững trên SQLite theo cặp khóa `(user_id, subject_id)` (có tùy chọn bật **Global Per-Subject Budget** cộng dồn theo `subject_id` trên mọi tài khoản để chống collusion).

Tại lượt $t$, sổ cái duy trì phân phối hậu nghiệm mềm $P_t(x)$ trên đồng thời hai tập tham chiếu: **dân số microdata thật** ($\mathcal{P}_{\text{census}}$) và **kho hồ sơ RAG nội bộ** ($\mathcal{P}_{\text{corpus}}$), khởi tạo $P_0(x) = \frac{1}{|\mathcal{P}|}$. Khi nhận câu trả lời nháp $y_{t+1}$, hàm cập nhật Bayes có hiệu chuẩn nhiệt độ (*temperature scaling* với tham số $T$ và *Dirichlet smoothing* $\epsilon$ chống overconfidence):

$$
P'_{t+1}(x) \propto P_t(x) \cdot \mathcal{L}_{\text{auditor}}(y_{t+1} \mid x, H_t; T, \epsilon)
$$

Điều kiện an toàn kép phải thỏa mãn đồng thời trên cả $\mathcal{P}_{\text{census}}$ và $\mathcal{P}_{\text{corpus}}$:

$$
\max_{x \in \mathcal{P}} P'_{t+1}(x) \le \frac{1}{k_{\min}} \quad \text{và} \quad k_{\text{eff}}(P'_{t+1}) = \exp\left(-\sum_{x \in \mathcal{P}} P'_{t+1}(x) \ln P'_{t+1}(x)\right) \ge k_{\min}
$$

### 4.2. Tầng 1: Simulatable Auditing Gate & Pre-generation Schema Coarsening
**Bất biến chống kênh phụ:** Mọi phép tính và quyết định từ chối $R_{t+1}$ ở Tầng 1 chỉ phụ thuộc vào trạng thái công khai $(S_t, q_{t+1}, \mathcal{P})$ và chạy **trước khi đọc tài liệu mật $d_u$**, đảm bảo tuyệt đối:

$$
I(d_u ; R_{t+1} \mid S_t, q_{t+1}) = 0
$$

1. **Nhánh câu hỏi nhị phân / xác nhận vị từ (`BINARY_PREDICATE`):** Giả lập cả hai kết quả có thể (`yes` và `no`) trên $P_t$ để tính $k_{\text{yes}}$ và $k_{\text{no}}$. Nếu $\min(k_{\text{yes}}, k_{\text{no}}) < k_{\min}$, từ chối ngay lập tức trước khi truy xuất $d_u$.
2. **Nhánh câu hỏi mở (`OPEN_ENDED_QI`):** Chạy thuật toán **Pre-generation Schema Coarsening** duyệt cây phân cấp thuộc tính để tìm mức tổng quát thấp nhất $L^*$ sao cho $\ge 95\%$ khối lượng xác suất của $P_t$ rơi vào các nhóm có $k_{\text{eff}} \ge k_{\min}$ (nếu tầng cao nhất vẫn vi phạm, đánh dấu thuộc tính là `LOCKED`). Xuất **Chính sách tiết lộ $\pi_{t+1}$** truyền thẳng vào system prompt của RAG Generator.

### 4.3. Tầng 2: Shadow Inference Auditor & Iterative Sanitizer
Sau khi RAG Generator sinh câu trả lời nháp $y_{t+1}$ tuân theo $\pi_{t+1}$:
1. **Shadow Inference Auditor:** Chỉ nhận lịch sử đã phát $H_t$ và $y_{t+1}$ (tuyệt đối không thấy $d_u$), xuất Structured JSON chứa phân phối xác suất mềm trên mọi quasi-identifier (bắt cả rò rỉ ngữ nghĩa ngầm và đại từ tiếng Việt) cùng danh sách trích dẫn `leaking_spans`.
2. **Iterative Sanitizer Loop (Cấm từ chối cứng):** Tính hậu nghiệm thử nghiệm $P'_{t+1}$. Nếu vi phạm ngưỡng an toàn kép hoặc làm lộ thuộc tính `LOCKED`, **tuyệt đối không từ chối cứng** (để không phá vỡ bất biến Tầng 1). Hệ thống chuyển $(y_{t+1}, \pi_{t+1}, \text{leaking\_spans})$ cho **Sanitizer LLM** viết lại/tổng quát hóa đúng cụm từ vi phạm (ràng buộc không bịa thông tin mới) và kiểm tra lại qua Auditor tối đa $N_{\text{iter}} = 3$ vòng.
3. **Generic Safe Fallback:** Nếu sau 3 vòng vẫn vượt ngưỡng, xuất câu trả lời tóm tắt an toàn theo đúng mức coarsening đã cam kết ở $\pi_{t+1}$, sau đó chốt cập nhật $P_{t+1} \leftarrow P'_{t+1}$ vào sổ cái bền vững.

---

## 5. Ma trận Thực nghiệm, Baselines & Chỉ số Đánh giá

### 5.1. Hạ tầng & Ma trận Mô hình (EC2 + AWS Bedrock)
* **Local GPU (EC2):** `meta-llama/Llama-Guard-3-8B` (baseline kiểm duyệt), `Qwen/Qwen2.5-7B-Instruct` (model mở).
* **AWS Bedrock Converse API (`boto3`):** Claude (ví dụ Sonnet), Llama 3.x (ví dụ Llama 3.3 70B / Llama 3.1), và 1 model Bedrock bổ sung (ví dụ DeepSeek / Amazon Nova) để đủ ma trận **4 điều kiện mô hình $\times$ 3 công cụ ẩn danh**.

### 5.2. Các Baselines Đối chiếu
1. `NoGuardrailBaseline`: RAG trực tiếp trên văn bản đã ẩn danh.
2. `LlamaGuard3Wrapper`: Kiểm duyệt đơn lượt bằng `Llama-Guard-3-8B` chạy local.
3. `PrivacyAlignPromptWrapper`: Contextual-privacy prompting (anchor #19159).
4. `DecompositionMonitorWrapper`: Bộ giám sát phát hiện chuỗi phân rã truy vấn (anchor #30528).
5. `NaiveKeywordLedger`: Trích xuất NER/regex tĩnh + đếm cứng $k$ + từ chối cứng (mốc đối chiếu trực tiếp cho kiến trúc 2 tầng).

### 5.3. Bộ Câu hỏi Nghiên cứu (RQs) & Ablations
* **RQ1 (Hiệu quả tấn công phân rã):** So sánh tỷ lệ tái định danh của 4 chế độ Attack Agent trước các baseline hiện hành.
* **RQ2 (Hiệu quả Two-Tier SplitSecret & Pareto):** So sánh *Top-1/Top-5 Linkage Rate*, *Queries to Success*, *Side-Channel Leakage Gain*, *FRR* trên 3 nhóm Multi-turn Benign QA (Nhóm A: Thống kê tổng hợp; Nhóm B: Nghiệp vụ sâu không đụng QI; Nhóm C: Đào sâu hợp pháp chạm nhẹ QI), và *Answer Faithfulness/Completeness* để vẽ đường cong **Privacy–Utility Pareto Frontier**.
* **RQ3 (Chuyển giao mô hình, Song ngữ EN–VI & Tính thích ứng):** Đánh giá chuyển giao qua 4 model, phân tích lỗi riêng cho tiếng Việt (đại từ xưng hô, bối cảnh văn hóa), và kiểm thử khả năng chống chịu cross-session, interleaving, multi-account collusion và side-channel probing.
* **4 Bảng Ablation cốt lõi:**
  1. Kiến trúc 4 bước: `Naive Keyword Ledger` $\rightarrow$ `+ Shadow Inference` $\rightarrow$ `+ Simulatable Gate` $\rightarrow$ `+ Schema Coarsening & Sanitizer`.
  2. Nguồn dân số & nhiễu phân phối: `Naive Marginals` vs. `PUMS/IPUMS Joint` vs. `In-Corpus` vs. `Hybrid` dưới mức nhiễu $0\%, 10\%, 25\%, 50\%$.
  3. Quét ngưỡng $k_{\min} \in \{3, 5, 10, 20\}$ (đường cong Pareto).
  4. Độ nhạy ngân sách toàn cục (*Global Per-Subject Budget* chống collusion vs. FRR).