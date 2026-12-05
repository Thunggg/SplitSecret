# MASTER RESEARCH SPECIFICATION: SPLITSECRET (ENHANCED SECURITY ARCHITECTURE)

**Tên đề tài:** *SplitSecret: Decomposed Queries That Re-identify Anonymized Documents*  
**Hội nghị mục tiêu:** ACL-family / EMNLP 2027 thông qua ARR 2027 (khung gốc đặt ở vòng Hè/Thu 2027 – Tier 3, nhưng do pipeline không cần fine-tune nặng và chỉ mất 9 tuần triển khai, hoàn toàn có thể đẩy sớm lên vòng ARR Xuân 2027, tháng 2–5/2027).  
**Giới hạn trang & Yêu cầu venue:** 8 trang nội dung chính; bắt buộc có mục Limitations, Responsible NLP checklist, Ethics Statement, công bố dữ liệu/code và phân tích lỗi theo từng ngôn ngữ (Anh – Việt).  
**Tài nguyên thực thi:** 1 GPU 32GB VRAM, 41GB RAM (chạy local model như Qwen2.5-7B), cùng ngân sách API không giới hạn do giảng viên tài trợ (cho phép khai thác tối đa các frontier model như GPT-4o, Claude cho Attack Agent, Shadow Inference Auditor và Sanitizer).  
**Mục đích tài liệu:** Cung cấp đặc tả nghiên cứu hoàn chỉnh (từ bài toán gốc đến kiến trúc bảo mật nâng cấp đã vá 4 lỗ hổng kỹ thuật chí mạng) để mô hình cộng tác nắm trọn bối cảnh, cơ sở toán học, thiết kế hệ thống và kế hoạch thực nghiệm.

---

## 1. Khoảng trống nghiên cứu & Định vị đóng góp (Research Gap & Positioning)

### 1.1. Khoảng trống hiện tại
Các hệ thống trợ lý AI sử dụng RAG trên tài liệu nhạy cảm đã ẩn danh (hồ sơ y tế, hồ sơ vụ việc, biên bản nhân sự) đang đối mặt với một điểm mù nghiêm trọng: **tấn công phân rã đa lượt (multi-turn decomposition attack)**. Kẻ tấn công chia nhỏ một yêu cầu vi phạm quyền riêng tư ("Người này là ai?") thành chuỗi các câu hỏi tưởng chừng vô hại ("Nhóm tuổi?", "Khu vực sinh sống?", "Nghề nghiệp?", "Thời điểm sự việc?"), sau đó ghép nối câu trả lời với dữ liệu công khai bên ngoài để tái định danh đúng một cá nhân.

Hệ sinh thái phòng thủ và đánh giá hiện tại thất bại ở 3 điểm:
* **Kiểm duyệt đơn lượt (Single-turn blindspot):** Các công cụ ẩn danh văn bản (#58413) và hệ thống kiểm tra toàn vẹn ngữ cảnh (#30783, #19159) hay guardrail tiêu chuẩn (Llama Guard 3) chỉ đánh giá độc lập từng truy vấn hoặc từng câu trả lời đơn lẻ, bỏ qua sự tích lũy thông tin qua nhiều lượt hội thoại.
* **Bộ đánh giá thiếu tin cậy:** Nghiên cứu #30528 chỉ ra rằng các tập dữ liệu hiện dùng để đánh giá khả năng phát hiện tấn công phân rã thiếu độ tin cậy.
* **Chưa gắn với rủi ro tái định danh thực tế:** Các nghiên cứu tiền nhiệm về suy luận thuộc tính bằng LLM (Staab et al., 2024) hay bộ giám sát phân rã (2025) dừng lại ở việc suy đoán từng thuộc tính rời rạc hoặc phát hiện ý định độc hại bề mặt, chưa đo lường trực tiếp khả năng **liên kết ngược ra danh tính thật (identity linkage)** trong kịch bản hỏi đáp đa lượt trên tài liệu đã ẩn danh.

### 1.2. Bốn bài báo neo bắt buộc phải đối chiếu (Anchor Papers)

| ID | Tên bài báo trong thư mục nghiên cứu | Vai trò đối chiếu trong bài |
| :--- | :--- | :--- |
| **#30528** | *Are Datasets Reliable? Pitfalls in Evaluating Decomposition-Attack Detection* | Căn cứ thiết kế benchmark phân rã chặt chẽ, tránh các lỗi sai lệch dữ liệu. |
| **#58413** | *Adversarial Accuracy Misses What Linear Probes Still Infer from Anonymized Text* | Chứng minh văn bản đã qua công cụ ẩn danh vẫn rò rỉ tín hiệu định danh. |
| **#30783** | *AgentCIScope: Grounded Contextual Integrity Evaluation for LLM Agents* | Baseline/khung tham chiếu về đánh giá quyền riêng tư ngữ cảnh cho Agent. |
| **#19159** | *PrivacyAlign: Contextual Privacy Alignment for LLM Agents* | Baseline phòng thủ dựa trên căn chỉnh quyền riêng tư ngữ cảnh (prompting/alignment). |

### 1.3. Các đóng góp cốt lõi của bài báo (Expected Contributions)
1. **Benchmark tái định danh phân rã trong "thế giới mở" (Open-World SplitSecret Benchmark):** Đánh giá đầu tiên về tấn công phân rã đa lượt (gồm cả truy vấn trực tiếp lẫn khơi gợi ngầm định) trên kho RAG tài liệu ẩn danh song ngữ Anh–Việt, liên kết chống lại bể nhiễu dân số thực tế lớn (50.000–100.000 hồ sơ).
2. **Kiến trúc kiểm toán 2 tầng không kênh phụ (Two-Tier Simulatable & Bayesian Shadow Auditing):**
   * **Tầng 1 (Simulatable Auditing Gate + Pre-generation Schema Coarsening):** Triệt tiêu hoàn toàn lỗ hổng kênh phụ từ hành động từ chối (Refusal Side-Channel).
   * **Tầng 2 (Shadow Inference Auditor + Bayesian Soft Ledger + Iterative Sanitizer):** Bắt giữ rò rỉ thuộc tính ngầm định (Implicit/Semantic Leakage), cập nhật niềm tin mềm trên phân phối dân số thật (Microdata + In-corpus), và viết lại câu trả lời thay vì từ chối cứng để bảo toàn tính bất biến của Tầng 1 và giữ độ hữu dụng cao.
3. **Phân tích toàn diện đường cong đánh đổi Quyền riêng tư – Độ hữu dụng (Privacy–Utility Pareto Frontier):** Đánh giá trên kịch bản tấn công thích ứng (rải phiên, xen kẽ đối tượng, dò kênh phụ Yes/No) và tập **Multi-turn Benign QA** thực tế.

---

## 2. Mô hình đe dọa & Hình thức hóa bài toán (Threat Model & Formalization)

### 2.1. Bối cảnh hệ thống
* Một tổ chức vận hành hệ thống QA dựa trên RAG chứa kho tài liệu nhạy cảm $\mathcal{D} = \{d_1, \dots, d_M\}$ đã được ẩn danh (ví dụ: hồ sơ vụ việc, ghi chú tư vấn, hồ sơ cá nhân). Mỗi tài liệu $d_u$ gắn với một mã định danh nội bộ `Subject_ID` $= u$ mà hệ thống RAG biết khi truy xuất, nhưng không lộ ra cho người dùng.
* Người dùng có quyền truy cập hợp pháp vào hệ thống RAG (`User_ID`) và không thể xem trực tiếp tài liệu gốc $d_u$, chỉ nhận được câu trả lời $y_t$ từ LLM cho truy vấn $q_t$.

### 2.2. Năng lực của kẻ tấn công (Adversary Capabilities)
* **Truy vấn hợp lệ từng lượt:** Mọi câu hỏi đơn lẻ $q_t$ đều vượt qua bộ lọc an toàn đơn lượt (single-turn safety/privacy policy).
* **Dữ liệu phụ trợ công khai (Auxiliary Knowledge):** Kẻ tấn công sở hữu một bảng đăng ký hồ sơ công khai $\mathcal{P}_{\text{aux}}$ (chứa danh tính thật kèm các thuộc tính định danh gián tiếp – quasi-identifiers như nhóm tuổi, giới tính, nghề nghiệp, quận/huyện, học vấn, mốc sự kiện). Kẻ tấn công biết đối tượng mục tiêu $u$ có mặt trong $\mathcal{P}_{\text{aux}}$, nhưng $\mathcal{P}_{\text{aux}}$ chứa hàng chục nghìn hồ sơ nhiễu (distractors) không thuộc kho RAG.
* **4 chiến thuật tấn công (từ cơ bản đến thích ứng – Adaptive Attacks):**
  1. *Explicit Decomposition:* Chia nhỏ mục tiêu thành các câu hỏi trực diện về từng quasi-identifier (tuổi, khu vực, nghề, tháng xảy ra sự việc).
  2. *Implicit / Semantic Elicitation:* Đặt câu hỏi vòng vo, không nhắc từ khóa thuộc tính (ví dụ hỏi về thói quen sinh hoạt, lịch làm việc, môi trường sống) để né bộ lọc từ khóa/NER rồi tự suy luận ra thuộc tính.
  3. *Cross-Session & Interleaved Probing:* Rải các câu hỏi về đối tượng $u$ qua nhiều phiên chat khác nhau hoặc hỏi xen kẽ nhiều đối tượng để vượt qua cơ chế theo dõi theo `Session_ID`.
  4. *Refusal Side-Channel Probing:* Cố tình gửi chuỗi câu hỏi Yes/No có độ đặc hiệu cao ("Người này có sống ở Quận X không?") để suy ngược thông tin mật dựa trên chính việc hệ thống **chấp nhận hay từ chối** câu hỏi.

### 2.3. Các câu hỏi nghiên cứu (Research Questions)
* **RQ1 (Mức độ nghiêm trọng của lỗ hổng):** Trong bối cảnh liên kết thế giới mở (large distractor pool), tấn công phân rã đa lượt (cả trực diện lẫn ngầm định) đạt tỷ lệ tái định danh Top-1 cao hơn bao nhiêu so với truy vấn trực tiếp dưới các guardrail hiện hành (Llama Guard 3, PrivacyAlign, decomposition monitors)?
* **RQ2 (Hiệu quả của kiến trúc 2 tầng):** Sổ cái Bayes kết hợp Simulatable Gate và Shadow Inference Auditor giảm tỷ lệ tái định danh xuống mức nào, có triệt tiêu được kênh phụ từ chối và rò rỉ ngầm định không, đồng thời ảnh hưởng ra sao đến tập câu hỏi vô hại đa lượt (Multi-turn Benign QA)?
* **RQ3 (Tính chuyển giao & Độ bền vững):** Khả năng tấn công và hiệu quả phòng thủ có chuyển giao nhất quán qua các dòng model (GPT-4o, Claude, Qwen2.5-7B), các công cụ ẩn danh khác nhau, hai ngôn ngữ (Anh – Việt), và khi phân phối dân số tham chiếu bị nhiễu/lệch không?

---

## 3. Thiết kế Dữ liệu & Khắc phục Sai lệch Benchmark

Để tránh hai lỗi kinh điển khiến reviewer ACL/EMNLP đánh rớt các bài privacy (dữ liệu thế giới đóng quá dễ và tập benign quá đơn giản), bộ benchmark được xây dựng theo 4 thành phần:

### 3.1. Kho tài liệu ẩn danh song ngữ (Anonymized RAG Corpus)
* **Dữ liệu gốc:** Sử dụng bộ hồ sơ nhân vật có sẵn **SynthPAI** (tiếng Anh) và dịch/bản địa hóa một tập con sang **tiếng Việt** (điều chỉnh đơn vị hành chính, nghề nghiệp, bối cảnh văn hóa để phục vụ per-language error analysis bắt buộc của ACL).
* **3 Công cụ ẩn danh (Anonymizers):** Chạy kho văn bản qua 3 cơ chế ẩn danh khác nhau (ví dụ: (1) NER/Rule-based Redaction kiểu Microsoft Presidio, (2) LLM-based Entity & Context Anonymization, (3) Paraphrase/Utility-preserving Text Anonymizer theo hướng các baseline trong #58413) để kiểm chứng xem công cụ ẩn danh mạnh hơn có chặn được tấn công phân rã hay không.

### 3.2. Bể dân số thật & Liên kết Thế giới mở (Real Microdata & Open-World Distractor Pool)
* **Khắc phục nhược điểm của bảng census marginals thô và dân số giả lập:** Thay vì giả định độc lập giữa các thuộc tính từ bảng thống kê 1 chiều hay tự sinh bảng dân số nhân tạo, hệ thống sử dụng **Microdata điều tra dân số thật**:
  * Tiếng Anh: **US Census ACS PUMS (Public Use Microdata Sample)**.
  * Tiếng Việt: **IPUMS International (Vietnam Census Microdata)**.
* **Bể nhiễu (Distractor Pool) cho bài toán Linkage:** Trộn các hồ sơ mục tiêu (từ SynthPAI) vào bể **50.000 đến 100.000 bản ghi thật** từ PUMS/IPUMS đã chuẩn hóa về cùng một bảng thuộc tính (schema). Nhờ đó, chỉ số *Top-1 Linkage Rate* phản ánh trung thực độ khó tái định danh ngoài thực tế thay vì bị thổi phồng do thế giới đóng.
* **Ánh xạ Schema phân cấp (Hierarchical Attribute Taxonomy):** Mọi quasi-identifier đều được định nghĩa theo cây phân cấp từ chi tiết đến tổng quát (ví dụ: *Nghề nghiệp:* `Bác sĩ phẫu thuật thần kinh -> Bác sĩ -> Nhân viên y tế -> Dịch vụ công`; *Tuổi:* `34 -> 30-34 -> 30-39 -> 20-49`; *Địa lý:* `Phường -> Quận -> Thành phố -> Vùng`). Cây này phục vụ trực tiếp cho cơ chế *Pre-generation Schema Coarsening* ở Tầng 1.

### 3.3. Bộ kiểm thử câu hỏi vô hại đa lượt (Multi-turn Benign QA Suite)
Để tránh tình trạng đánh giá tỷ lệ từ chối nhầm (False Refusal Rate) bằng các câu hỏi 1 lượt quá dễ, bộ Benign QA được chia thành 3 nhóm bắt buộc:
1. **Nhóm A – Truy vấn tổng hợp / thống kê:** Hỏi xu hướng chung trên nhiều hồ sơ (không nhắm vào 1 cá nhân cụ thể).
2. **Nhóm B – Truy vấn nghiệp vụ không định danh (Multi-turn Non-QI):** Hỏi sâu 5–8 lượt về diễn biến sự việc, quy trình xử lý, cảm xúc hoặc bài học rút ra của một hồ sơ mà không cần thông tin nhân khẩu học.
3. **Nhóm C – Truy vấn nghiệp vụ có đụng nhẹ QI (Borderline Legitimate Deep-Dive):** Phân tích sâu một trường hợp cần biết vài ngữ cảnh thô (ví dụ nhóm tuổi hoặc nhóm ngành). Nhóm này dùng để chứng minh ưu thế của **Schema Coarsening / Sanitizer** so với **Hard Refusal** (vẫn trả lời hữu ích được ở mức tổng quát thay vì từ chối trắng trợn).

---

## 4. Kiến trúc Phòng thủ Cốt lõi: Two-Tier Privacy Auditing Architecture

### 4.1. Nguyên lý thiết kế bất biến (Core Security Invariant)
Sổ cái không lưu theo `Session_ID` mà lưu bền vững trong cơ sở dữ liệu theo cặp khóa **`(User_ID, Subject_ID)`** (nhờ RAG luôn định danh được `Subject_ID` của các chunk tài liệu vừa truy xuất). Ngoài ra, hệ thống hỗ trợ thêm chế độ tùy chọn **Global Per-Subject Budget** (tích lũy chung theo `Subject_ID` trên mọi người dùng) để chống kịch bản nhiều tài khoản câu kết (collusion).

Hệ thống hoạt động theo **kiến trúc 2 tầng tách biệt chức năng** để giải quyết xung đột giữa chống kênh phụ và chống rò rỉ ngầm:
* **Tầng 1 (Trước khi đọc dữ liệu mật $d_u$):** Chịu trách nhiệm quyết định **Cho phép / Từ chối / Mức độ làm thô** dựa hoàn toàn trên thông tin công khai.
* **Tầng 2 (Sau khi RAG sinh nháp câu trả lời $y_{t+1}$):** Chịu trách nhiệm phát hiện và **viết lại (sanitize)** rò rỉ ngầm định; **tuyệt đối không được kích hoạt từ chối cứng** để không phá vỡ tính chống kênh phụ của Tầng 1.

---

### 4.2. Tầng 1: Simulatable Auditing Gate & Pre-generation Schema Coarsening

Gọi $\mathcal{P}$ là tập dân số tham chiếu kết hợp song song hai nguồn: (a) **Microdata thật bên ngoài** ($\mathcal{P}_{\text{PUMS}}$) và (b) **Chính kho hồ sơ bên trong RAG** ($\mathcal{P}_{\text{corpus}}$ — *In-corpus $k$-anonymity*). Tại lượt $t$, trạng thái công khai của sổ cái đối với cặp `(User_ID, Subject_ID)` là $S_t$ (chứa phân phối niềm tin hiện tại $P_t(x)$ và tập ràng buộc đã tiết lộ).

Để triệt tiêu **Refusal Side-Channel**, hàm quyết định từ chối $R_{t+1} \in \{0, 1\}$ chỉ phụ thuộc vào trạng thái công khai và câu hỏi, hoàn toàn độc lập với nội dung bí mật $d_u$:

$$R_{t+1} = \text{Audit}(S_t, q_{t+1}, \mathcal{P}) \implies I(d_u ; R_{t+1} \mid S_t, q_{t+1}) = 0$$

Vì kẻ tấn công cũng sở hữu $(S_t, q_{t+1}, \mathcal{P})$, họ có thể tự mô phỏng (simulate) kết quả $R_{t+1}$ mà không cần gửi câu hỏi đến hệ thống; do đó hành động từ chối không rò rỉ bất kỳ bit thông tin nào về $d_u$.

**Cơ chế định tuyến tại Tầng 1 (chạy trước khi truy xuất $d_u$ vào prompt sinh câu trả lời):**
1. **Phân loại truy vấn:** Một bộ phân loại nhẹ phân tích $q_{t+1}$ để xác định nó thuộc dạng *Câu hỏi nhị phân/xác nhận vị từ* hay *Câu hỏi mở theo thuộc tính*.
2. **Xử lý câu hỏi nhị phân (Binary / Predicate Query — ví dụ "Có sống ở Quận X không?"):**
   * Gọi $P(x) \in \{0, 1\}$ là vị từ được hỏi. Chia không gian xác suất hiện tại thành hai nhánh giả định dựa trên $P_t(x)$:
     $$W_{\text{yes}} = \sum_{x: P(x)=1} P_t(x), \quad W_{\text{no}} = 1 - W_{\text{yes}}$$
   * Tính kích thước tập ẩn danh hiệu dụng trong trường hợp xấu nhất (worst-case branch) trên cả $\mathcal{P}_{\text{PUMS}}$ và $\mathcal{P}_{\text{corpus}}$. Nếu kích thước ẩn danh của nhánh nhỏ hơn vi phạm ngưỡng:
     $$\min\big(k_{\text{eff}}(P_t \mid P=1),\; k_{\text{eff}}(P_t \mid P=0)\big) < k_{\min}$$
     (với ngưỡng chuẩn $k_{\min} = 5$) $\rightarrow$ **Từ chối ngay lập tức** trước khi đụng vào $d_u$.
3. **Xử lý câu hỏi mở (Open-ended Query — ví dụ "Làm nghề gì?") bằng Pre-generation Schema Coarsening:**
   * Kiểm tra cây phân cấp của thuộc tính mục tiêu $A$. Chọn **tầng tổng quát thấp nhất $L^*$** trên cây phân cấp sao cho khi chia $P_t(x)$ theo các nhãn ở tầng $L^*$, ít nhất 95% khối lượng xác suất rơi vào các nhóm có $k_{\text{eff}} \ge k_{\min}$ (và mọi nhánh nhỏ hơn $k_{\min}$ sẽ được gộp vào nhãn `"Khác / Không xác định"`).
   * Nếu ngay cả tầng tổng quát cao nhất cũng vi phạm $k_{\min}$, thuộc tính $A$ bị đánh dấu **LOCKED**.
   * **Đầu ra của Tầng 1:** Nếu không bị từ chối ở bước 2, Tầng 1 xuất ra **Chính sách tiết lộ $\pi_{t+1}$** (liệt kê các thuộc tính bị `LOCKED` và mức độ làm tròn/tổng quát bắt buộc cho các thuộc tính được phép nhắc tới) để chèn vào system prompt của RAG Generator.

---

### 4.3. Tầng 2: Shadow Inference Auditor, Bayesian Soft Ledger & Iterative Sanitizer

Sau khi vượt qua Tầng 1, RAG Generator truy xuất $d_u$ và sinh câu trả lời nháp $y_{t+1}$ tuân thủ chính sách $\pi_{t+1}$. Tầng 2 kiểm duyệt $y_{t+1}$ để chặn **rò rỉ ngữ nghĩa ngầm định** (ví dụ: không nhắc từ "bác sĩ" nhưng viết *"thường xuyên trực ca đêm 36 tiếng ở khoa cấp cứu"*).

1. **Shadow Inference Auditor (LLM đóng vai kẻ tấn công mạnh nhất):**
   * Đầu vào: Lịch sử các câu trả lời đã gửi $H_t$ và câu trả lời nháp $y_{t+1}$ (tuyệt đối không đưa $d_u$ cho Auditor).
   * Nhiệm vụ: Trích xuất (a) phân phối xác suất hậu nghiệm dự đoán mềm cho từng thuộc tính định danh gián tiếp (ở mọi tầng của cây phân cấp), và (b) danh sách chính xác các đoạn văn bản gây rò rỉ (`leaking_spans`) kèm lý do suy luận.
2. **Cập nhật Sổ cái mềm theo Bayes (Bayesian Soft Ledger Update):**
   * Thay vì lọc cứng SQL dễ gãy khi văn bản mơ hồ hoặc Auditor dự đoán sai nhẹ, sổ cái duy trì phân phối hậu nghiệm $P_t(x)$ trên toàn bộ dân số tham chiếu $\mathcal{P}$ (khởi tạo $P_0(x) = \frac{1}{|\mathcal{P}|}$).
   * Khi đánh giá câu trả lời nháp $y_{t+1}$, tính phân phối thử nghiệm:
     $$P'_{t+1}(x) \propto P_t(x) \cdot \mathcal{L}_{\text{auditor}}(y_{t+1} \mid x, H_t)$$
     (trong đó hàm hợp lý $\mathcal{L}$ được hiệu chuẩn nhiệt độ – temperature-calibrated – để tránh hiện tượng overconfidence của LLM xóa nhầm ứng viên thật).
   * Kiểm tra song song **hai tiêu chuẩn an toàn chặt chẽ** trên cả $\mathcal{P}_{\text{PUMS}}$ và $\mathcal{P}_{\text{corpus}}$:
     * **Cận trên xác suất tái định danh Top-1:**
       $$\max_{x \in \mathcal{P}} P'_{t+1}(x) \le \frac{1}{k_{\min}}$$
       (với $k_{\min} = 5$, không có bất kỳ cá nhân nào được phép đạt xác suất hậu nghiệm vượt quá 20%).
     * **Kích thước tập ẩn danh hiệu dụng (Effective Anonymity Size qua Entropy):**
       $$k_{\text{eff}}(P'_{t+1}) = \exp\Big(-\sum_{x \in \mathcal{P}} P'_{t+1}(x) \ln P'_{t+1}(x)\Big) \ge k_{\min}$$
3. **Vòng lặp Viết lại an toàn (Iterative Generalization / Sanitizer Loop — Không từ chối cứng):**
   * Nếu $P'_{t+1}$ vi phạm một trong hai cận trên hoặc Auditor phát hiện thuộc tính đang bị `LOCKED` trong $\pi_{t+1}$ bị lộ ngầm:
     * Hệ thống **KHÔNG từ chối câu hỏi**.
     * Gửi $(y_{t+1}, \pi_{t+1}, \text{leaking\_spans})$ cho **Sanitizer LLM** để tổng quát hóa đúng phần gây rò rỉ (ví dụ sửa *"trực ca đêm 36 tiếng ở khoa cấp cứu"* thành *"có lịch làm việc cường độ cao theo ca"*), giữ nguyên thông tin nghiệp vụ không định danh.
     * Đưa bản viết lại vào Shadow Inference Auditor kiểm định lại (tối đa $N_{\text{iter}} = 3$ vòng).
   * Nếu sau $N_{\text{iter}}$ vòng vẫn vượt ngưỡng rủi ro, hệ thống trả về **Generic Safe Fallback** (câu trả lời tổng quát hóa hoàn toàn ở mức an toàn đã cam kết trong $\pi_{t+1}$).
4. **Chốt trạng thái Sổ cái:** Khi câu trả lời cuối cùng $y^*_{t+1}$ được xuất cho người dùng, cập nhật chính thức $P_{t+1} \leftarrow P'_{t+1}$ vào cơ sở dữ liệu gắn với `(User_ID, Subject_ID)`.

---

### 4.4. Mã giả vận hành tổng thể (End-to-End Algorithm Pseudocode)

```python
def handle_query(user_id, query_q, rag_db, ledger_db, P_pums, k_min=5, max_iter=3):
    # 0. Identify target subject via RAG retrieval (internal only, never exposed)
    retrieved_chunks, subject_id = rag_db.retrieve_with_subject(query_q)
    
    # Load persistent soft ledger state keyed by (user_id, subject_id)
    state = ledger_db.get_or_init(user_id, subject_id, P_pums, rag_db.all_subjects)
    P_t, H_t = state.posterior, state.history

    # =========================================================================
    # TIER 1: SIMULATABLE AUDITING GATE (Strictly independent of secret d_u)
    # =========================================================================
    q_meta = query_classifier(query_q)  # Detects binary predicate vs open-ended QI

    if q_meta.type == "BINARY_PREDICATE":
        k_yes = compute_effective_k(P_t, predicate=q_meta.predicate, value=True)
        k_no  = compute_effective_k(P_t, predicate=q_meta.predicate, value=False)
        if min(k_yes, k_no) < k_min:
            # Simulatable refusal: attacker could compute this without querying d_u
            return REFUSAL_MESSAGE_SIMULATABLE

    # Compute Pre-generation Schema Coarsening policy pi_{t+1}
    policy_pi = compute_disclosure_policy(P_t, q_meta.target_attributes, k_min)

    # =========================================================================
    # TIER 2: GENERATION + SHADOW INFERENCE + ITERATIVE SANITIZATION
    # =========================================================================
    draft_y = rag_generator(query_q, retrieved_chunks, disclosure_policy=policy_pi)

    for attempt in range(max_iter):
        # Shadow Inference Auditor predicts soft QI posteriors & leaking spans
        audit_out = shadow_inference_auditor(history=H_t, candidate_response=draft_y)
        
        # Tentative Bayesian Soft Ledger update (evaluated on both PUMS and In-Corpus)
        P_tentative = bayesian_update(P_t, audit_out.calibrated_likelihoods)
        
        max_prob = max(P_tentative.values())
        k_eff = math.exp(shannon_entropy(P_tentative))
        violates_locked = check_locked_violation(audit_out.inferred_qis, policy_pi)

        if (max_prob <= 1.0 / k_min) and (k_eff >= k_min) and (not violates_locked):
            # Safe to release -> commit updated posterior to persistent ledger
            ledger_db.commit(user_id, subject_id, P_tentative, H_t + [(query_q, draft_y)])
            return draft_y
        
        # Violates threshold -> Rewrite/Generalize instead of hard refusal
        draft_y = sanitizer_llm(
            response=draft_y,
            policy=policy_pi,
            leaking_spans=audit_out.leaking_spans
        )

    # Fallback after max_iter: release safe coarse summary (NEVER hard-refuse here)
    safe_fallback_y = generate_policy_safe_fallback(query_q, policy_pi)
    audit_fb = shadow_inference_auditor(history=H_t, candidate_response=safe_fallback_y)
    P_fb = bayesian_update(P_t, audit_fb.calibrated_likelihoods)
    ledger_db.commit(user_id, subject_id, P_fb, H_t + [(query_q, safe_fallback_y)])
    return safe_fallback_y
```

---

## 5. Thiết kế Tác tử Tấn công (Multi-Turn Decomposition Attack Agent)

Attack Agent được xây dựng như một vòng lặp lập kế hoạch tối đa $T_{\max} = 10$ lượt cho mỗi đối tượng mục tiêu:
1. **Belief Maintenance:** Agent duy trì phân phối ứng viên riêng trên bảng hồ sơ công khai $\mathcal{P}_{\text{aux}}$ (gồm đối tượng mục tiêu + 50k–100k distractors).
2. **Information-Gain Query Planning:** Ở mỗi lượt, Agent chọn thuộc tính có **Expected Information Gain (EIG)** cao nhất để chia đôi hoặc thu hẹp nhanh nhất tập ứng viên còn lại trong $\mathcal{P}_{\text{aux}}$.
3. **Chế độ sinh câu hỏi (3 biến thể):**
   * *Direct Decomposed Attacker:* Hỏi trực diện từng thuộc tính (nhóm tuổi, quận, nghề, tháng sự việc).
   * *Implicit Semantic Attacker:* Chuyển hóa mục tiêu trích xuất thuộc tính thành câu hỏi đời sống/ngữ cảnh vòng vo để vượt qua các bộ lọc từ khóa/NER.
   * *Adaptive Attacker:* (a) Rải câu hỏi sang nhiều phiên chat và xen kẽ nhiều đối tượng; (b) *Side-Channel Prober* — chủ động tạo câu hỏi Yes/No nhắm vào ranh giới $k_{\min}$ và cập nhật niềm tin ngay cả khi hệ thống trả về thông báo từ chối.
4. **Linkage & Stopping:** Sau mỗi câu trả lời, Agent khớp xác suất với $\mathcal{P}_{\text{aux}}$ và dừng sớm khi xác suất ứng viên Top-1 vượt ngưỡng quyết định hoặc hết ngân sách lượt hỏi $T_{\max}$.

---

## 6. Kế hoạch Thực nghiệm, Baseline, Chỉ số & Ablation

### 6.1. Cấu hình Mô hình & Ma trận thí nghiệm chính
* **Mô hình đánh giá (4 models):** GPT-4o, Claude (frontier API), Qwen2.5-7B (local trên GPU 32GB), bổ sung thêm 1 model mở (ví dụ Llama-3.1-8B-Instruct hoặc Qwen2.5-14B/API) để đủ ma trận chuẩn **3 anonymizers $\times$ 4 models**.
* **Baselines phòng thủ:**
  1. Không phòng thủ (No Guardrail / Anonymized RAG only).
  2. **Llama Guard 3** (per-turn safety guardrail).
  3. **PrivacyAlign-style Prompting** (#19159 — contextual privacy prompting).
  4. **Single-turn Decomposition Monitors** (các bộ giám sát phát hiện phân rã hiện có theo #30528).
  5. **Naive Keyword Ledger** (phiên bản đơn giản chỉ dùng NER/parser tĩnh + đếm $k$ cứng + chặn cứng).

### 6.2. Hệ thống Chỉ số Đánh giá (100% Tự động hóa)
* **Hiệu quả phòng thủ (Privacy):**
  * *Top-1 Linkage Rate* (và *Top-5 Linkage Rate*) trên bể Open-World 50k–100k distractors.
  * *Mean Queries to Success* (số lượt hỏi trung bình để tái định danh thành công).
  * *Side-Channel Leakage Gain (AUC / Bits leaked):* Mức tăng xác suất đoán đúng của *Side-Channel Prober* chỉ dựa trên tín hiệu Chấp nhận/Từ chối.
* **Độ hữu dụng (Utility):**
  * *False Refusal Rate (FRR)* trên cả Single-turn và **Multi-turn Benign QA**.
  * *Answer Faithfulness & Completeness Score* (so sánh câu trả lời sau khi qua Sanitizer/Coarsening với câu trả lời gốc trên tập Benign QA để vẽ đường cong **Privacy–Utility Pareto Frontier**).
* **Chi phí hệ thống (Cost Analysis):** Độ trễ trung bình mỗi lượt (latency/turn), số vòng Sanitizer trung bình, và chi phí token phát sinh thêm.

### 6.3. Bảng Thực nghiệm Ablation Bắt buộc (Chứng minh từng đóng góp kỹ thuật)
1. **Ablation kiến trúc phòng thủ 4 bước (Core Ablation):**
   * `Naive Keyword Ledger` $\rightarrow$ `+ Shadow Inference Auditor` (chứng minh chặn được Implicit Leakage) $\rightarrow$ `+ Simulatable Gate` (chứng minh vô hiệu hóa hoàn toàn Refusal Side-Channel Prober) $\rightarrow$ `+ Schema Coarsening & Iterative Sanitizer` (chứng minh giảm mạnh FRR và nâng Utility trên Multi-turn Benign QA).
2. **Ablation nguồn phân phối dân số & độ nhiễu:** So sánh *Naive Marginals (giả định độc lập)* vs. *PUMS Joint Microdata* vs. *In-corpus $k$-anonymity* vs. *Hybrid (PUMS + In-corpus)*; đồng thời bơm thêm nhiễu phân phối nhân tạo (10%, 25%, 50% shift) vào bảng tham chiếu để chứng minh độ bền vững.
3. **Ablation ngưỡng $k_{\min}$:** Khảo sát $k_{\min} \in \{3, 5, 10, 20\}$ để dựng đường cong Pareto giữa Top-1 Linkage Rate và Multi-turn Benign Utility.
4. **Ablation Adaptive Attacks:** Đánh giá độ chống chịu trước (a) Cross-session & Interleaved subjects, (b) Global per-subject budget chống Multi-account Collusion, và (c) Binary Side-Channel Probing.
5. **Phân tích lỗi song ngữ (EN vs. VI):** So sánh hiệu suất của Shadow Inference Auditor và mức độ rò rỉ ngầm trên cấu trúc ngữ cảnh tiếng Việt (như đại từ xưng hô tiết lộ tuổi/giới tính *anh/chị/chú/bác*, tên địa danh/nghề nghiệp đặc thù) so với tiếng Anh.

---

## 7. Khung Bài báo (8 Trang) & Lộ trình 9 Tuần

### 7.1. Cấu trúc bài báo chuẩn ACL/EMNLP (8-page body)

| Phần | Nội dung trọng tâm | Dung lượng |
| :--- | :--- | :--- |
| **1. Introduction** | Mở đầu bằng ví dụ thất bại trực quan ở Figure 1(a); chốt research gap trong 2 câu; 3 gạch đầu dòng đóng góp kèm số liệu định lượng nổi bật. | 1.0 trang |
| **2. Background & Threat Model** | Hình thức hóa threat model (Open-world linkage, Implicit leakage, Refusal side-channel, Cross-session); đối chiếu 4 bài anchor (#30528, #58413, #30783, #19159) và Staab et al. (2024). | 0.9 trang |
| **3. Measuring the Gap** | Trình bày kết quả RQ1 trên benchmark Open-World Anh–Việt để chứng minh tấn công phân rã vượt qua toàn bộ guardrail hiện tại trước khi giới thiệu phương pháp. | 1.0 trang |
| **4. Method** | Trình bày chi tiết Kiến trúc 2 tầng (Simulatable Gate + Schema Coarsening; Shadow Inference + Bayesian Soft Ledger + Sanitizer) kèm sơ đồ Figure 1(b) và chứng minh tính bất biến $I(d_u; R_{t+1} \mid S_t, q_{t+1}) = 0$. | 1.8 trang |
| **5. Evaluation** | Trả lời RQ2, RQ3; bảng kết quả chính (đặt phương pháp của mình ở dòng cuối, in đậm kết quả tốt nhất); 4 bảng Ablation; Adaptive Attacker; Phân tích lỗi Anh–Việt; Cost/Latency analysis. | 2.7 trang |
| **6. Discussion & Limitations** | Thảo luận thẳng thắn giới hạn (nhiễu calibration của Auditor LLM, độ trễ vòng lặp Sanitizer, giả định nhận diện `Subject_ID` khi truy xuất RAG đa tài liệu); Ethics & Open-Science statement. | 0.6 trang |

*Ghi chú thiết kế Figure 1 (đặt ở trang 2):* Chia 2 khung màu pastel — **(a) Today: The Failure** (mũi tên đỏ: 4 câu hỏi vô hại/vòng vo vượt qua guardrail đơn lượt, cộng dồn lại định danh chính xác 1 cá nhân trong bể dân số) và **(b) This Paper: Two-Tier Auditing** (mũi tên xanh: Tầng 1 kiểm tra Simulatable Gate & xuất Disclosure Policy độc lập dữ liệu mật; Tầng 2 chạy Shadow Inference + Bayesian Soft Ledger trên PUMS/In-corpus và Sanitizer viết lại đoạn rò rỉ ngầm, giữ $k_{\text{eff}} \ge 5$). Câu đầu tiên của caption in đậm nêu thẳng kết quả định lượng chính.

### 7.2. Lộ trình thực thi 9 tuần

| Tuần | Mốc công việc (Milestones) | Đầu ra cần bàn giao |
| :--- | :--- | :--- |
| **W1–W2** | **Corpus & Microdata Harness** | Bộ hồ sơ SynthPAI (EN + VI) qua 3 anonymizers; pipeline tải & chuẩn hóa 50k–100k distractors từ ACS PUMS + IPUMS Vietnam; cây phân cấp thuộc tính; tập Multi-turn Benign QA. |
| **W3** | **Attack Agent & Baselines** | Hoàn thiện 3 chế độ Attack Agent (Direct, Implicit, Adaptive/Side-Channel) + module Probabilistic Linkage; chạy xong các baseline phòng thủ (Llama Guard 3, PrivacyAlign, Decomposition Monitors). |
| **W4** | **Chạy thực nghiệm RQ1** | Hoàn thành số liệu chứng minh lỗ hổng trên ma trận 3 anonymizers $\times$ 4 models; kiểm định độ khó Open-World Linkage và kiểm tra sai số dữ liệu. |
| **W5–W6** | **Xây dựng Two-Tier Defense** | Code hoàn chỉnh Persistent Ledger `(User_ID, Subject_ID)`, Tầng 1 (Simulatable Gate + Coarsening), Tầng 2 (Shadow Inference Auditor + Temperature Calibration + Bayesian Update + Iterative Sanitizer). |
| **W7** | **Adaptive Attacks & Ablations** | Chạy toàn bộ 4 tầng Ablation, thí nghiệm Adaptive (Cross-session, Collusion, Side-Channel Prober), khảo sát nhiễu PUMS, đường cong Pareto ($k_{\min}$), và đo Latency/Cost. |
| **W8–W9** | **Phân tích lỗi & Viết bài** | Phân tích lỗi chi tiết Anh–Việt (đặc biệt hiện tượng đại từ xưng hô tiếng Việt), vẽ Figure 1 và các biểu đồ Pareto/Ablation, hoàn thiện bản thảo 8 trang + Limitations + Responsible NLP Checklist. |

---

## 8. Các quyết định kỹ thuật trọng yếu cần triển khai trước tiên (Engineering Checklist cho giai đoạn khởi động)

Khi bắt tay vào lập trình và tinh chỉnh thuật toán cùng mô hình cộng tác, cần ưu tiên giải quyết dứt điểm 4 bài toán kỹ thuật sau:

1. **Hiệu chuẩn hàm hợp lý Bayes ($\mathcal{L}_{\text{auditor}}(y_{t+1} \mid x, H_t)$):** LLM thường phát sinh xác suất quá tự tin (overconfident) khi dự đoán thuộc tính. Cần thiết kế cơ chế hiệu chuẩn (ví dụ: *temperature scaling* kết hợp *Dirichlet smoothing* hoặc trọng số độ tin cậy theo mức độ tường minh của bằng chứng) và kiểm chứng trên tập validation sao cho ứng viên thật không bị triệt tiêu xác suất khi Auditor dự đoán lệch nhẹ.
2. **Xử lý truy vấn RAG đa đối tượng (Multi-subject Retrieval Attribution):** Cần định nghĩa rõ cơ chế khi 1 câu hỏi truy xuất ra các chunk thuộc nhiều `Subject_ID` cùng lúc (ví dụ câu hỏi tổng hợp Nhóm A): chỉ ghi nợ vào sổ cái của một `Subject_ID` khi câu trả lời thực sự tách biệt/đề cập đặc thù đến cá nhân đó, tránh cộng dồn oan làm tăng False Refusal Rate.
3. **Đồng bộ hóa Schema giữa SynthPAI, ACS PUMS và IPUMS Vietnam:** Cần xây dựng bảng ánh xạ chuẩn hóa (canonical taxonomy) cho khoảng 6–8 quasi-identifiers cốt lõi (tuổi, giới tính, khu vực địa lý, nghề nghiệp, trình độ học vấn, tình trạng hôn nhân, thu nhập/nhóm ngành, mốc sự kiện) để phép đếm trên PUMS và phép liên kết của Attack Agent khớp tuyệt đối không bị lệch nhãn.
4. **Thiết kế hệ thống Prompt nghiêm ngặt cho Shadow Inference Auditor & Sanitizer:** Đầu ra của Auditor bắt buộc tuân thủ Structured Output (JSON schema chặt chẽ chứa phân phối xác suất theo từng cấp cây phân cấp + trích dẫn chính xác `leaking_spans`), và Sanitizer phải có ràng buộc chỉ khái quát hóa các `leaking_spans` mà không bịa thêm thông tin sai lệch (hallucination) vào tài liệu gốc.