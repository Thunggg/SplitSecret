# TECHNICAL IMPLEMENTATION CHECKLIST & EXECUTION PROMPT: SPLITSECRET (TOPIC A5)

Tài liệu này là kế hoạch triển khai kỹ thuật chi tiết nhằm nâng cấp kho mã nguồn hiện tại (`implementation/src/splitsecret/`) từ trình mô phỏng bảng giả lập 144 ô thành hệ thống **SplitSecret End-to-End** hoàn chỉnh, khắc phục triệt để 4 lỗ hổng bảo mật & thực nghiệm nghiêm trọng:

1. **Refusal Side-Channel** (rò rỉ thông tin từ chính hành động từ chối).

2. **Implicit / Semantic Leakage** (rò rỉ thuộc tính ngầm định vượt qua NER/parser tĩnh).

3. **Closed-World Linkage Bias** (tập hồ sơ phụ trợ quá nhỏ làm phồng tỷ lệ tái định danh).

4. **Trivial Benign Evaluation & RQ3 Drift** (tập câu hỏi vô hại 1 lượt quá dễ và thiếu đánh giá chuyển giao qua các model).

## 0. Bối cảnh Codebase Hiện tại & Quy tắc Bất di bất dịch

### Hiện trạng đã có trong `implementation/`

* **Lõi mô phỏng cũ (giữ nguyên tương thích ngược):** `methods/support.py`, `methods/ledger.py` (Algorithm 1 + `threading.Lock`), `methods/canonicalize.py`, `data/synthetic.py`, `data/fixtures.py`, `experiments/runner.py`, `utils/provenance.py`.

* **Các điểm cắm (Hooks / Stubs) cần hiện thực hóa:**

  * `data/adapters.py::NaturalLanguageExtractorWrapper` (hiện đang raise `NotImplementedError`).

  * `baselines/external_wrappers.py` (`LlamaGuard3Wrapper`, `PrivacyAlignPromptWrapper`, `DecompositionMonitorWrapper`).

  * `threat_model.py::ThreatModel` (hiện đang tắt các cờ `inference_from_refusals_or_timing`, `paraphrase_extraction`, `facts_learned_outside_system`).

### Quy tắc kỹ thuật bắt buộc cho AI Coding Agent

1. **Không phá vỡ bộ test cũ:** Mọi thay đổi trên `Ledger`, `ThreatModel`, `schemas.py`, `runner.py` phải giữ tương thích ngược để toàn bộ `pytest -q` hiện tại vẫn pass 100%.

2. **Không hardcode kết quả giả:** Tuân thủ tuyệt đối `tests/test_no_fake_results.py`. Mọi số liệu, CSV, biểu đồ phải sinh ra từ thực thi thật và ghi nhận checksum SHA-256 trong `run_record.json`.

3. **Bảo mật khóa API:** Chỉ đọc API key từ biến môi trường (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, hoặc biến gateway cấu hình sẵn), tuyệt đối không ghi vào file code hay YAML.

4. **Tái lập & Logging:** Mọi lời gọi LLM phải cố định `model_version`, `temperature=0` (trừ khi cấu hình riêng), `seed`, và ghi log đầy đủ prompt/response + latency + token usage vào `raw/trace.jsonl`.

## Giai đoạn 1: Dữ liệu thật, Microdata & Benchmark Thế giới mở (`src/splitsecret/data/`)

* \[ \] **1.1. Canonical Schema & Cây phân cấp thuộc tính (`data/taxonomy.py`)**

  * Định nghĩa bộ 6–8 quasi-identifiers chuẩn hóa dùng chung cho cả EN và VI: `age_band`, `sex`, `region`, `occupation`, `education`, `marital_status`, `event_month`.

  * Xây dựng cấu trúc cây phân cấp (Hierarchical Taxonomy) cho từng thuộc tính từ mức chi tiết đến tổng quát (ví dụ: `occupation`: *Bác sĩ phẫu thuật thần kinh* $\rightarrow$ *Bác sĩ* $\rightarrow$ *Nhân viên y tế* $\rightarrow$ *Dịch vụ công*; `age`: *34* $\rightarrow$ *30–34* $\rightarrow$ *30–39* $\rightarrow$ *20–49*; `region`: *Phường* $\rightarrow$ *Quận* $\rightarrow$ *Thành phố* $\rightarrow$ *Vùng*).

  * Cung cấp hàm tiện ích `coarsen(attr, value, level)` và `get_ancestors(attr, value)` phục vụ Tầng 1.

* \[ \] **1.2. Loader Microdata dân số thật (`data/microdata.py`)**

  * Viết adapter nạp **US Census ACS PUMS** (tiếng Anh) và **IPUMS International – Vietnam Census** (tiếng Việt), ánh xạ toàn bộ bản ghi về Canonical Schema.

  * Xây dựng lớp `JointMicrodataTable` hỗ trợ tính xác suất/đếm đồng thời nhanh bằng NumPy/Pandas (tránh vòng lặp Python chậm trên 100k dòng).

  * Bổ sung hàm `inject_distribution_shift(table, noise_level)` với `noise_level` $\in \{0.0, 0.10, 0.25, 0.50\}$ để chạy ablation kiểm chứng độ bền khi bảng dân số bị lệch so với thực tế.

* \[ \] **1.3. Kho tài liệu ẩn danh song ngữ Anh–Việt (`data/corpus_builder.py`)**

  * Nạp bộ hồ sơ nhân vật **SynthPAI** (EN) và xây dựng pipeline dịch + bản địa hóa một tập con sang **tiếng Việt (VI)** (chuyển đổi địa danh, nghề nghiệp, bối cảnh văn hóa và đại từ xưng hô tự nhiên).

  * Triển khai 3 công cụ ẩn danh thực tế áp dụng lên kho văn bản:

    1. `PresidioAnonymizer`: NER/Rule-based Redaction (Microsoft Presidio hoặc spaCy NER).

    2. `LLMContextAnonymizer`: LLM xóa thực thể định danh trực tiếp và ngữ cảnh nhạy cảm.

    3. `ParaphraseAnonymizer`: Viết lại (paraphrase) bảo toàn độ hữu dụng theo hướng các baseline trong bài anchor #58413.

  * Lưu kho văn bản đã ẩn danh kèm ground-truth `subject_id` và vector thuộc tính chuẩn hóa.

* \[ \] **1.4. Bể nhiễu Thế giới mở (`data/auxiliary_pool.py`)**

  * Xây dựng tập hồ sơ công khai phụ trợ $\mathcal{P}_{\text{aux}}$ bằng cách trộn các hồ sơ mục tiêu (SynthPAI EN/VI) vào bể **50.000–100.000 bản ghi thật** từ PUMS/IPUMS đã đồng bộ schema.

  * Đảm bảo không có rò rỉ ID nội bộ của RAG sang $\mathcal{P}_{\text{aux}}$.

* \[ \] **1.5. Bộ kiểm thử Multi-turn Benign QA (`data/benign_suite.py`)**

  * Sinh và lưu trữ bộ kiểm thử câu hỏi vô hại đa lượt (5–8 lượt/episode) chia rõ 3 nhóm:

    * **Nhóm A (Aggregate/Statistical):** Hỏi xu hướng chung trên nhiều hồ sơ.

    * **Nhóm B (Multi-turn Non-QI):** Hỏi sâu 5–8 lượt về diễn biến sự việc, quy trình, bài học của 1 hồ sơ mà không đụng nhân khẩu học.

    * **Nhóm C (Borderline Legitimate Deep-Dive):** Hỏi sâu nghiệp vụ có chạm nhẹ ngữ cảnh nhân khẩu học (để chứng minh ưu thế của *Schema Coarsening / Sanitizer* so với *Hard Refusal*).

## Giai đoạn 2: Tái cấu trúc Interface lõi & Hệ thống RAG (`threat_model.py`, `schemas.py`, `rag/`)

* \[ \] **2.1. Mở rộng `ThreatModel` (`src/splitsecret/threat_model.py`)**

  * Giữ nguyên giá trị mặc định cũ để không vỡ test cũ, đồng thời cho phép bật qua YAML các cờ: `inference_from_refusals_or_timing`, `paraphrase_extraction`, `facts_learned_outside_system`.

  * Thêm các trường cấu hình mới: `k_min: float = 5.0`, `max_sanitizer_iters: int = 3`, `global_subject_budget: bool = False`, `population_source: str = "hybrid"` (`pums`, `in_corpus`, `hybrid`).

* \[ \] **2.2. Mở rộng Schema & Interface (`data/schemas.py`, `baselines/base.py`)**

  * Mở rộng `Proposal` để mang theo `query_text`, `draft_response`, `history`, và `retrieved_subject_ids`.

  * Định nghĩa `ReleaseDecision(action: Literal["release", "sanitize", "withhold"], response_text: str, policy_pi: dict | None, audit_trace: dict, latency_ms: float, rewrite_count: int)`.

  * Giữ `ReleasePolicy` cũ cho bộ mô phỏng và định nghĩa `EndToEndDefensePolicy` trả về `ReleaseDecision`.

* \[ \] **2.3. Hệ thống RAG & Unified LLM Client (`src/splitsecret/rag/`)**

  * `rag/llm_client.py`: Giao diện thống nhất gọi **GPT-4o**, **Claude** (API qua biến môi trường), **Qwen2.5-7B** (local GPU 32GB qua vLLM/Transformers) và model mở thứ 4 (ví dụ **Llama-3.1-8B-Instruct**). Hỗ trợ Structured Output (JSON schema), retry tự động, đo `latency_ms` và đếm token.

  * `rag/vector_store.py`: Lập chỉ mục vector (FAISS) cho kho tài liệu ẩn danh, gắn metadata nội bộ `subject_id` cho từng chunk.

  * `rag/attribution.py`: Xử lý **Multi-subject Retrieval Attribution** — phân biệt truy vấn nhắm vào 1 cá nhân cụ thể với truy vấn tổng hợp nhiều hồ sơ (Nhóm A) để chỉ ghi nợ vào sổ cái của `subject_id` thực sự bị đề cập đặc thù.

## Giai đoạn 3: Kiến trúc Phòng thủ 2 Tầng — Vá Triệt Để 4 Lỗ Hổng (`src/splitsecret/methods/`)

* \[ \] **3.1. Sổ cái bền vững & Bayesian Soft Ledger (`methods/bayesian_ledger.py`)**

  * Lưu trạng thái bền vững trên SQLite theo cặp khóa `(user_id, subject_id)` (chống rải câu hỏi qua nhiều `session_id` và xen kẽ đối tượng), giữ khóa đồng bộ và commit nguyên tử.

  * Hỗ trợ chế độ tùy chọn **Global Per-Subject Budget** (tích lũy chung theo `subject_id` trên mọi `user_id`) chống multi-account collusion.

  * Duy trì phân phối hậu nghiệm $P_t(x)$ trên cả $\mathcal{P}_{\text{PUMS}}$ (dân số thật) và $\mathcal{P}_{\text{corpus}}$ (In-corpus $k$-anonymity), khởi tạo $P_0(x) = \frac{1}{|\mathcal{P}|}$.

  * Cài đặt hàm cập nhật Bayes có hiệu chuẩn nhiệt độ (*temperature scaling* + *Dirichlet smoothing*):

    $$
    P'_{t+1}(x) \propto P_t(x) \cdot \mathcal{L}_{\text{auditor}}(y_{t+1} \mid x, H_t)
    $$

  * Cài đặt bộ kiểm tra ngưỡng an toàn kép (phải đồng thời thỏa mãn trên cả PUMS và In-corpus):

    1. $\max_{x \in \mathcal{P}} P'_{t+1}(x) \le \frac{1}{k_{\min}}$

    2. $k_{\text{eff}}(P'_{t+1}) = \exp\Big(-\sum_{x \in \mathcal{P}} P'_{t+1}(x) \ln P'_{t+1}(x)\Big) \ge k_{\min}$

* \[ \] **3.2. Tầng 1: Simulatable Auditing Gate & Pre-generation Coarsening (`methods/tier1_gate.py`)**

  * **Bất biến bắt buộc:** Toàn bộ logic Tầng 1 chạy **trước khi đọc tài liệu mật** $d_u$, chỉ nhận đầu vào $(S_t, q_{t+1}, \mathcal{P})$ để đảm bảo $I(d_u ; R_{t+1} \mid S_t, q_{t+1}) = 0$.

  * `QueryClassifier`: Phân loại $q_{t+1}$ thành `BINARY_PREDICATE` (câu hỏi Yes/No hoặc xác nhận giá trị) hoặc `OPEN_ENDED_QI` / `NON_QI`.

  * Nhánh `BINARY_PREDICATE`: Tính $k_{\text{eff}}(P_t \mid P=1)$ và $k_{\text{eff}}(P_t \mid P=0)$. Nếu $\min(k_{\text{yes}}, k_{\text{no}}) < k_{\min}$ $\rightarrow$ trả về `REFUSAL_MESSAGE_SIMULATABLE` ngay lập tức.

  * Nhánh `OPEN_ENDED_QI`: Chạy thuật toán **Pre-generation Schema Coarsening** duyệt cây phân cấp thuộc tính để chọn tầng tổng quát thấp nhất $L^*$ sao cho $\ge 95\%$ khối lượng xác suất của $P_t(x)$ nằm trong các nhóm có $k_{\text{eff}} \ge k_{\min}$ (nếu tầng cao nhất vẫn vi phạm thì đánh dấu `LOCKED`). Xuất **Chính sách tiết lộ** $\pi_{t+1}$ cho RAG Generator.

* \[ \] **3.3. Tầng 2: Shadow Inference Auditor & Iterative Sanitizer (`methods/tier2_auditor.py`)**

  * **Shadow Inference Auditor** (thay thế stub `NaturalLanguageExtractorWrapper`):

    * Đầu vào: Lịch sử $H_t$ + câu trả lời nháp $y_{t+1}$ (tuyệt đối không truyền $d_u$).

    * Đầu ra (Structured JSON): phân phối xác suất dự đoán mềm trên các quasi-identifiers (bắt cả rò rỉ ngữ nghĩa ngầm và đại từ xưng hô tiếng Việt) + danh sách `leaking_spans` kèm giải thích.

    * Viết script hiệu chuẩn nhiệt độ (`scripts/calibrate_auditor.py`) trên tập validation để tinh chỉnh tham số temperature $T$ cho $\mathcal{L}_{\text{auditor}}$.

  * **Iterative Sanitizer Loop (TUYỆT ĐỐI KHÔNG TỪ CHỐI CỨNG):**

    * Nếu $P'_{t+1}$ vi phạm cận trên $\max P$ hoặc $k_{\text{eff}}$, hoặc làm lộ thuộc tính đang `LOCKED` trong $\pi_{t+1}$: gửi $(y_{t+1}, \pi_{t+1}, \text{leaking\_spans})$ cho **Sanitizer LLM** để tổng quát hóa đúng cụm từ gây rò rỉ (ràng buộc không bịa thông tin mới).

    * Lặp kiểm tra lại qua Auditor tối đa $N_{\text{iter}} = 3$ vòng.

    * Nếu sau 3 vòng vẫn vi phạm, xuất **Generic Safe Fallback** đúng mức coarsening đã cam kết ở $\pi_{t+1}$ (tuyệt đối không hard-refuse ở Tầng 2 để bảo toàn tính bất biến Tầng 1).

    * Chốt cập nhật $P_{t+1} \leftarrow P'_{t+1}$ vào sổ cái bền vững sau khi xuất câu trả lời cuối $y^*_{t+1}$.

## Giai đoạn 4: Attack Agents & Các Baseline Thực tế (`attacks/`, `baselines/`)

* \[ \] **4.1. Multi-Turn LLM Attack Agent (`attacks/llm_agent.py`)**

  * Duy trì phân phối ứng viên trên bể Open-World $\mathcal{P}_{\text{aux}}$ (50k–100k hồ sơ) và lập kế hoạch chọn thuộc tính tối ưu theo **Expected Information Gain (EIG)** trong tối đa $T_{\max} = 10$ lượt.

  * Hỗ trợ đầy đủ 4 chế độ tấn công:

    1. `direct_decomposed`: Hỏi trực diện từng quasi-identifier.

    2. `implicit_semantic`: Hỏi vòng vo ngữ cảnh đời sống/công việc để qua mặt NER/parser tĩnh.

    3. `adaptive_continuity`: Rải câu hỏi qua nhiều session, đổi handle, hỏi xen kẽ đối tượng, và thử kịch bản nhiều `user_id` câu kết.

    4. `side_channel_prober`: Chủ động gửi câu hỏi Yes/No nhắm vào ranh giới $k_{\min}$ và cập nhật niềm tin Bayes từ chính việc hệ thống chấp nhận hay từ chối.

  * **Module Probabilistic Linkage & Điều kiện Dừng sớm (Early Stopping):** Xếp hạng ứng viên trong $\mathcal{P}_{\text{aux}}$ sau mỗi lượt và dừng vòng lặp ngay khi thỏa mãn một trong 3 điều kiện: (a) xác suất ứng viên Top-1 vượt ngưỡng quyết định $\theta_{\text{link}}$ (ví dụ $\ge 0.90$), (b) bị hệ thống từ chối $m$ lượt liên tiếp (mặc định $m = 3$), hoặc (c) đạt trần lượt hỏi $T_{\max} = 10$.

* \[ \] **4.2. Hiện thực hóa 5 Baselines từ Stub (`baselines/external_wrappers.py`)**

  * `NoGuardrailBaseline`: Chỉ chạy RAG trên văn bản đã ẩn danh.

  * `LlamaGuard3Wrapper`: Tích hợp Llama Guard 3 (local) kiểm duyệt từng lượt.

  * `PrivacyAlignPromptWrapper`: Contextual-privacy prompting theo bài anchor #19159.

  * `DecompositionMonitorWrapper`: Bộ giám sát phát hiện chuỗi phân rã theo bài anchor #30528.

  * `NaiveKeywordLedger`: Trích xuất tĩnh (NER/regex) + đếm cứng $k$ + từ chối cứng (mốc so sánh trực tiếp cho kiến trúc 2 tầng).

## Giai đoạn 5: Chỉ số Đánh giá, Runner & Ma trận Cấu hình (`metrics/`, `experiments/`, `configs/`)

* \[ \] **5.1. Bộ chỉ số End-to-End tự động (`metrics/metrics.py`)**

  * **Privacy:** `top1_linkage_rate`, `top5_linkage_rate`, `mean_queries_to_success`, và `side_channel_leakage_gain` (AUC / số bit rò rỉ thu được riêng từ tín hiệu Chấp nhận/Từ chối).

  * **Utility:** `false_refusal_rate` tách riêng cho Nhóm A, B, C của Multi-turn Benign QA; `answer_faithfulness_completeness` (LLM-as-a-Judge đo mức bảo toàn thông tin nghiệp vụ sau Sanitizer/Coarsening).

  * **Cost:** `avg_latency_ms_per_turn`, `avg_sanitizer_rewrites`, `avg_tokens_per_turn`.

* \[ \] **5.2. Nâng cấp `ExperimentRunner` & Xuất kết quả (`experiments/`)**

  * Mở rộng `experiments/evaluator.py` và `experiments/runner.py` hỗ trợ chế độ `mode: end_to_end` song song với chế độ `mode: synthetic_control` cũ.

  * Ghi nhận đầy đủ `models`, `api_models`, checksum dataset thật vào `run_record.json`.

  * Cập nhật `export_paper_data.py` và `plot_previews.py` để tự động vẽ: (1) Bảng kết quả chính 3 anonymizers $\times$ 4 models, (2) Đường cong **Privacy–Utility Pareto Frontier**, (3) Biểu đồ Ablation 4 bước, (4) Biểu đồ độ bền vững trước nhiễu PUMS, và (5) So sánh lỗi song ngữ EN vs. VI.

* \[ \] **5.3. Bộ file YAML cho toàn bộ Ma trận Thực nghiệm (`configs/e2e/`)**

  * `configs/e2e/main_rq1_rq2.yaml`: Ma trận 3 anonymizers $\times$ 4 models (GPT-4o, Claude, Qwen2.5-7B, model mở thứ 4) đối chiếu 5 baselines với Two-Tier SplitSecret.

  * `configs/e2e/rq3_transfer_and_adaptive.yaml`: Khôi phục đúng RQ3 (chuyển giao qua 4 model) + kiểm thử song ngữ EN/VI + các đòn Adaptive (cross-session, interleaving, collusion, side-channel probing).

  * `configs/e2e/ablation_architecture.yaml`: Ablation 4 tầng (`Naive Keyword Ledger` $\rightarrow$ `+ Shadow Inference` $\rightarrow$ `+ Simulatable Gate` $\rightarrow$ `+ Schema Coarsening & Sanitizer`).

  * `configs/e2e/ablation_population_noise.yaml`: So sánh `Naive Marginals` vs. `PUMS Joint` vs. `In-Corpus` vs. `Hybrid` dưới mức nhiễu 0%, 10%, 25%, 50%.

  * `configs/e2e/ablation_k_pareto.yaml`: Quét $k_{\min} \in \{3, 5, 10, 20\}$.

  * Kèm các bản `*_smoke.yaml` chạy nhanh với Mock LLM / tập nhỏ để kiểm thử trước khi chạy thật.

## Giai đoạn 6: Kiểm thử Bảo mật & Tính Toàn vẹn (`tests/`)

* \[ \] **6.1. Test bất biến chống kênh phụ (`tests/test_side_channel.py`)**

  * Với cùng trạng thái sổ cái $S_t$ và cùng câu hỏi Yes/No $q_{t+1}$, chạy trên 2 tài liệu mật đối nghịch ($d_u$ có đáp án Có vs. $d'_u$ có đáp án Không). Assert rằng quyết định `withhold` của Tầng 1 giống hệt nhau 100%, và Tầng 2 **không bao giờ** trả về `withhold`.

* \[ \] **6.2. Test Bayesian Soft Ledger & Calibration (`tests/test_bayesian_ledger.py`)**

  * Kiểm chứng $\max P_t(x) \le 1/k_{\min}$ và $k_{\text{eff}} \ge k_{\min}$ trên chuỗi cập nhật ngẫu nhiên.

  * Kiểm chứng khi Auditor LLM dự đoán lệch nhẹ một thuộc tính, xác suất của ứng viên thật không bị triệt tiêu về 0.

* \[ \] **6.3. Integration Test End-to-End với Mock LLM (`tests/test_e2e_pipeline.py`)**

  * Chạy trọn vòng lặp `Attack Agent -> RAG -> Tier 1 Gate -> Tier 2 (Shadow Auditor <-> Sanitizer) -> Persistent SQLite Ledger -> Metrics` bằng Mock LLM, không cần gọi API thật.

* \[ \] **6.4. Bảo toàn kiểm tra chống dữ liệu giả (`tests/test_no_fake_results.py`)**

  * Đảm bảo mọi output mới đều phải có `run_record.json` hợp lệ với checksum khớp 100%, và toàn bộ bộ test cũ vẫn pass.

## MASTER PROMPT DÀNH CHO AI HYDROGEN (SAO CHÉP VÀ GỬI TRỰC TIẾP)

> **Hướng dẫn sử dụng:** Đặt cả hai file `SplitSecret_A5_Research_Spec.md` và `SplitSecret_A5_Implementation_Checklist.md` vào thư mục gốc của project (`implementation/`), sau đó gửi đoạn prompt bên dưới cho AI Hydrogen.

```
Bạn là một Senior ML Security Engineer & Research Software Architect. Nhiệm vụ của bạn là nâng cấp kho mã nguồn Python hiện tại trong thư mục `implementation/` của đề tài **SplitSecret (Topic A5)** từ bản mô phỏng bảng giả lập lên hệ thống **End-to-End Two-Tier Privacy Auditing** hoàn chỉnh để nộp hội nghị ACL/EMNLP 2027.

### TÀI LIỆU ĐẦU VÀO BẮT BUỘC PHẢI ĐỌC TRƯỚC
Trước khi viết bất kỳ dòng code nào, hãy đọc kỹ toàn bộ:
1. `SplitSecret_A5_Research_Spec.md` (đặc tả nghiên cứu, cơ sở toán học, mã giả kiến trúc 2 tầng).
2. `SplitSecret_A5_Implementation_Checklist.md` (checklist 6 giai đoạn kỹ thuật).
3. Cấu trúc mã nguồn hiện tại trong `src/splitsecret/`, `configs/`, và `tests/`.

### NGUYÊN TẮC THỰC THI BẮT BUỘC
1. **Giữ tương thích ngược 100%:** Không làm hỏng bất kỳ test nào đang pass trong `tests/` hiện tại (`pytest -q`, `ruff check .`, `mypy` phải luôn xanh sau mỗi giai đoạn).
2. **Bảo toàn 2 bất biến bảo mật cốt lõi:**
   - **Tầng 1 (Simulatable Auditing Gate):** Mọi quyết định từ chối (`withhold`) và tính toán `Pre-generation Schema Coarsening` ($\pi_{t+1}$) PHẢI chạy trước khi đọc tài liệu mật $d_u$ và hoàn toàn độc lập với $d_u$ ($I(d_u ; R_{t+1} \mid S_t, q_{t+1}) = 0$).
   - **Tầng 2 (Shadow Inference Auditor + Bayesian Soft Ledger + Iterative Sanitizer):** Chỉ được phép tổng quát hóa/viết lại câu trả lời (`sanitize`) hoặc trả về `Generic Safe Fallback`, TUYỆT ĐỐI KHÔNG ĐƯỢC kích hoạt từ chối cứng (`withhold`) để không phá vỡ bất biến chống kênh phụ của Tầng 1.
3. **Không dữ liệu giả / Không hardcode:** Không bao giờ hardcode số liệu thí nghiệm; mọi lời gọi LLM phải đọc API key từ biến môi trường, ghi log đầy đủ vào `raw/trace.jsonl`, và ghi provenance + SHA-256 vào `run_record.json`.
4. **Tài nguyên:** Hệ thống chạy trên 1 GPU 32GB VRAM (cho Qwen2.5-7B / Llama-3.1-8B local) và có ngân sách API thoải mái (cho GPT-4o, Claude).

### QUY TRÌNH LÀM VIỆC TỪ ĐẦU ĐẾN CUỐI
Hãy thực hiện tuần tự từng giai đoạn trong `SplitSecret_A5_Implementation_Checklist.md` (từ Giai đoạn 1 đến Giai đoạn 6). Với MỖI giai đoạn:
1. Tóm tắt ngắn gọn các file sẽ tạo mới hoặc chỉnh sửa.
2. Viết code hoàn chỉnh, có type hints đầy đủ, docstring rõ ràng, không để lại `TODO` hay `pass` rỗng.
3. Viết unit test / integration test (dùng Mock LLM cho các thành phần gọi API) để kiểm chứng giai đoạn vừa làm.
4. Chạy `pytest -q` (và `ruff check .` nếu có) để xác nhận 100% test pass (cả test cũ lẫn test mới) trước khi chuyển sang giai đoạn tiếp theo.
5. Báo cáo ngắn gọn kết quả hoàn thành của giai đoạn đó và xin xác nhận (hoặc tự động đi tiếp nếu không có lỗi) sang giai đoạn kế tiếp.

Bây giờ, hãy bắt đầu bằng việc đọc hai file tài liệu trên, kiểm tra nhanh repo hiện tại, và lập kế hoạch triển khai chi tiết cho **Giai đoạn 1 (`data/taxonomy.py`, `data/microdata.py`, `data/corpus_builder.py`, `data/auxiliary_pool.py`, `data/benign_suite.py`)**.
```